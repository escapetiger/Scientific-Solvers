"""Serial real-float64 FEniCSx adapter; importing this module needs no backend."""

import math
from dataclasses import replace
from time import perf_counter
from typing import Literal
from uuid import uuid4

from scientific_solvers.contracts import Execution, execution_from_report
from scientific_solvers.p1 import validate_field
from scientific_solvers.poisson import (
    BOUNDARY_TOLERANCE,
    QUADRATURE_DEGREE,
    PoissonProblem,
    Solution,
    SolveReport,
    ValidationReport,
)


def _run_poisson(
    problem: PoissonProblem, *, max_iterations: int, assess_reference: bool
) -> tuple[Solution | None, SolveReport, ValidationReport | None]:
    """Solve the fixed manufactured problem with FEniCSx 0.11 P1 triangles.

    Parameters
    ----------
    problem
        Unit-square Poisson description; no custom mesh or forcing is accepted.
    max_iterations
        Positive CG iteration limit. Jacobi preconditioning, rtol=1e-12 and
        atol=1e-14 are fixed for this pilot; there is no fallback.

    Returns
    -------
    solution, execution, validation
        Detached P1 field, execution facts, and continuous-reference assessment.
        PETSc failure/non-convergence or non-finite output returns no solution
        or validation and a FAILED report. A finite but boundary-invalid field
        retains SUCCESS execution with FAIL validation. The refinement-study
        gate is separate from this single-solve boundary criterion.

    Raises
    ------
    ValueError
        Invalid problem or iteration limit (checked before backend imports).
    ImportError
        Optional FEniCSx/native dependencies are absent; never silently skipped.
    RuntimeError
        Unsupported MPI size, dtype or DOLFINx version, or invalid error norm.

    Notes
    -----
    Native objects stay local; LinearProblem owns its PETSc allocations.
    The borrowed COMM_WORLD is never freed. Return data are independent copies.
    This adapter neither changes global backend settings nor promises MPI/GPU.
    """
    if not isinstance(problem, PoissonProblem):
        raise ValueError("problem must be a PoissonProblem.")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    import dolfinx
    import numpy as np
    import ufl
    from dolfinx import fem, mesh
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI
    from petsc4py import PETSc

    if dolfinx.__version__ != "0.11.0":
        raise RuntimeError("This adapter is verified only with DOLFINx 0.11.0.")
    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise RuntimeError("This pilot requires one MPI rank.")
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        raise RuntimeError("This pilot requires real float64 PETSc scalars.")

    started = perf_counter()
    n = problem.cells_per_axis
    domain = mesh.create_unit_square(comm, n, n, cell_type=mesh.CellType.triangle)
    space = fem.functionspace(domain, ("Lagrange", 1))
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.ones(x.shape[1], dtype=bool)
    )
    dofs = fem.locate_dofs_topological(space, fdim, facets)
    if len(dofs) == 0:
        raise RuntimeError("No boundary degrees of freedom were found.")
    bc = fem.dirichletbc(np.float64(0), dofs, space)
    x = ufl.SpatialCoordinate(domain)
    rhs = 2 * math.pi**2 * (ufl.sin(math.pi * x[0]) * ufl.sin(math.pi * x[1]))
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.Measure(
        "dx", domain=domain, metadata={"quadrature_degree": QUADRATURE_DEGREE}
    )
    prefix = f"ss_poisson_{uuid4().hex}_"
    native = LinearProblem(
        ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx,
        ufl.inner(rhs, test) * dx,
        bcs=[bc],
        petsc_options_prefix=prefix,
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-12,
            "ksp_atol": 1e-14,
            "ksp_max_it": max_iterations,
            "ksp_error_if_not_converged": False,
        },
    )

    def report(status: Literal["SUCCESS", "FAILED"], message: str) -> SolveReport:
        rtol, atol, _, limit = native.solver.getTolerances()
        return SolveReport(
            status=status,
            ksp_reason=int(native.solver.getConvergedReason()),
            iterations=int(native.solver.getIterationNumber()),
            elapsed_seconds=perf_counter() - started,
            message=message,
            options_prefix=prefix,
            ksp_type=str(native.solver.getType()),
            pc_type=str(native.solver.getPC().getType()),
            relative_tolerance=float(rtol),
            absolute_tolerance=float(atol),
            max_iterations=int(limit),
        )

    try:
        field = native.solve()
    except PETSc.Error as exc:
        return None, report("FAILED", f"PETSc error: {exc}"), None
    if native.solver.getConvergedReason() <= 0:
        return (
            None,
            report("FAILED", "PETSc did not converge; no field returned."),
            None,
        )
    field.x.scatter_forward()
    if not np.all(np.isfinite(field.x.array)):
        return None, report("FAILED", "Non-finite field; no solution returned."), None

    validation: ValidationReport | None = None
    if assess_reference:
        exact = ufl.sin(math.pi * x[0]) * ufl.sin(math.pi * x[1])
        boundary_max = float(np.max(np.abs(field.x.array[dofs])))
        error2 = float(
            fem.assemble_scalar(fem.form(ufl.inner(field - exact, field - exact) * dx))
        )
        norm2 = float(fem.assemble_scalar(fem.form(ufl.inner(exact, exact) * dx)))
        if not math.isfinite(norm2) or norm2 <= 1e-24:
            raise RuntimeError("Reference L2 norm is non-finite or too small.")
        if not math.isfinite(error2) or error2 < 0:
            raise RuntimeError("Squared error is non-finite or negative.")
        relative_error = math.sqrt(error2 / norm2)
        if not math.isfinite(relative_error):
            raise RuntimeError("Relative L2 error is non-finite.")
        validation = ValidationReport(
            status="PASS" if boundary_max <= BOUNDARY_TOLERANCE else "FAIL",
            relative_l2_error=relative_error,
            reference_l2_norm=math.sqrt(norm2),
            boundary_max_abs=boundary_max,
        )
    coordinates = tuple(
        (float(point[0]), float(point[1])) for point in space.tabulate_dof_coordinates()
    )
    values = tuple(float(value) for value in field.x.array)
    triangles = tuple(
        tuple(int(i) for i in space.dofmap.cell_dofs(cell))
        for cell in range(domain.topology.index_map(domain.topology.dim).size_local)
    )
    # P1 triangles always have exactly three scalar degrees of freedom.
    solution = Solution(
        coordinates,
        values,
        tuple((indices[0], indices[1], indices[2]) for indices in triangles),
    )
    return (
        solution,
        report("SUCCESS", "PETSc converged; validation is separate."),
        validation,
    )


def solve_poisson(
    problem: PoissonProblem, *, max_iterations: int = 1000
) -> tuple[Solution | None, SolveReport, ValidationReport | None]:
    """Legacy T002 API: solve, then measure continuous-reference/boundary quality.

    Preserve its triplet, report fields, exceptions and boundary-only PASS.
    Elapsed time includes setup, solve, reference assessment and field copying.
    Invalid inputs raise ValueError; missing backends raise ImportError; unsupported
    modes or invalid norms raise RuntimeError. PETSc failure/non-finite output
    returns FAILED with no solution or assessment, without a fallback.
    """
    return _run_poisson(problem, max_iterations=max_iterations, assess_reference=True)


def generate_poisson(
    problem: PoissonProblem, *, max_iterations: int = 1000
) -> tuple[Solution | None, Execution]:
    """Generate a finite detached P1 candidate without reference assessment.

    Inputs and precondition exceptions match solve_poisson. An unsuccessful
    returned execution has no candidate. SUCCESS certifies execution and finite
    field representation, not boundary or reference-error compliance. No reference
    provider, evaluator or combined solver is invoked.
    """
    started = perf_counter()
    candidate, report, _ = _run_poisson(
        problem, max_iterations=max_iterations, assess_reference=False
    )
    if candidate is not None:
        try:
            validate_field(candidate)
        except ValueError as exc:
            candidate = None
            report = replace(report, status="FAILED", message=f"Invalid field: {exc}")
    report = replace(report, elapsed_seconds=perf_counter() - started)
    return candidate, execution_from_report(
        report, timing_scope="generation including setup/JIT and field copy"
    )
