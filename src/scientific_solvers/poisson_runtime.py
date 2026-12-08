"""Reference-free serial FEniCSx operations for the approved two-mode problem.

Native objects are explicitly owned by PoissonSystem; use its context manager.
Assembly is a measured diagnostic cost, not a hidden reference solve. No analytical
solution, assessment module, dataset reader or neural framework is imported.
"""

import math
from time import perf_counter
from typing import Any
from uuid import uuid4

from scientific_solvers.contracts import Execution, finite_number
from scientific_solvers.p1 import validate_field
from scientific_solvers.poisson import PoissonProblem, Solution


class PoissonSystem:
    """Owned real-float64 FEM system, reference coordinates with physical map (Lx,y).

    Native-library types stay at this optional boundary. n is fixed per system;
    algebraic relative Euclidean residual is mesh dependent, not a PDE error bound.
    Constant b is imposed strongly. No solve occurs during construction.
    """

    def __init__(self, parameters: dict[str, float], n: int = 32) -> None:
        if set(parameters) != {"A", "beta", "kappa", "L", "b"} or not all(
            finite_number(v) for v in parameters.values()
        ):
            raise ValueError("Five finite physical parameters required")
        self.parameters = {k: float(v) for k, v in parameters.items()}
        if min(self.parameters[k] for k in ("A", "kappa", "L")) <= 0:
            raise ValueError("Positive amplitude, conductivity and geometry required")
        PoissonProblem(n)
        self.n = n
        started = perf_counter()
        import dolfinx
        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        if dolfinx.__version__ != "0.11.0" or MPI.COMM_WORLD.size != 1:
            raise RuntimeError("DOLFINx 0.11.0, one MPI rank required")
        if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
            raise RuntimeError("Real float64 PETSc required")
        self._np = np
        self._PETSc = PETSc
        self._comm = MPI.COMM_WORLD
        self._closed = False
        domain = mesh.create_unit_square(
            self._comm, n, n, cell_type=mesh.CellType.triangle
        )
        space = fem.functionspace(domain, ("Lagrange", 1))
        facets = mesh.locate_entities_boundary(
            domain, 1, lambda x: np.ones(x.shape[1], bool)
        )
        dofs = fem.locate_dofs_topological(space, 1, facets)
        self._boundary = dofs
        p = self.parameters
        bc = fem.dirichletbc(np.float64(p["b"]), dofs, space)
        constants = {k: fem.Constant(domain, np.float64(p[k])) for k in p}
        x = ufl.SpatialCoordinate(domain)
        f = (
            constants["A"]
            * math.pi**2
            * (
                (1 + constants["L"] ** -2) * ufl.sin(math.pi * x[0])
                + constants["beta"]
                * (1 + 4 * constants["L"] ** -2)
                * ufl.sin(2 * math.pi * x[0])
            )
            * ufl.sin(math.pi * x[1])
        )
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 8})
        a = fem.form(
            constants["kappa"]
            * (u.dx(0) * v.dx(0) / constants["L"] + constants["L"] * u.dx(1) * v.dx(1))
            * dx
        )
        linear = fem.form(constants["L"] * f * v * dx)
        # PETSc matrix vector-creation callbacks borrow the DOLFINx index map.
        # Keep its mesh/space and form owners alive until after PETSc destruction.
        self._native_owners = (domain, space, a, linear, bc, constants)
        self._matrix: Any = petsc.assemble_matrix(a, bcs=[bc])
        self._matrix.assemble()
        self._rhs: Any = petsc.assemble_vector(linear)
        petsc.apply_lifting(self._rhs, [a], [[bc]])
        self._rhs.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        petsc.set_bc(self._rhs, [bc])
        coords = tuple(
            (float(x), float(y)) for x, y in space.tabulate_dof_coordinates()[:, :2]
        )
        triangles = tuple(
            (
                int(space.dofmap.cell_dofs(c)[0]),
                int(space.dofmap.cell_dofs(c)[1]),
                int(space.dofmap.cell_dofs(c)[2]),
            )
            for c in range(domain.topology.index_map(2).size_local)
        )
        self.geometry = Solution(coords, (p["b"],) * len(coords), triangles)
        validate_field(self.geometry)
        self.assembly_seconds = perf_counter() - started

    def __enter__(self) -> PoissonSystem:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._rhs.destroy()
            self._matrix.destroy()
            self._closed = True

    def _values(self, field: Solution) -> Any:
        if self._closed:
            raise RuntimeError("Closed native system")
        validate_field(field)

        def key(x: tuple[float, float]) -> tuple[int, int]:
            return round(x[0] * self.n), round(x[1] * self.n)

        lookup = {key(x): value for x, value in zip(field.coordinates, field.values)}
        if len(lookup) != len(self.geometry.values) or set(lookup) != {
            key(x) for x in self.geometry.coordinates
        }:
            raise ValueError("Candidate and FEM grid differ")

        def cells(s: Solution) -> set[tuple[tuple[int, int], ...]]:
            return {
                tuple(sorted(key(s.coordinates[i]) for i in t)) for t in s.triangles
            }

        if cells(field) != cells(self.geometry):
            raise ValueError("Candidate and native P1 cells differ")
        return self._np.array(
            [lookup[key(x)] for x in self.geometry.coordinates], dtype=self._np.float64
        )

    def indicator(self, field: Solution | None) -> dict[str, object]:
        started = perf_counter()
        if field is None:
            return {
                "relative_residual": None,
                "boundary": None,
                "seconds": perf_counter() - started,
            }
        values = self._values(field)
        u = self._matrix.createVecRight()
        r = self._rhs.copy()
        try:
            u.array[:] = values
            self._matrix.mult(u, r)
            r.aypx(-1, self._rhs)
            denominator = float(self._rhs.norm())
            result = float(r.norm()) / denominator if denominator > 1e-14 else None
            return {
                "relative_residual": result,
                "boundary": float(
                    self._np.max(
                        self._np.abs(values[self._boundary] - self.parameters["b"])
                    )
                ),
                "seconds": perf_counter() - started,
            }
        finally:
            u.destroy()
            r.destroy()

    def solve(
        self, initial: Solution | None = None, *, iterations: int = 1000
    ) -> tuple[Solution | None, Execution]:
        """Bounded CG/Jacobi correction or full solve; divergence yields no candidate."""
        if self._closed:
            raise RuntimeError("Closed native system")
        if type(iterations) is not int or not 1 <= iterations <= 1000:
            raise ValueError("Iteration budget must be in [1,1000]")
        started = perf_counter()
        P = self._PETSc
        solver = P.KSP().create(self._comm)
        u = self._matrix.createVecRight()
        reason = 0
        count = 0
        candidate = None
        message = "CG did not converge within budget"
        try:
            solver.setOptionsPrefix(f"ss_runtime_{uuid4().hex}_")
            solver.setOperators(self._matrix)
            solver.setType("cg")
            solver.getPC().setType("jacobi")
            solver.setTolerances(rtol=1e-12, atol=1e-14, max_it=iterations)
            solver.setInitialGuessNonzero(initial is not None)
            u.array[:] = 0 if initial is None else self._values(initial)
            solver.solve(self._rhs, u)
            reason = int(solver.getConvergedReason())
            count = int(solver.getIterationNumber())
            if reason > 0 and bool(self._np.isfinite(u.array).all()):
                candidate = Solution(
                    self.geometry.coordinates,
                    tuple(float(v) for v in u.array),
                    self.geometry.triangles,
                )
                message = "CG converged; accuracy assessed separately"
        except P.Error as exc:
            message = f"PETSc error: {exc}"
        finally:
            solver.destroy()
            u.destroy()
        return candidate, {
            "status": "SUCCESS" if candidate is not None else "FAILED",
            "producer_id": "fenicsx-parameterized-poisson",
            "elapsed_seconds": perf_counter() - started,
            "timing_scope": "CG setup/solve/detached export; assembly separate",
            "message": message,
            "details": {
                "ksp_reason": reason,
                "iterations": count,
                "max_iterations": iterations,
                "assembly_seconds": self.assembly_seconds,
            },
        }
