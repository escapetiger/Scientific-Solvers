"""Method selection. A solve uses only the problem and its query-time inputs."""

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from ._checks import count
from .discretizations import (
    FEM_METHODS,
    canonical_method,
    methods_for,
    settings,
    uses_balance_law,
)
from .fem import Space as PolynomialSpace
from .finite_elements import run_fem
from .inputs import Inputs, initial_fields, prolong
from .mesh import Mesh, indices
from .neural.simplex import ElementOperator
from .numerical.condensation import Elements, Reduced, element_mesh
from .numerical.evolve import Progress, evolve
from .numerical.space import Matrix, Space
from .problems import Problem
from .solution import Solution


class FieldOperator(Protocol):
    def predict(
        self,
        problem: Problem,
        mesh: Mesh,
        inputs: Inputs,
        *,
        frames: int,
        progress: Progress,
    ) -> Solution: ...


def _quiet(phase: str, fraction: float, steps: int) -> None:
    pass


def solve(
    problem: Problem,
    mesh: Mesh,
    *,
    method: str | None = None,
    degree: int | None = None,
    solver: str | None = None,
    assembly: str | None = None,
    penalty: float | None = None,
    integrator: str | None = None,
    scheme: str | None = None,
    enrichment: int | None = None,
    inputs: Inputs | None = None,
    frames: int = 11,
    dt: float | None = None,
    max_steps: int = 50_000,
    operator: FieldOperator | ElementOperator | None = None,
    elements: ArrayLike | None = None,
    progress: Progress | None = None,
) -> Solution:
    """Solve with a compatible discretization, a fitted operator, or NOEM.

    A time step is an upper bound. Stability limits and observation times
    may shorten individual steps. NOEM selects coarse cells by index.
    """
    if method is None:
        method = methods_for(problem.family)[0]
    options = settings(
        problem.family,
        method,
        degree=degree,
        solver=solver,
        assembly=assembly,
        penalty=penalty,
        integrator=integrator,
        scheme=scheme,
        enrichment=enrichment,
    )
    if method != "noem" and elements is not None:
        raise ValueError("Only NOEM accepts an element layout.")
    if method not in ("neural", "noem") and operator is not None:
        raise ValueError("A finite element solve requires no trained model.")
    if not problem.end and dt is not None:
        raise ValueError("Steady problems have no time step.")
    count(max_steps, "maximum steps")
    count(frames, "frames", 1 if problem.end == 0 else 2)
    if problem.end == 0:
        frames = 1
    progress = progress if progress is not None else _quiet
    progress("Preparing", 0.0, 0)
    data = initial_fields(problem, mesh) if inputs is None else inputs
    data.check(problem, mesh)
    variant = canonical_method(problem.family, method)
    if variant in FEM_METHODS and not uses_balance_law(problem.family, options):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return run_fem(
                problem, mesh, method, data, frames, dt, max_steps, progress, options
            )
    if method == "neural":
        if dt is not None:
            raise ValueError("Neural prediction uses its fitted time grid.")
        if operator is None or isinstance(operator, ElementOperator):
            raise ValueError("Supply a trained field operator.")
        return operator.predict(problem, mesh, data, frames=frames, progress=progress)
    plan = None
    if method == "noem":
        if not isinstance(operator, ElementOperator):
            raise ValueError("Supply a trained element operator from fit_element().")
        ids = (
            np.arange(len(mesh.cells), dtype=np.int64)
            if elements is None
            else indices(elements, len(mesh.cells), "element")
        )
        full = element_mesh(mesh, ids)
        data = prolong(data, mesh, ids)
        data.check(problem, full)
        if problem.family == "advection":
            # Use the same Galerkin equation and time integrator as the
            # unreduced control. Only the mass factorization changes.
            basis = PolynomialSpace(full, periodic=problem.periodic)
            reduction = Elements.from_space(operator, basis, len(ids))

            def factor_mass(matrix: Matrix) -> Reduced:
                return Reduced(matrix, np.empty(0, dtype=np.int64), reduction)

            with np.errstate(over="raise", invalid="raise", divide="raise"):
                host = run_fem(
                    problem,
                    full,
                    "cg",
                    data,
                    frames,
                    dt,
                    max_steps,
                    progress,
                    settings(problem.family, "cg"),
                    mass_factor=factor_mass,
                )
            return Solution(
                problem,
                full,
                "noem",
                host.times,
                host.values,
                {**host.diagnostics, **reduction.diagnostics()},
            )
        space = Space(full, problem.periodic)
        plan = Elements.from_space(operator, space, len(ids))
    else:
        space = Space(
            mesh, problem.periodic, dg=method == "dg", degree=int(options["degree"])
        )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return evolve(
            problem,
            space,
            data,
            elements=plan,
            frames=frames,
            dt=dt,
            max_steps=max_steps,
            progress=progress,
        )
