"""Reusable classical solvers and finite element observations on a common grid."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import comb, prod
from types import MappingProxyType
from typing import Any

import numpy as np

from .catalog import ALL_EQUATIONS
from .discretizations import (
    FEM_METHODS,
    canonical_method,
    requires_grid,
    series_method,
    settings,
    uses_balance_law,
)
from .fem.collocation import stages
from .inputs import Inputs
from .mesh import Array, Mesh
from .numerical.evolve import Progress
from .problems import Problem
from .solution import Solution
from .solve import solve

type Record = dict[str, Any]
_KEYS = {
    "degree",
    "penalty",
    "solver",
    "enrichment",
    "assembly",
    "integrator",
    "scheme",
}


def max_degree(family: str, method: str) -> int:
    d = ALL_EQUATIONS[family].dimension
    if family == "elasticity_3d" and method in ("cg", "dg"):
        # Three coupled displacement components in each local block.
        return 4 if method == "dg" else 5
    if method == "cr":
        return 1
    if method.startswith("q_"):
        return 3 if d == 3 else 4
    if d == 3 and method in ("nd", "rt", "dpg", "hdg", "mixed", "hybrid", "iga"):
        return 3
    if method in ("cg", "dg", "central", "supg"):
        # The study budget below also accounts for actual cell and frame counts.
        if d == 1 and not uses_balance_law(family):
            return 32
        return (16, 10, 7)[d - 1]
    return (6, 5, 4)[d - 1]


class StudyLimit(ValueError):
    """An interactive study that can be resized in Solver setup."""


def scheme_options(
    p: Problem, mesh: Mesh, method: str, values: Record, frames: int
) -> Record:
    if not isinstance(values, dict) or not values.keys() <= _KEYS:
        raise ValueError("Unexpected finite element controls.")
    controls = values
    if any(v is None for v in controls.values()):
        raise ValueError("Provide a value for each selected finite element setting.")
    original, tag = series_method(method)
    method = canonical_method(p.family, original)
    if method not in FEM_METHODS:
        raise ValueError("Select a finite element formulation for the scheme.")
    if tag is not None:
        if controls.get("degree", tag) != tag:
            raise ValueError("Comparison degree must match the study label.")
        controls = {**controls, "degree": tag}
    opts: Record = settings(p.family, original, **controls)
    if opts.get("scheme") == "galerkin" and not p.periodic:
        raise StudyLimit(
            "Use periodic boundaries for smooth Galerkin Burgers or select graph stabilization."
        )
    d = mesh.dimension
    n = len(mesh.cells)
    degree = int(opts["degree"])
    if degree > max_degree(p.family, method):
        raise ValueError(
            f"Use degree at most {max_degree(p.family, method)} for this interactive method."
        )
    if opts.get("enrichment", 0) > 3:
        raise ValueError("Use test enrichment at most three in an interactive study.")
    tensor = method.startswith("q_")
    if requires_grid(method) and mesh.kind != "structured":
        raise ValueError(
            f"{FEM_METHODS[method].name} needs a structured mesh. Change the mesh in Solver setup."
        )
    # Bound dense local blocks, face couplings, histories and sparse solves
    # before any high-order tables or factorizations are allocated.
    sample_degree = degree * d if tensor or method == "iga" else degree
    width_for_probes = (
        d if method in ("mixed", "hybrid", "q_mixed") else len(p.equation.fields)
    )
    samples = n * comb(sample_degree + d, d) * frames * width_for_probes
    width = comb(degree + d, d)
    # Wave displacement and velocity share one scalar system.
    coupled = 1 if p.model == "wave" else len(p.equation.fields)
    unknowns = width * coupled
    local = unknowns
    if tensor:
        n = prod(len(np.unique(col)) - 1 for col in mesh.points.T)
        local = (degree + 1) ** d * coupled
        if method == "q_mixed":
            local = (degree + 1) * degree ** (d - 1) * d + degree**d
        unknowns = local * n
        if method in ("q_dg", "q_central"):
            local *= 2
    elif method == "iga":
        local = (degree + 1) ** d
        unknowns = prod(len(np.unique(col)) + degree - 1 for col in mesh.points.T)
    else:
        if method in ("mixed", "hybrid"):
            local = width * d + comb(degree + d - 1, d)
            unknowns = local
        if method in ("dpg", "hdg", "hybrid"):
            trace = (d + 1) * comb(degree + d - 1, d - 1)
            local += trace
            unknowns += trace
        if method == "dpg":
            local += comb(degree + opts["enrichment"] + d, d)
        if method in ("dg", "iipg", "nipg") and not uses_balance_law(p.family, opts):
            local *= 2
        unknowns *= n
        if uses_balance_law(p.family, opts):
            # The components share the same scalar test/trial maps. No
            # dense block coupling all fields is formed.
            local = width
            if degree == 1:
                return opts
            if method != "dg":
                # Continuous DOFs on each edge or face occur only once.
                unknowns = min(
                    unknowns,
                    (len(mesh.points) + len(mesh.cells) * (width - d - 1))
                    * len(p.equation.fields),
                )
            if (
                p.family.endswith("_cfd")
                and degree > 1
                and (2 * degree) ** d * width * (d + 1) > 4_000_000
            ):
                raise StudyLimit(
                    "Reduce the gas polynomial degree for viscous quadrature."
                )
    if opts.get("integrator") == "radau" or opts.get("scheme") == "galerkin":
        # Keep the stage matrices and shifted factorizations within the
        # interactive session's CPU memory budget.
        work = stages(degree)
        if (
            work * n * local**2 > 12_000_000
            or work * unknowns > (100_000, 40_000, 12_000)[d - 1]
        ):
            raise StudyLimit("Reduce resolution or degree for implicit Radau stages.")
    if (
        samples > 2_000_000
        or n * local**2 > 6_000_000
        or unknowns
        > (
            # Gas transport assembles one spatial graph shared across
            # every component. Count the fields separately for storage.
            (60_000 if d < 3 else 8_000 * len(p.equation.fields))
            if uses_balance_law(p.family, opts)
            else (48_000 if d < 3 else 14_000)
        )
        or frames * unknowns > 2_000_000
    ):
        raise StudyLimit(
            f"Reduce resolution, degree or saved frames for {FEM_METHODS[method].name} in Solver setup."
        )
    return opts


@dataclass(frozen=True, slots=True)
class Scheme:
    """A reusable finite element formulation. Bind its defaults to the problem."""

    method: str = "cg"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.method) is not str or self.method not in FEM_METHODS:
            raise ValueError("Choose a classical finite element scheme.")
        if (
            not isinstance(self.options, Mapping)
            or not self.options.keys() <= _KEYS
            or any(type(v) not in (int, float, str) for v in self.options.values())
        ):
            raise ValueError("Check the scheme settings.")
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))

    @classmethod
    def from_dict(cls, raw: Record) -> "Scheme":
        if (
            not isinstance(raw, dict)
            or "method" not in raw
            or not raw.keys() <= {"method", "options"}
        ):
            raise ValueError("Choose a scheme and its finite element options.")
        return cls(raw["method"], raw.get("options", {}))

    def to_dict(self) -> Record:
        return {"method": self.method, "options": dict(self.options)}

    def bind(self, problem: Problem, mesh: Mesh, frames: int) -> "Scheme":
        """Validate mesh, method and observation costs before any solve."""
        opts = scheme_options(problem, mesh, self.method, dict(self.options), frames)
        return Scheme(self.method, opts)

    def solve(
        self,
        problem: Problem,
        mesh: Mesh,
        *,
        inputs: Inputs | None = None,
        frames: int = 11,
        dt: float | None = None,
        max_steps: int = 50_000,
        progress: Progress | None = None,
    ) -> Solution:
        return solve(
            problem,
            mesh,
            method=self.method,
            inputs=inputs,
            frames=frames,
            dt=dt,
            max_steps=max_steps,
            progress=progress,
            **self.options,
        )


def nodal_observations(solution: Solution) -> Array:
    """Reduce a field to vertex samples for a nodal operator.

    Continuous data use the stored vertex samples. For a broken field use a
    volume-weighted trace average on each vertex star. This is a defined
    observation of the solution, not a replacement of its native coefficients.
    """
    if not solution.broken:
        return solution.values
    mesh = solution.mesh
    ids = mesh.cells.ravel()
    weights = np.repeat(mesh.volumes, mesh.dimension + 1)
    divisor = np.bincount(ids, weights=weights, minlength=len(mesh.points))
    if (divisor <= 0).any():
        raise ValueError("Cannot sample an isolated vertex.")
    values = np.empty((len(solution.times), len(mesh.points), len(solution.fields)))
    for t, frame in enumerate(solution.values):
        for c, series in enumerate(frame.T):
            values[t, :, c] = np.bincount(ids, weights=series * weights) / divisor
    return values
