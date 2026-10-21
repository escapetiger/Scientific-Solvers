"""Backend-free descriptions and evidence for the manufactured Poisson pilot."""

import math
from dataclasses import dataclass
from typing import Literal

MESHES = (8, 16, 32, 64)
QUADRATURE_DEGREE = 8
BOUNDARY_TOLERANCE = 1e-10
RATE_WINDOW = (1.7, 2.3)


@dataclass(frozen=True)
class PoissonProblem:
    """Solve -Delta u = 2*pi**2*sin(pi*x)*sin(pi*y) on the unit square.

    Zero Dirichlet data apply on the whole boundary. ``cells_per_axis``
    selects a uniform triangular grid with scalar P1 Lagrange elements.
    The bounded pilot permits 2 through 256 cells per coordinate.
    """

    cells_per_axis: int = 8

    def __post_init__(self) -> None:
        if type(self.cells_per_axis) is not int or not 2 <= self.cells_per_axis <= 256:
            raise ValueError("cells_per_axis must be an integer in [2, 256].")


@dataclass(frozen=True)
class Solution:
    """Detached scalar P1 field on the unit square, CPU float64 only.

    ``coordinates`` has shape (N, 2), ``values`` shape (N,), and
    ``triangles`` shape (T, 3), indexing the nodal ordering in both arrays.
    Tuples own copied data; no native buffers, communicator or solver survives.
    No arbitrary-point sampling, extrapolation, gradients or serialization API
    is promised. Linear interpolation within the stored triangles defines the field.
    """

    coordinates: tuple[tuple[float, float], ...]
    values: tuple[float, ...]
    triangles: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class SolveReport:
    """Execution facts only; positive KSP reason does not certify accuracy."""

    status: Literal["SUCCESS", "FAILED"]
    ksp_reason: int
    iterations: int
    elapsed_seconds: float
    message: str
    options_prefix: str
    ksp_type: str
    pc_type: str
    relative_tolerance: float
    absolute_tolerance: float
    max_iterations: int


@dataclass(frozen=True)
class ValidationReport:
    """Continuous-reference error measurement and a boundary-only criterion.

    PASS means the finite measured field satisfies the declared boundary
    tolerance; it is not a convergence-study certificate or an L2 error bound.
    """

    status: Literal["PASS", "FAIL"]
    relative_l2_error: float
    reference_l2_norm: float
    boundary_max_abs: float
    quadrature_degree: int = QUADRATURE_DEGREE
    reference: str = "Continuous sin(pi*x)*sin(pi*y), not an interpolant"
    criterion: str = "Finite reference measurement; boundary max <= 1e-10"


def refinement_rates(
    meshes: tuple[int, ...], errors: tuple[float, ...]
) -> tuple[float, ...]:
    """Validate a P1 L2 refinement study against the predeclared order-2 gate.

    Require at least four increasing grids, positive finite decreasing errors,
    and the last two rates in [1.7, 2.3]. Raise ValueError for malformed data,
    RuntimeError for failure of the numerical criterion.
    """
    if len(meshes) != len(errors) or len(meshes) < 4:
        raise ValueError("At least four matching mesh/error pairs are required.")
    for n in meshes:
        PoissonProblem(n)
    if any(b <= a for a, b in zip(meshes, meshes[1:])):
        raise ValueError("Meshes must be strictly increasing.")
    if any(not math.isfinite(e) or e <= 0 for e in errors):
        raise ValueError("Errors must be finite and positive.")
    rates = tuple(
        math.log(a / b) / math.log(n1 / n0)
        for a, b, n0, n1 in zip(errors, errors[1:], meshes, meshes[1:])
    )
    if any(b >= a for a, b in zip(errors, errors[1:])):
        raise RuntimeError("Refinement errors must decrease.")
    if not all(RATE_WINDOW[0] <= rate <= RATE_WINDOW[1] for rate in rates[-2:]):
        raise RuntimeError(f"Last two L2 rates outside {RATE_WINDOW}: {rates}")
    return rates
