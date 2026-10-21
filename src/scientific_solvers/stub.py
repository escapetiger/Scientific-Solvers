"""Deterministic polynomial nodal producer; neither a neural model nor PDE solve."""

from time import perf_counter

from scientific_solvers.contracts import Execution
from scientific_solvers.p1 import Coordinates, Triangles, validate_stub_grid
from scientific_solvers.poisson import Solution


def generate_polynomial_stub(
    n: int, coordinates: Coordinates, triangles: Triangles
) -> tuple[Solution, Execution]:
    """Return the P1 interpolant of 16*x*(1-x)*y*(1-y) on a supplied grid.

    Invalid geometry raises ValueError. Geometry is immutable and independently
    supplied; no reference, field values, solver or evaluator is an input.
    Successful generation certifies no PDE accuracy or learned capability.
    """
    started = perf_counter()
    validate_stub_grid(n, coordinates, triangles)
    values = tuple(16 * x * (1 - x) * y * (1 - y) for x, y in coordinates)
    return Solution(coordinates, values, triangles), {
        "status": "SUCCESS",
        "producer_id": "deterministic-polynomial-stub",
        "elapsed_seconds": perf_counter() - started,
        "timing_scope": "generation including geometry validation",
        "message": "P1 interpolant of fixed polynomial nodal values; not an exact solve",
        "details": {},
    }
