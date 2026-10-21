"""Bounded uniform unit-square P1 geometry, not a general mesh framework."""

import math

from scientific_solvers.contracts import finite_number
from scientific_solvers.poisson import PoissonProblem, Solution

type Coordinates = tuple[tuple[float, float], ...]
type Triangles = tuple[tuple[int, int, int], ...]


def canonical_grid(n: int) -> tuple[Coordinates, Triangles]:
    """Geometry-only row-major grid; each square has a SW-to-NE diagonal."""
    PoissonProblem(n)
    coordinates = tuple((i / n, j / n) for j in range(n + 1) for i in range(n + 1))
    triangles: list[tuple[int, int, int]] = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            triangles.extend(((a, b, d), (a, d, c)))
    return coordinates, tuple(triangles)


def determinant(coordinates: Coordinates, triangle: tuple[int, int, int]) -> float:
    a, b, c = (coordinates[i] for i in triangle)
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def validate_field(field: Solution) -> int:
    """Validate T002's uniform-grid P1 field, allowing native node/cell ordering.

    Both uniform diagonal conventions and either cell orientation are accepted
    for existing native fields. This does not validate arbitrary triangulations.
    Coordinates may differ from i/n by at most 2e-14 (roundoff on the unit square).
    Canonical connectivity comparison proves coverage; area alone is insufficient.
    """
    if not isinstance(field, Solution):
        raise ValueError("Expected a Solution.")
    if not all(
        type(x) is tuple for x in (field.coordinates, field.values, field.triangles)
    ):
        raise ValueError("Field storage must be immutable tuples.")
    n = math.isqrt(len(field.coordinates)) - 1
    PoissonProblem(n)
    if len(field.coordinates) != (n + 1) ** 2 or len(field.values) != len(
        field.coordinates
    ):
        raise ValueError("Invalid coordinate/value counts.")
    if len(field.triangles) != 2 * n * n or not all(
        finite_number(v) for v in field.values
    ):
        raise ValueError("Invalid cell count or non-finite scalar values.")
    node_ids = []
    for point in field.coordinates:
        if (
            type(point) is not tuple
            or len(point) != 2
            or not all(finite_number(v) for v in point)
        ):
            raise ValueError("Expected finite 2D coordinate tuples.")
        x, y = point
        if not (-2e-14 <= x <= 1 + 2e-14 and -2e-14 <= y <= 1 + 2e-14):
            raise ValueError("Coordinates outside the unit square.")
        i, j = round(x * n), round(y * n)
        if abs(x - i / n) > 2e-14 or abs(y - j / n) > 2e-14:
            raise ValueError("Coordinates are not a supported uniform grid.")
        node_ids.append(j * (n + 1) + i)
    if len(set(node_ids)) != (n + 1) ** 2:
        raise ValueError("Missing or duplicate grid nodes.")
    actual = set()
    for tri in field.triangles:
        if (
            type(tri) is not tuple
            or len(tri) != 3
            or any(type(i) is not int or not 0 <= i < len(node_ids) for i in tri)
            or len(set(tri)) != 3
        ):
            raise ValueError("Invalid triangle connectivity.")
        det = determinant(field.coordinates, tri)
        if not math.isfinite(det) or abs(det) <= 1e-15 / (n * n):
            raise ValueError("Degenerate triangle.")
        actual.add(frozenset(node_ids[i] for i in tri))
    _, triangles = canonical_grid(n)
    expected = {frozenset(t) for t in triangles}
    alternate: set[frozenset[int]] = set()
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            alternate.update((frozenset((a, b, c)), frozenset((b, d, c))))
    if len(actual) != 2 * n * n or (actual != expected and actual != alternate):
        raise ValueError("Missing, duplicate or unsupported cell coverage.")
    return n


def validate_stub_grid(n: int, coordinates: Coordinates, triangles: Triangles) -> None:
    """Require exactly the reviewed canonical supplied-grid strategy."""
    expected_coordinates, expected_triangles = canonical_grid(n)
    validate_field(Solution(coordinates, (0.0,) * len(coordinates), triangles))
    if coordinates != expected_coordinates or set(triangles) != set(expected_triangles):
        raise ValueError(
            "Stub requires canonical nodes and counterclockwise SW-NE cells."
        )
    if any(determinant(coordinates, t) <= 0 for t in triangles):
        raise ValueError("Stub cells must have positive areas.")
