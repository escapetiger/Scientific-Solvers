"""Steady conduction with a reusable neural element around each insulated hole.

The unit-conductivity plate has prescribed temperatures on the left and
right. The remaining boundary, including every hole, has zero outward flux.
Solve on physical P1 triangles. All numerical work is on CPU in binary64.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .._checks import Row, count, number, positive, row
from ..diffusion import Scalar
from ..elements import LAYERS, RAYS, RingOperator, RingSamples
from ..fields import Triangle, Vertex
from .noem import ElementStats, _max, _scatter

_HALF = 0.4
_RADIUS = 0.15


@dataclass(frozen=True, slots=True)
class PlateField:
    """Physical P1 values and actual counterclockwise triangles around holes.

    The first exterior_triangles cells are in the conventional collars.
    The rest resolve each ring in row-major order, from the bottom left.
    """

    width: float
    holes_per_axis: int
    vertices: tuple[Vertex, ...]
    triangles: tuple[Triangle, ...]
    values: Row
    exterior_triangles: int

    def __post_init__(self) -> None:
        positive(self.width, "plate width")
        count(self.holes_per_axis, "holes per direction")
        if (
            type(self.vertices) is not tuple
            or type(self.triangles) is not tuple
            or not self.vertices
        ):
            raise ValueError("Invalid plate arrays.")
        n = len(self.vertices)
        row(self.values, n, "temperatures")
        if count(self.exterior_triangles, "collar elements") >= len(self.triangles):
            raise ValueError("Expected exterior and interior triangles.")
        for point in self.vertices:
            row(point, 2, "physical coordinates")
        for tri in self.triangles:
            if (
                type(tri) is not tuple
                or len(tri) != 3
                or any(type(i) is not int or not 0 <= i < n for i in tri)
            ):
                raise ValueError("Invalid connectivity.")
            (x, y), (a, b), (c, d) = (self.vertices[i] for i in tri)
            if (a - x) * (d - y) <= (b - y) * (c - x):
                raise ValueError("Expected a positive triangle area.")


def _stiffness(points: Any, triangles: Any) -> Any:
    """Exact unit-conductivity P1 energy on counterclockwise triangles."""
    import numpy as np
    from scipy.sparse import coo_matrix

    xy = points[triangles]
    a, b, c = xy.transpose(1, 0, 2)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
        b[:, 1] - a[:, 1]
    )
    if not (det > 0).all():
        raise ValueError("Degenerate plate geometry.")
    normals = np.stack((c - b, a - c, b - a), axis=1)
    local = (normals @ normals.transpose(0, 2, 1)) / (2 * det[:, None, None])
    size = len(points)
    ij = (np.repeat(triangles, 3, axis=1).ravel(), np.tile(triangles, (1, 3)).ravel())
    return coo_matrix((local.ravel(), ij), shape=(size, size)).tocsr()


def _ring(refine: int) -> tuple[Any, Any, Any, Any]:
    """The first ring is shared with the outer collar. Last ring is insulated."""
    import numpy as np

    n = RAYS * refine
    m = n // 4
    i = np.arange(m)
    path = np.vstack(
        (
            np.c_[i, 0 * i],
            np.c_[0 * i + m, i],
            np.c_[m - i, 0 * i + m],
            np.c_[0 * i, m - i],
        )
    )
    outer = (_HALF / m) * (2 * path - m)
    inner = _RADIUS * outer / np.linalg.norm(outer, axis=1, keepdims=True)
    t = np.linspace(0, 1, LAYERS * refine + 1)[:, None, None]
    points = ((1 - t) * outer + t * inner).reshape(-1, 2)
    a = np.arange(n * LAYERS * refine)
    b = a + 1 - ((a + 1) % n == 0) * n
    triangles = np.vstack((np.c_[a, b, b + n], np.c_[a, b + n, a + n]))
    return points, triangles, path + m // 2, _stiffness(points, triangles)


def ring_samples(*, seed: int, samples: int = 128) -> RingSamples:
    """Offline harmonic extension of independent square traces to an insulated hole."""
    import numpy as np
    from scipy.sparse.linalg import splu

    if count(samples, "samples", RAYS) > 1024:
        raise ValueError("Use at most 1024 ring training samples.")
    rng = np.random.default_rng(count(seed, "seed", 0))
    _, _, _, k = _ring(1)
    g = rng.uniform(-1, 1, (samples, RAYS))
    values = splu(k[RAYS:, RAYS:].tocsc()).solve(-(k[RAYS:, :RAYS] @ g.T)).T
    return RingSamples(
        tuple(map(tuple, g.tolist())), tuple(map(tuple, values.tolist()))
    )


def _collars(
    n: int, pitch: float, refine: int, path: Any
) -> tuple[Any, Any, Any, Any, Any]:
    """Build the exterior mesh once. Every local boundary references shared nodes."""
    import numpy as np

    m = 4 * refine
    size = 4 * m * n
    q = np.arange(size + 1)
    axis = np.interp(
        q % (4 * m),
        [0, m, 3 * m, 4 * m],
        [0.0, pitch / 2 - _HALF, pitch / 2 + _HALF, pitch],
    )
    axis += q // (4 * m) * pitch
    inner = (q % (4 * m) > m) & (q % (4 * m) < 3 * m)
    keep = ~(inner[:, None] & inner)
    grid: Any = np.full(keep.shape, -1, dtype=np.int64)
    grid[keep] = np.arange(int(keep.sum()))
    rows, cols = np.nonzero(keep)
    points = np.c_[axis[cols], axis[rows]]
    wall = (cols == 0) | (cols == size)
    centers = (q[:-1] % (4 * m) >= m) & (q[:-1] % (4 * m) < 3 * m)
    j, i = np.nonzero(~(centers[:, None] & centers))
    a, b, c, d = grid[j, i], grid[j, i + 1], grid[j + 1, i], grid[j + 1, i + 1]
    triangles = np.vstack((np.c_[a, b, d], np.c_[a, d, c]))
    tiles = np.array([(i, j) for j in range(n) for i in range(n)])
    perimeter = 4 * m * tiles[:, None, :] + path[None, :, :]
    sensors = grid[perimeter[:, :, 1], perimeter[:, :, 0]]
    return points, triangles, wall, sensors, (tiles + 0.5) * pitch


def _repeat(matrix: Any, ids: Any, size: int) -> Any:
    """Scatter matching copies of a sparse or dense element Hessian."""
    import numpy as np
    from scipy.sparse import coo_matrix

    local = coo_matrix(matrix)
    ij = (ids[:, local.row].ravel(), ids[:, local.col].ravel())
    return coo_matrix((np.tile(local.data, len(ids)), ij), shape=(size, size)).tocsc()


def _response(operator: RingOperator) -> Any:
    import numpy as np

    layers = []
    for i in range(LAYERS + 1):
        block = operator(i / LAYERS)
        if type(block) is not tuple or len(block) != RAYS:
            raise ValueError("Expected one prediction per ray.")
        layers.append([row(r, RAYS, "ring response") for r in block])
    if not np.array_equal(layers[0], np.eye(RAYS)):
        raise ValueError("The learned basis violates the interface trace.")
    return np.vstack(layers)


def solve_plate(
    trace: Scalar,
    *,
    holes_per_axis: int = 1,
    operator: RingOperator | None = None,
    refinement: int = 1,
) -> tuple[PlateField, ElementStats]:
    """Solve steady conduction on one plate or a square array of circular openings.

    Parameters
    ----------
    trace
        Prescribed temperature as a function of physical x and y, sampled
        only on the left and right sides. Top, bottom and holes are insulated.
    holes_per_axis
        One gives the side-1.6 plate. For a repeated plate the side is
        1.5 times the number of openings per axis (two to ten).
    operator
        One frozen square-to-ring operator shared by every hole. Omit
        it to solve the matched full P1 system.
    refinement
        One for the trained motif. A value of two doubles linear resolution
        for a finer classical check, up to five holes per axis.

    Returns
    -------
    PlateField, ElementStats
        A physical triangle field with no cells inside the polygonal openings.
        A mesh node on a hole is a predicted unknown in each neural element.
    """
    import numpy as np
    from scipy.sparse.linalg import splu

    n = count(holes_per_axis, "holes per direction")
    if (
        count(refinement, "refinement") > 2
        or n * refinement > 10
        or (operator is not None and refinement != 1)
    ):
        raise ValueError("Unsupported plate size or refinement.")
    if not callable(trace) or (operator is not None and not callable(operator)):
        raise TypeError("Expected callable trace and optional ring network.")
    start = perf_counter()
    pitch = 1.6 if n == 1 else 1.5
    xy, triangles, path, k = _ring(refinement)
    points, cells, wall, sensors, centers = _collars(n, pitch, refinement, path)
    exterior = _stiffness(points, cells)
    rays = RAYS * refinement
    interior = len(xy) - rays
    inside: Any = len(points) + np.arange(n * n * interior).reshape(n * n, interior)
    ids = np.column_stack((sensors, inside))
    total = len(points) + inside.size
    inference = defect = 0.0
    transform: Any = None
    if operator is None:
        count_active = total
        extended = exterior.copy()
        extended.resize((total, total))
        hessian = extended.tocsc() + _repeat(k, ids, total)
    else:
        tick = perf_counter()
        transform = _response(operator)
        inference = perf_counter() - tick
        action = k @ transform
        defect = _max(action[rays:])
        count_active = len(points)
        hessian = exterior.tocsc() + _repeat(
            transform.T @ action, sensors, count_active
        )
    fixed = np.flatnonzero(wall)
    prescribed = np.array(
        [number(trace(float(x), float(y)), "temperature") for x, y in points[fixed]]
    )
    free = np.setdiff1d(np.arange(count_active), fixed)
    field = np.zeros(total)
    field[fixed] = prescribed
    rhs = -(hessian[free][:, fixed] @ prescribed)
    unknowns = hessian[free][:, free].tocsc()
    ready = perf_counter()
    factor = splu(unknowns)
    factored = perf_counter()
    field[free] = factor.solve(rhs)
    solved = perf_counter()
    if transform is not None:
        field[inside] = field[sensors] @ transform[rays:].T
    recovered = perf_counter()
    retained = field[:count_active]
    projected = _max((hessian @ retained)[free]) / max(
        1e-14, _max(abs(hessian).sum(axis=1)) * _max(retained)
    )
    residual = np.zeros(total)
    residual[: len(points)] = exterior @ field[: len(points)]
    _scatter(residual, ids, (k @ field[ids].T).T)
    residual[fixed] = 0.0
    bound = np.zeros(total)
    bound[: len(points)] = np.asarray(abs(exterior).sum(axis=1)).ravel()
    _scatter(bound, ids, np.asarray(abs(k).sum(axis=1)).ravel())
    full = _max(residual) / max(1e-14, _max(bound) * _max(field))
    measured = perf_counter()
    all_points = np.vstack(
        (points, (centers[:, None, :] + xy[None, rays:, :]).reshape(-1, 2))
    )
    all_triangles = np.vstack((cells, ids[:, triangles].reshape(-1, 3)))
    result = PlateField(
        pitch * n,
        n,
        tuple(map(tuple, all_points.tolist())),
        tuple(map(tuple, all_triangles.tolist())),
        tuple(field.tolist()),
        len(cells),
    )
    return result, ElementStats(
        total,
        count_active,
        len(free),
        n * n if operator is not None else 0,
        len(cells) if operator is not None else len(all_triangles),
        LAYERS + 1 if operator is not None else 0,
        projected,
        full,
        defect,
        0.0,
        None,
        inference,
        ready - start - inference,
        factored - ready,
        solved - factored,
        recovered - solved,
        measured - recovered,
    )
