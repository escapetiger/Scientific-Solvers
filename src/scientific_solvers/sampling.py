"""Transfer between real simplex connectivity and Cartesian observation grids."""

from collections.abc import Iterator, Sequence
from math import prod

import numpy as np
from numpy.typing import ArrayLike

from .mesh import Array, Indices, Mesh, real


def locate(
    mesh: Mesh, point: ArrayLike, *, cell: int | None = None, broken: bool = False
) -> tuple[int, Array]:
    """Find a containing cell and its barycentric weights on the actual mesh."""
    p = real(point, "point")
    if p.shape != (mesh.dimension,):
        raise ValueError("Invalid point dimension.")
    if cell is not None and (type(cell) is not int or not 0 <= cell < len(mesh.cells)):
        raise ValueError("Invalid cell.")
    candidates = np.arange(len(mesh.cells)) if cell is None else np.array([cell])
    offsets = p - mesh.points[mesh.cells[candidates, 0]]
    weights = np.einsum("ni,nji->nj", offsets, mesh.gradients[candidates])
    weights[:, 0] += 1.0
    hits = np.flatnonzero(np.min(weights, axis=1) >= -1.0e-11)
    if not len(hits):
        raise ValueError("Point outside the requested cell or mesh.")
    if len(hits) > 1 and broken:
        raise ValueError("Specify a cell to choose a discontinuous trace.")
    return int(candidates[hits[0]]), np.asarray(weights[hits[0]])


def _check_grid(mesh: Mesh, axes: Sequence[ArrayLike]) -> tuple[Array, ...]:
    if len(axes) != mesh.dimension:
        raise ValueError("Provide one coordinate vector per mesh axis.")
    grid = tuple(real(x, "grid axis") for x in axes)
    for x, (a, b) in zip(grid, mesh.bounds, strict=True):
        if x.ndim != 1 or not len(x) or np.any(np.diff(x) <= 0):
            raise ValueError("Grid axes must be nonempty and strictly increasing.")
        if x[0] < a or x[-1] > b:
            raise ValueError("Grid coordinates lie outside the mesh.")
    return grid


def _stencils(
    mesh: Mesh, grid: tuple[Array, ...]
) -> Iterator[tuple[Indices, Indices, Array]]:
    """Yield point indices, containing cells and P1 coefficients in bounded batches."""
    corners = mesh.points[mesh.cells]
    lower = corners.min(axis=1)
    upper = corners.max(axis=1)
    first = np.empty(lower.shape, dtype=np.int64)
    widths = np.empty_like(first)
    for i, x in enumerate(grid):
        first[:, i] = np.searchsorted(x, lower[:, i])
        stop = np.searchsorted(x, upper[:, i], side="right")
        widths[:, i] = stop - first[:, i]
    ends = np.cumsum(widths.prod(axis=1))
    batch = 65536
    for start in range(0, int(ends[-1]), batch):
        pair = np.arange(start, min(start + batch, int(ends[-1])))
        cells = np.searchsorted(ends, pair, side="right")
        # Count back from the exclusive end of each box to get its local index.
        offset = ends[cells] - 1 - pair
        point = np.empty((len(pair), mesh.dimension))
        target = np.zeros_like(pair)
        for i, x in enumerate(grid):
            offset, j = np.divmod(offset, widths[cells, i])
            coord = first[cells, i] + j
            point[:, i] = x[coord]
            target = target * len(x) + coord
        delta = point - corners[cells, 0]
        weights = np.einsum("ni,nji->nj", delta, mesh.gradients[cells])
        weights[:, 0] += 1.0
        inside = np.min(weights, axis=1) >= -1.0e-11
        if np.any(inside):
            yield target[inside], cells[inside], weights[inside]


def grid_values(mesh: Mesh, local: Array, axes: Sequence[ArrayLike]) -> Array:
    """Evaluate cell-local P1 fields on a tensor grid using the actual simplices.

    Candidate pairs are generated in batches from each simplex bounding box.
    At a shared point average the incident traces with equal weights. No
    auxiliary triangulation is constructed, including for nonuniform grids.
    """
    grid = _check_grid(mesh, axes)
    shape = tuple(len(x) for x in grid)
    hits = np.zeros(prod(shape), dtype=np.int64)
    out = np.zeros((len(hits), local.shape[-1]))
    for flat, cells, weights in _stencils(mesh, grid):
        values = np.einsum("ni,nij->nj", weights, local[cells])
        np.add.at(out, flat, values)
        np.add.at(hits, flat, 1)
    if np.any(hits == 0):
        raise ValueError("A grid point could not be located inside a simplex.")
    out /= hits[:, None]
    return out.reshape(*shape, local.shape[-1])


def project_to_nodes(
    mesh: Mesh, axes: Sequence[ArrayLike], values: Array, periodic: tuple[int, ...]
) -> Array:
    """Lumped P1 projection from point samples with dual-box quadrature.

    Each original sample contributes to the continuous test functions once,
    even if it is incident on several elements. Periodic copies of a test
    function are identified before division by its discrete mass.
    """
    grid = _check_grid(mesh, axes)
    if values.ndim != 2 or len(values) != prod(map(len, grid)):
        raise ValueError("Field samples must match the Cartesian grid.")
    volumes = np.ones(1)
    for x, (a, b) in zip(grid, mesh.bounds, strict=True):
        widths = np.diff(np.r_[a, 0.5 * (x[1:] + x[:-1]), b])
        volumes = np.multiply.outer(volumes, widths).ravel()
    view = mesh.identify(periodic)
    size = int(view.max()) + 1
    mass = np.zeros(size)
    rhs = np.zeros((size, values.shape[1]))
    seen = np.zeros(len(values), dtype=bool)
    for flat, cells, weights in _stencils(mesh, grid):
        # The P1 test trace is continuous. Choose one incident cell only.
        ids, first = np.unique(flat, return_index=True)
        take = first[~seen[ids]]
        if not len(take):
            continue
        idx = flat[take]
        seen[idx] = True
        nodes = view[mesh.cells[cells[take]]]
        phi = np.maximum(weights[take], 0.0)
        phi *= (volumes[idx] / phi.sum(axis=1))[:, None]
        np.add.at(mass, nodes, phi)
        np.add.at(rhs, nodes, phi[:, :, None] * values[idx, None, :])
    if not seen.all():
        raise ValueError("A file sample lies outside the mesh.")
    if np.any(mass <= 0):
        raise ValueError(
            "Some vertices have no file samples in their support. Coarsen the mesh or use point interpolation."
        )
    return (rhs / mass[:, None])[view]
