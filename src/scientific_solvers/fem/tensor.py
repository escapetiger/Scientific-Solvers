"""Cartesian tensor-product elements, with a simplicial observation mesh."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import roots_legendre

from .._checks import count, polynomial_degree
from ..mesh import Array, Faces, Indices, Mask, Mesh, frozen, indices, real
from .quadrature import check_rule, polynomials
from .spaces import Space, _operator, _tags


@lru_cache(maxsize=32, typed=True)
def tensor_quadrature(dimension: int, degree: int) -> tuple[Array, Array]:
    """Product Gauss rule on the unit cube, exact to degree on each axis."""
    d = count(dimension, "dimension", 0)
    n = count(degree, "quadrature degree", 0) // 2 + 1
    if d > 3:
        raise ValueError("Use dimension zero to three.")
    check_rule(d, n)
    if not d:
        return frozen(np.empty((1, 0))), frozen(np.ones(1))
    u, w = roots_legendre(n)
    ids = np.indices((n,) * d).reshape(d, -1).T
    return frozen((u[ids] + 1) / 2), frozen(np.prod(w[ids] / 2, axis=1))


def _grid(shape: tuple[int, ...]) -> Indices:
    return np.indices(shape, dtype=np.int64).reshape(len(shape), -1).T


def _faces(shape: tuple[int, ...], lengths: Array, periodic: tuple[int, ...]) -> Faces:
    d = len(shape)
    box = _grid(shape)
    corners = _grid((2,) * d)
    left, right, ln, rn, areas, normals, tags = [], [], [], [], [], [], []
    for j in range(d):
        for side in (-1, 1):
            if side < 0 and j in periodic:
                continue
            ids = np.arange(len(box)) if side > 0 else np.flatnonzero(box[:, j] == 0)
            adjacent = box[ids].copy()
            adjacent[:, j] += side
            exterior = (adjacent[:, j] < 0) | (adjacent[:, j] >= shape[j])
            other = np.asarray(np.ravel_multi_index(adjacent.T, shape, mode="wrap"))
            if j not in periodic:
                other[exterior] = -1
            left.append(ids)
            right.append(other)
            normal = np.zeros((len(ids), d))
            normal[:, j] = side
            normals.append(normal)
            tags.append(np.where(other < 0, side * (j + 1), 0))
            areas.append(lengths[ids].prod(axis=-1) / lengths[ids, j])
            ln.append(
                np.tile(np.flatnonzero(corners[:, j] == int(side > 0)), (len(ids), 1))
            )
            rn.append(
                np.tile(np.flatnonzero(corners[:, j] == int(side < 0)), (len(ids), 1))
            )
    return Faces(
        frozen(np.concatenate(left)),
        frozen(np.concatenate(right)),
        frozen(np.vstack(ln)),
        frozen(np.vstack(rn)),
        frozen(np.vstack(normals)),
        frozen(np.concatenate(areas)),
        frozen(np.concatenate(tags)),
    )


def _degrees(family: str, d: int, p: int) -> tuple[tuple[int, ...], ...]:
    if family in ("H1", "L2"):
        return ((p,) * d,)
    if family == "ND":
        return tuple(tuple(p - int(i == j) for j in range(d)) for i in range(d))
    return tuple(tuple(p - int(i != j) for j in range(d)) for i in range(d))


def _number(
    box: Indices,
    shape: tuple[int, ...],
    order: tuple[int, ...],
    continuous: tuple[bool, ...],
    periodic: tuple[int, ...],
) -> tuple[Indices, Mask]:
    sites = _grid(tuple(p + 1 for p in order))
    dofs = np.zeros((len(box), len(sites)), dtype=np.int64)
    boundary = np.zeros((len(sites), len(order), 2), dtype=bool)
    for j, p in enumerate(order):
        stride = p if continuous[j] else p + 1
        width = shape[j] * stride + int(continuous[j] and j not in periodic)
        dofs = dofs * width + (box[:, j, None] * stride + sites[:, j]) % width
        if continuous[j]:
            boundary[:, j, 0] = sites[:, j] == 0
            boundary[:, j, 1] = sites[:, j] == p
    return dofs, boundary


def _tensor_basis(x: Array, order: tuple[int, ...]) -> tuple[Array, Array]:
    values = np.ones((*x.shape[:-1], 1))
    grad = np.empty((*x.shape[:-1], 1, 0))
    for j, p in enumerate(order):
        u = x[..., j]
        phi, db = polynomials(np.stack((1 - u, u), axis=-1), p)
        slope = db[..., 1] - db[..., 0]
        next_values = values[..., None] * phi[..., None, :]
        grad = np.concatenate(
            (
                grad[..., None, :] * phi[..., None, :, None],
                (values[..., None] * slope[..., None, :])[..., None],
            ),
            axis=-1,
        )
        values = next_values.reshape(*x.shape[:-1], -1)
        grad = grad.reshape(*x.shape[:-1], values.shape[-1], j + 1)
    return values, grad


@dataclass(frozen=True, slots=True, init=False, eq=False)
class TensorSpace:
    """Q, discontinuous Q, Nédélec or Raviart–Thomas on Cartesian boxes.

    The supplied structured mesh records the sampling simplices. Assembly
    uses one reference interval, square or cube per Cartesian box, ordered
    with the last coordinate varying fastest. `cell_boxes` maps each input
    simplex to its box. The maximum degree in each coordinate is p.
    """

    mesh: Mesh
    family: str
    degree: int
    components: int
    periodic: tuple[int, ...]
    dofs: Indices
    ndofs: int
    faces: Faces
    lower: Array
    lengths: Array
    cell_boxes: Indices
    _face_dofs: Mask

    def __init__(
        self,
        mesh: Mesh,
        family: str = "H1",
        degree: int = 1,
        *,
        components: int = 1,
        periodic: tuple[int, ...] = (),
    ) -> None:
        if mesh.kind != "structured":
            raise ValueError(
                "Tensor-product elements require a structured Cartesian mesh."
            )
        d = mesh.dimension
        if family not in ("H1", "L2", "ND", "RT"):
            raise ValueError("Choose H1, L2, ND or RT on Cartesian boxes.")
        p = polynomial_degree(degree, 0 if family == "L2" else 1)
        copies = count(components, "components")
        if family in ("ND", "RT"):
            if d == 1 or copies != 1:
                raise ValueError(
                    "Tensor ND and RT use one vector field in two or three dimensions."
                )
            components = d
        periodic = tuple(periodic)
        if len(set(periodic)) != len(periodic) or any(
            type(i) is not int or not 0 <= i < d for i in periodic
        ):
            raise ValueError("Invalid periodic axes.")
        if (p + 1) ** d * components > 100_000:
            raise ValueError("Too many basis functions per tensor element.")
        axes = [np.unique(axis) for axis in mesh.points.T]
        shape = tuple(len(axis) - 1 for axis in axes)
        box = _grid(shape)
        coords = np.column_stack(
            [np.searchsorted(a, x) for a, x in zip(axes, mesh.points.T, strict=True)]
        )
        cells = coords[mesh.cells]
        if np.any(np.ptp(cells, axis=1) != 1):
            raise ValueError("Each simplex must belong to one Cartesian box.")
        cell_boxes = np.ravel_multi_index(cells.min(axis=1).T, shape)
        lower = np.column_stack([a[box[:, j]] for j, a in enumerate(axes)])
        lengths = np.column_stack([np.diff(a)[box[:, j]] for j, a in enumerate(axes)])
        if not np.allclose(
            np.bincount(cell_boxes, weights=mesh.volumes, minlength=len(box)),
            lengths.prod(axis=1),
            rtol=1.0e-11,
            atol=0.0,
        ):
            raise ValueError("The sampling simplices must tile every Cartesian box.")
        blocks = []
        boundaries = []
        n = 0
        for order in _degrees(family, d, p):
            continuous = tuple(k == p and family != "L2" for k in order)
            block, faces = _number(box, shape, order, continuous, periodic)
            blocks.append(block + n)
            boundaries.append(faces)
            n += int(block.max()) + 1
        dofs = np.column_stack(blocks)
        mask = np.concatenate(boundaries)
        if copies > 1:
            dofs = (dofs[..., None] * copies + np.arange(copies)).reshape(len(box), -1)
            mask = np.repeat(mask, copies, axis=0)
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "periodic", periodic)
        object.__setattr__(self, "lower", frozen(lower))
        object.__setattr__(self, "lengths", frozen(lengths))
        object.__setattr__(self, "cell_boxes", frozen(cell_boxes))
        object.__setattr__(self, "_face_dofs", frozen(mask))
        object.__setattr__(self, "faces", _faces(shape, lengths, periodic))
        object.__setattr__(self, "dofs", frozen(dofs))
        object.__setattr__(self, "ndofs", n * copies)

    @property
    def local_size(self) -> int:
        return int(self.dofs.shape[1])

    @property
    def interior(self) -> Indices:
        return np.flatnonzero(~self._face_dofs.any(axis=(1, 2)))

    @property
    def nodes(self) -> Array:
        if self.family in ("ND", "RT"):
            raise ValueError("Project vector data into ND or RT.")
        order = (self.degree + 1,) * self.mesh.dimension
        sites = (
            _grid(order) / self.degree if self.degree else np.full((1, len(order)), 0.5)
        )
        local = self.lower[:, None] + self.lengths[:, None] * sites
        first = np.unique(self.dofs[:, :: self.components], return_index=True)[1]
        return frozen(local.reshape(-1, self.mesh.dimension)[first])

    def boundary_dofs(self, tags: tuple[int, ...] | None = None) -> Indices:
        if self.family == "L2":
            raise ValueError("Use weak boundary data for discontinuous L2 spaces.")
        f = self.faces
        rows = _tags(f, tags)
        values = f.tags[rows]
        mask = self._face_dofs[:, np.abs(values) - 1, (values > 0).astype(int)].T
        return np.unique(self.dofs[f.left[rows]][mask])

    def reference(self, cells: Indices, x: Array) -> Array:
        """Map physical points [box, point, axis] to the unit cube."""
        return np.asarray((x - self.lower[cells, None]) / self.lengths[cells, None])

    def tabulate(
        self,
        points: ArrayLike,
        operator: str = "value",
        *,
        cells: ArrayLike | None = None,
    ) -> Array:
        """Physical shape data at unit-box sites, in test/trial DOF order."""
        ids = (
            np.arange(len(self.dofs))
            if cells is None
            else indices(cells, len(self.dofs), "box")
        )
        x = real(points, "unit-box coordinates")
        d = self.mesh.dimension
        if (
            ids.ndim != 1
            or x.ndim not in (2, 3)
            or x.shape[-1] != d
            or not x.shape[-2]
            or x.ndim == 3
            and len(x) != len(ids)
            or np.any((x < -1e-10) | (x > 1 + 1e-10))
        ):
            raise ValueError("Expected points in the unit reference box.")
        c = self.components
        if self.family in ("ND", "RT"):
            out = np.zeros(
                (
                    len(ids),
                    x.shape[-2],
                    self.local_size,
                    c,
                    1 if operator == "value" else d,
                )
            )
            start = 0
            for j, order in enumerate(_degrees(self.family, d, self.degree)):
                v, g = _tensor_basis(x, order)
                stop = start + v.shape[-1]
                if operator == "value":
                    out[:, :, start:stop, j, 0] = v
                else:
                    out[:, :, start:stop, j, :] = g / self.lengths[ids, None, None, :]
                start = stop
            return out[..., 0] if operator == "value" else _operator(out, operator)
        v, g = _tensor_basis(x, (self.degree,) * d)
        shape = (len(ids), x.shape[-2], self.local_size, c)
        if operator == "value":
            v = np.broadcast_to(v, (*shape[:2], v.shape[-1]))
            return (v[..., None, None] * np.eye(c)).reshape(shape)
        grad = g / self.lengths[ids, None, None, :]
        matrix = grad[..., None, None, :] * np.eye(c)[..., None]
        return _operator(matrix.reshape(*shape, d), operator)


type VolumeSpace = Space | TensorSpace


def physical(space: VolumeSpace, cells: Indices, points: Array) -> Array:
    """Map one or more reference-site tables into physical coordinates."""
    if isinstance(space, TensorSpace):
        return np.asarray(
            space.lower[cells, None] + space.lengths[cells, None] * points
        )
    return np.asarray(points @ space.mesh.points[space.mesh.cells[cells]])


def facet_points(space: VolumeSpace, b: Array, nodes: Indices) -> Array:
    """Embed a facet rule in a simplex or a tensor reference cell."""
    if isinstance(space, Space):
        from .spaces import on_facet

        return on_facet(b, nodes)
    d = space.mesh.dimension
    corners = _grid((2,) * d)
    face = np.array(list(product((0, 1), repeat=d - 1)))
    w = np.prod(np.where(face[None, :, :], b[:, None, :], 1 - b[:, None, :]), axis=-1)
    return np.asarray(w @ corners[nodes])
