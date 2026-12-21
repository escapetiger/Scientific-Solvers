"""Finite element functions, transfer maps and quadrature observations."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse

from ..mesh import Array, Indices, frozen, indices, real
from ..sampling import _check_grid, _stencils, locate
from .algebra import ElementMatrix, batches, solve_linear
from .forms import (
    CellData,
    Coefficient,
    bilinear,
    boundary_load,
    boundary_mass,
    cell_batches,
    evaluate,
    load,
    mass,
    rule,
)
from .quadrature import quadrature
from .spaces import Space, TraceSpace, _barycentric, _cells, _tags
from .tensor import TensorSpace, VolumeSpace


def _coefficients(space: VolumeSpace | TraceSpace, values: ArrayLike) -> Array:
    data = real(values, "field coefficients")
    if data.shape != (space.ndofs,):
        raise ValueError(f"Provide exactly {space.ndofs} field coefficients.")
    return frozen(data)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Field:
    """A detached binary64 field with its native polynomial representation."""

    space: VolumeSpace
    coefficients: Array

    def __init__(self, space: VolumeSpace, coefficients: ArrayLike) -> None:
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "coefficients", _coefficients(space, coefficients))

    @property
    def local(self) -> Array:
        return self.coefficients[self.space.dofs]

    def evaluate(
        self,
        points: ArrayLike,
        operator: str = "value",
        *,
        cells: ArrayLike | None = None,
    ) -> Array:
        """Evaluate at barycentric or unit-box sites. Result shape is [cell, point, output]."""
        s = self.space
        mesh = s.mesh
        if isinstance(s, TensorSpace):
            ids = (
                np.arange(len(s.dofs))
                if cells is None
                else indices(cells, len(s.dofs), "box")
            )
            b = real(points, "unit-box points")
            if (
                ids.ndim != 1
                or b.ndim not in (2, 3)
                or b.ndim == 3
                and len(b) != len(ids)
            ):
                raise ValueError("Provide reference points and a vector of boxes.")
        else:
            ids = _cells(mesh, cells)
            b = _barycentric(points, mesh.dimension + 1, len(ids))
        work = b.shape[-2] * s.local_size * mesh.dimension * s.components
        if not len(ids):
            raise ValueError("Select at least one cell.")
        if b.ndim == 2 and operator == "value" and s.family in ("H1", "L2", "CR"):
            # Repeated reference sites share one scalar tabulation. Apply
            # it to all copies directly, without forming a block identity
            # or replicating a basis table on every physical cell.
            c = s.components
            phi = s.tabulate(b, cells=ids[:1])[0, :, ::c, 0]
            result = np.empty((len(ids), len(b), c))
            for batch in batches(len(ids), s.local_size + len(b) * c):
                local = self.coefficients[s.dofs[ids[batch]]].reshape(len(batch), -1, c)
                result[batch] = phi @ local
            return result
        for batch in batches(len(ids), work):
            rows = ids[batch]
            v = s.tabulate(b if b.ndim == 2 else b[batch], operator, cells=rows)
            if batch[0] == 0:
                result = np.empty((len(ids), v.shape[1], v.shape[-1]))
            result[batch] = np.einsum(
                "cqij,ci->cqj", v, self.coefficients[s.dofs[rows]]
            )
        return result

    def at(
        self, point: ArrayLike, *, cell: int | None = None, operator: str = "value"
    ) -> Array:
        """Value at a physical coordinate, selecting a side for distinct traces."""
        broken = self.space.family != "H1" or operator != "value"
        if isinstance(self.space, TensorSpace):
            s = self.space
            x = real(point, "point")
            if x.shape != (s.mesh.dimension,) or (
                cell is not None
                and (type(cell) is not int or not 0 <= cell < len(s.dofs))
            ):
                raise ValueError("Invalid point or box index.")
            ids = np.arange(len(s.dofs)) if cell is None else np.array([cell])
            ref = (x - s.lower[ids]) / s.lengths[ids]
            hits = np.flatnonzero(
                np.all((ref >= -1.0e-11) & (ref <= 1 + 1.0e-11), axis=1)
            )
            if not len(hits):
                raise ValueError("Point outside the requested box or mesh.")
            if len(hits) > 1 and broken:
                raise ValueError("Specify a cell to choose a discontinuous trace.")
            return np.asarray(
                self.evaluate(ref[hits[:1]], operator, cells=ids[hits[:1]])[0, 0]
            )
        i, b = locate(self.space.mesh, point, cell=cell, broken=broken)
        return np.asarray(self.evaluate(b[None], operator, cells=[i])[0, 0])

    def on_grid(self, axes: Sequence[ArrayLike]) -> Array:
        """Evaluate on a tensor grid. Average incident traces at shared points."""
        mesh = self.space.mesh
        grid = _check_grid(mesh, axes)
        shape = tuple(len(axis) for axis in grid)
        hits = np.zeros(int(np.prod(shape)), dtype=np.int64)
        values = np.zeros((len(hits), self.space.components))
        if isinstance(self.space, TensorSpace):
            for i, (lo, h) in enumerate(
                zip(self.space.lower, self.space.lengths, strict=True)
            ):
                choices = [
                    np.flatnonzero(
                        (x >= a - 1e-12 * length) & (x <= a + (1 + 1e-12) * length)
                    )
                    for x, a, length in zip(grid, lo, h, strict=True)
                ]
                if any(not len(axis) for axis in choices):
                    continue
                coordinates = tuple(np.meshgrid(*choices, indexing="ij"))
                flat_ids = np.ravel_multi_index(coordinates, shape).ravel()
                positions = np.column_stack(
                    [x[j.ravel()] for x, j in zip(grid, coordinates, strict=True)]
                )
                values[flat_ids] += self.evaluate((positions - lo) / h, cells=[i])[0]
                hits[flat_ids] += 1
        else:
            for flat, ids, b in _stencils(mesh, grid):
                np.add.at(values, flat, self.evaluate(b[:, None], cells=ids)[:, 0])
                np.add.at(hits, flat, 1)
        if np.any(hits == 0):
            raise ValueError("A grid point could not be located inside a simplex.")
        return (values / hits[:, None]).reshape(*shape, self.space.components)

    def integral(self, operator: str = "value", *, degree: int | None = None) -> Array:
        """Integrate each output component over the entire mesh."""
        s = self.space
        b, w = rule(s, s.mesh.dimension, s.degree if degree is None else degree)
        values = self.evaluate(b, operator)
        measure = (
            s.lengths.prod(axis=1) if isinstance(s, TensorSpace) else s.mesh.volumes
        )
        return np.asarray(np.einsum("c,q,cqs->s", measure, w, values))

    def l2_error(
        self,
        exact: Coefficient | None = None,
        operator: str = "value",
        *,
        degree: int | None = None,
    ) -> float:
        """L² error in a field or broken derivative. Omit exact for its norm."""
        s = self.space
        b, w = rule(s, s.mesh.dimension, 2 * s.degree + 4 if degree is None else degree)
        squared = 0.0
        for ids, x, weights in cell_batches(
            s, b, w, s.local_size * s.mesh.dimension * s.components
        ):
            residual = self.evaluate(b, operator, cells=ids)
            if exact is not None:
                residual -= evaluate(exact, x, ids, len(s.dofs), (residual.shape[-1],))
            squared += float(np.einsum("cq,cqs,cqs", weights, residual, residual))
        return float(np.sqrt(squared))


@dataclass(frozen=True, slots=True, init=False, eq=False)
class TraceField:
    """A single-valued scalar field on the mesh skeleton."""

    space: TraceSpace
    coefficients: Array

    def __init__(self, space: TraceSpace, coefficients: ArrayLike) -> None:
        object.__setattr__(self, "space", space)
        object.__setattr__(self, "coefficients", _coefficients(space, coefficients))

    def evaluate(self, points: ArrayLike) -> Array:
        """Evaluate at face barycentric coordinates, returning [face, point]."""
        dofs = self.coefficients[self.space.face_dofs]
        return np.asarray(
            np.einsum("...qi,...i->...q", self.space.tabulate(points), dofs)
        )


def _nodal(space: VolumeSpace | TraceSpace, source: Coefficient) -> Array:
    if isinstance(source, CellData):
        raise ValueError("Use projection for cell data.")
    nodes = space.nodes
    width = space.components if isinstance(space, (Space, TensorSpace)) else 1
    return evaluate(source, nodes[None], np.array([0]), 1, (width,)).ravel()


def interpolate(space: VolumeSpace, source: Coefficient) -> Field:
    """Sample nodal fields, using facet midpoints for linear CR."""
    return Field(space, _nodal(space, source))


def project(
    space: VolumeSpace, source: Coefficient, *, degree: int | None = None
) -> Field:
    """Global L² projection, including the conforming vector families."""
    rhs = load(space, source, degree=degree).assemble()
    x = solve_linear(mass(space).assemble(), rhs).x
    return Field(space, x)


def trace_projection(
    space: TraceSpace,
    data: Coefficient,
    *,
    tags: tuple[int, ...] | None = None,
    degree: int | None = None,
) -> tuple[Indices, Array]:
    """L² projection onto boundary facets only, in boundary DOF order."""
    fixed = space.boundary_dofs(tags)
    if not len(fixed) or isinstance(data, (int, float)) and data == 0:
        return fixed, np.zeros(len(fixed))
    m, f = space.mesh, space.faces
    faces = _tags(f, tags)
    b, w = quadrature(
        m.dimension - 1, 2 * space.degree + 4 if degree is None else degree
    )
    basis = space.tabulate(b)
    # The surface measure cancels only for independent face projections.
    gram = basis.T @ (w[:, None] * basis)
    values = np.empty((len(faces), space.face_size))
    for ids in batches(len(faces), len(w) * space.face_size):
        rows = faces[ids]
        cells = f.left[rows]
        vertices = m.cells[cells[:, None], f.left_nodes[rows]]
        points = b @ m.points[vertices]
        source = evaluate(data, points, cells, len(m.cells))
        rhs = (source * w) @ basis
        values[ids] = rhs if space.continuous else np.linalg.solve(gram, rhs.T).T
    if space.continuous:
        rows = np.searchsorted(fixed, space.face_dofs[faces])
        size = len(fixed)
        matrix = ElementMatrix(
            f.areas[faces, None, None] * gram, rows, rows, (size, size)
        ).assemble()
        load_vector = np.bincount(
            rows.ravel(),
            weights=(f.areas[faces, None] * values).ravel(),
            minlength=size,
        )
        return fixed, solve_linear(matrix, load_vector).x
    return fixed, values.ravel()


def essential(
    space: VolumeSpace | TraceSpace,
    data: Coefficient = 0.0,
    *,
    tags: tuple[int, ...] | None = None,
) -> tuple[Indices, Array]:
    """Essential data on selected faces, projected for ND and RT traces.

    Supply a physical vector for ND and the scalar outward flux for RT.
    """
    fixed = space.boundary_dofs(tags)
    if not len(fixed):
        return fixed, np.empty(0)
    if isinstance(space, (Space, TensorSpace)) and space.family in ("ND", "RT"):
        trace = "normal" if space.family == "RT" else "tangent"
        if isinstance(data, (int, float)) and data == 0:
            return fixed, np.zeros(len(fixed))
        a = boundary_mass(space, tags=tags, trace=trace).assemble()
        f = boundary_load(space, data, tags=tags, trace=trace).assemble()
        return fixed, solve_linear(a[fixed][:, fixed], f[fixed]).x
    if isinstance(data, (int, float)) and data == 0:
        return fixed, np.zeros(len(fixed))
    if isinstance(data, CellData):
        raise ValueError(
            "Provide nodal boundary values or use trace_projection for facet data."
        )
    width = 1 if isinstance(space, TraceSpace) else space.components
    rows, index = np.unique(fixed // width, return_inverse=True)
    nodes = space.nodes[rows]
    values = evaluate(data, nodes[None], np.array([0]), 1, (width,))
    return fixed, values[0, index, fixed % width]


def transfer(source: Field, target: VolumeSpace, operator: str = "value") -> Field:
    """L²-project a field, gradient, divergence or curl on the same mesh."""
    a = bilinear(source.space, target, trial_op=operator)
    rhs = a.apply(source.coefficients)
    return Field(target, solve_linear(mass(target).assemble(), rhs).x)


def discrete_operator(
    source: VolumeSpace, target: VolumeSpace, operator: str
) -> sparse.csr_matrix:
    """Sparse exact-sequence derivative or embedding between nested spaces.

    Local polynomial reproduction followed by multiplicity averaging
    avoids inversion of an assembled mass matrix. Reject non-nested pairs.
    """
    d = source.mesh.dimension
    p = source.degree
    a, b = source.family, target.family
    same = source.components == target.components
    valid = False
    if operator == "value":
        valid = (a == b and same and target.degree >= p) or (
            b == "L2" and same and target.degree >= p
        )
    elif operator == "grad":
        valid = (
            a == "H1"
            and source.components == 1
            and (
                (b == "ND" and target.degree >= p)
                or (b == "L2" and target.components == d and target.degree >= p - 1)
            )
        )
    elif operator == "curl":
        valid = a == "ND" and (
            (d == 3 and b == "RT" and target.degree >= p)
            or (
                b == "L2"
                and target.components == (1 if d == 2 else 3)
                and target.degree >= p - 1
            )
        )
    elif operator == "div":
        valid = (
            a == "RT"
            and b == "L2"
            and target.components == 1
            and target.degree >= p - 1
        )
    if (
        isinstance(source, TensorSpace)
        and b == "L2"
        and (operator == "grad" or (operator == "curl" and d == 3))
    ):
        valid = valid and target.degree >= p
    if not valid or source.periodic != target.periodic:
        raise ValueError(
            "These spaces do not define a nested discrete operator. Use transfer for projection."
        )
    mixed = bilinear(source, target, trial_op=operator)
    local = np.linalg.solve(mass(target).values, mixed.values)
    mapping = ElementMatrix(local, mixed.rows, mixed.cols, mixed.shape).assemble()
    counts = np.bincount(target.dofs.ravel(), minlength=target.ndofs)
    return (sparse.diags(1 / counts) @ mapping).tocsr()
