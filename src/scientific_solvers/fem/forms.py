"""Composable volume and boundary forms on simplices and Cartesian boxes."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..mesh import Array, Indices, Mesh, frozen, real
from .algebra import ElementMatrix, ElementVector, batches
from .quadrature import quadrature
from .spaces import Space, TraceSpace, _tags, on_facet
from .tensor import TensorSpace, VolumeSpace, facet_points, physical, tensor_quadrature


@dataclass(frozen=True, slots=True, init=False, eq=False)
class CellData:
    """One scalar, vector or matrix per integration cell.

    For Cartesian elements, box order is the default. Set on_simplices to
    integrate data supplied on each individual sampling simplex instead.
    """

    values: Array
    on_simplices: bool

    def __init__(self, values: ArrayLike, *, on_simplices: bool = False) -> None:
        if type(on_simplices) is not bool:
            raise ValueError("on_simplices must be boolean.")
        object.__setattr__(self, "on_simplices", on_simplices)
        v = real(values, "cell data")
        if v.ndim not in (1, 2, 3) or not len(v):
            raise ValueError("Provide scalar, vector or matrix data by cell.")
        object.__setattr__(self, "values", frozen(v))


type Coefficient = ArrayLike | CellData | Callable[[Array], ArrayLike]


def _raw(
    coefficient: Coefficient, x: Array, cells: Indices, size: int
) -> tuple[Array, tuple[int, ...]]:
    if isinstance(coefficient, CellData):
        if len(coefficient.values) != size:
            raise ValueError("Cell coefficient and mesh counts disagree.")
        data = coefficient.values[cells, None]
        return data, data.shape[2:]
    if callable(coefficient):
        data = real(coefficient(x), "coefficient values")
        if data.shape[:2] == x.shape[:2]:
            return data, data.shape[2:]
    else:
        data = real(coefficient, "coefficient")
    return data, data.shape


def evaluate(
    coefficient: Coefficient,
    x: Array,
    cells: Indices,
    size: int,
    shape: tuple[int, ...] = (),
) -> Array:
    """Evaluate scalar, vector or matrix data at physical sites [cell, point, axis]."""
    data, tail = _raw(coefficient, x, cells, size)
    if tail == () and shape == (1,):
        data = data[..., None]
    elif shape != tail:
        raise ValueError(
            f"Expected coefficient shape {shape} at each site, got {tail}."
        )
    return np.broadcast_to(data, (*x.shape[:-1], *shape))


def _material(
    coefficient: Coefficient,
    x: Array,
    cells: Indices,
    size: int,
    components: int,
    width: int,
) -> tuple[Array, bool]:
    """Distinguish a scalar multiple of the identity from a rectangular map."""
    data, tail = _raw(coefficient, x, cells, size)
    if tail == () and width == components:
        return data, True
    if (width == 1 and tail == (components,)) or (components == 1 and tail == (width,)):
        data = data.reshape(*data.shape[:-1], width, components)
    elif tail != (width, components):
        raise ValueError(f"Expected a mapping from {components} to {width} components.")
    return data, False


def _product(
    coefficient: Coefficient,
    x: Array,
    cells: Indices,
    size: int,
    trial: Array,
    width: int,
) -> Array:
    data, scalar = _material(coefficient, x, cells, size, trial.shape[-1], width)
    if scalar:
        return np.asarray(trial * data[..., None, None])
    return np.asarray(trial @ data.swapaxes(-1, -2))


def inner(test: Array, trial: Array, weights: Array) -> Array:
    """Cell integrals of paired test and trial components."""
    if test.shape[-1] != trial.shape[-1]:
        raise ValueError("Mismatched component counts.")
    a = test.swapaxes(1, 2).reshape(len(test), test.shape[2], -1)
    b = (
        (trial * weights[:, :, None, None])
        .swapaxes(1, 2)
        .reshape(len(trial), trial.shape[2], -1)
    )
    return np.asarray(a @ b.swapaxes(-1, -2))


def _volume(
    trial: VolumeSpace,
    test: VolumeSpace,
    data: Coefficient,
    degree: int | None,
    work: int,
) -> Iterator[tuple[Indices, Indices, int, Array, Array, Array]]:
    """Return basis rows and material rows separately on a split Cartesian box."""
    if test.mesh.fingerprint != trial.mesh.fingerprint or type(test) is not type(trial):
        raise ValueError("Test and trial spaces must use the same mesh.")
    d = trial.mesh.dimension
    if (
        isinstance(trial, TensorSpace)
        and isinstance(data, CellData)
        and data.on_simplices
    ):
        # Restriction to a simplex changes coordinate degree p to total
        # degree at most d*p. Resolve both sides of any material diagonal.
        order = d * (trial.degree + test.degree) + 1 if degree is None else degree
        b, w = quadrature(d, order)
        for rows, x, weights in cell_batches(trial.mesh, b, w, work):
            ids = trial.cell_boxes[rows]
            yield ids, rows, len(trial.mesh.cells), trial.reference(ids, x), x, weights
        return
    order = trial.degree + test.degree + 1 if degree is None else degree
    b, w = rule(trial, d, order)
    for ids, x, weights in cell_batches(trial, b, w, work):
        yield ids, ids, len(trial.dofs), b, x, weights


def _accumulate(target: Array, ids: Indices, rows: Indices, blocks: Array) -> None:
    if ids is rows:
        target[ids] = blocks
    else:
        np.add.at(target, ids, blocks)


def cell_batches(
    mesh: Mesh | VolumeSpace, bary: Array, weights: Array, work: int
) -> Iterator[tuple[Indices, Array, Array]]:
    if isinstance(mesh, TensorSpace):
        for ids in batches(len(mesh.dofs), len(bary) * work):
            x = mesh.lower[ids, None] + mesh.lengths[ids, None] * bary
            yield ids, x, mesh.lengths[ids].prod(axis=1, keepdims=True) * weights
        return
    m = mesh.mesh if isinstance(mesh, Space) else mesh
    for ids in batches(len(m.cells), len(bary) * work):
        x = bary @ m.points[m.cells[ids]]
        yield ids, x, m.volumes[ids, None] * weights


def rule(space: VolumeSpace, d: int, degree: int) -> tuple[Array, Array]:
    return (tensor_quadrature if isinstance(space, TensorSpace) else quadrature)(
        d, degree
    )


def bilinear(
    trial: VolumeSpace,
    test: VolumeSpace | None = None,
    *,
    trial_op: str = "value",
    test_op: str = "value",
    coefficient: Coefficient = 1.0,
    degree: int | None = None,
) -> ElementMatrix:
    """Integrate test_op(v) · C trial_op(u). Rows always correspond to tests.

    C can be scalar, a vector for contraction or expansion, or a full
    rectangular matrix. Callable data take coordinates [cell, point, axis].
    """
    v = trial if test is None else test
    mesh = trial.mesh
    work = (
        (trial.local_size + v.local_size)
        * mesh.dimension
        * max(trial.components, v.components)
    )
    result = np.zeros((len(trial.dofs), v.local_size, trial.local_size))
    for ids, rows, size, b, x, weights in _volume(trial, v, coefficient, degree, work):
        u = trial.tabulate(b, trial_op, cells=ids)
        phi = (
            u
            if v is trial and test_op == trial_op
            else v.tabulate(b, test_op, cells=ids)
        )
        blocks = inner(
            phi, _product(coefficient, x, rows, size, u, phi.shape[-1]), weights
        )
        _accumulate(result, ids, rows, blocks)
    return ElementMatrix(result, v.dofs, trial.dofs, (v.ndofs, trial.ndofs))


def load(
    space: VolumeSpace,
    source: Coefficient,
    operator: str = "value",
    *,
    degree: int | None = None,
) -> ElementVector:
    """Volume load against a test value, gradient, divergence or curl."""
    mesh = space.mesh
    result = np.zeros_like(space.dofs, dtype=np.float64)
    work = space.local_size * mesh.dimension * space.components
    for ids, rows, size, b, x, weights in _volume(space, space, source, degree, work):
        v = space.tabulate(b, operator, cells=ids)
        data = evaluate(source, x, rows, size, (v.shape[-1],))
        _accumulate(result, ids, rows, np.einsum("cqis,cqs,cq->ci", v, data, weights))
    return ElementVector(result, space.dofs, space.ndofs)


def mass(
    space: VolumeSpace, coefficient: Coefficient = 1.0, *, degree: int | None = None
) -> ElementMatrix:
    return bilinear(space, coefficient=coefficient, degree=degree)


def diffusion(
    space: VolumeSpace, coefficient: Coefficient = 1.0, *, degree: int | None = None
) -> ElementMatrix:
    """Integrate the gradient form, including scalar anisotropic diffusion."""
    return bilinear(
        space, trial_op="grad", test_op="grad", coefficient=coefficient, degree=degree
    )


def convection(
    space: VolumeSpace, velocity: Coefficient, *, degree: int | None = None
) -> ElementMatrix:
    """Advective form (v, velocity · grad u), component by component."""
    mesh = space.mesh
    d = mesh.dimension
    result = np.zeros((len(space.dofs), space.local_size, space.local_size))
    work = 2 * space.local_size * d * space.components
    for ids, rows, size, b, x, weights in _volume(space, space, velocity, degree, work):
        v = space.tabulate(b, cells=ids)
        grad = space.tabulate(b, "grad", cells=ids).reshape(*v.shape, d)
        field = evaluate(velocity, x, rows, size, (d,))
        _accumulate(
            result,
            ids,
            rows,
            inner(v, np.einsum("cqisd,cqd->cqis", grad, field), weights),
        )
    return ElementMatrix(result, space.dofs, space.dofs, (space.ndofs, space.ndofs))


def curl_curl(
    space: VolumeSpace, coefficient: Coefficient = 1.0, *, degree: int | None = None
) -> ElementMatrix:
    return bilinear(
        space, trial_op="curl", test_op="curl", coefficient=coefficient, degree=degree
    )


def div_div(
    space: VolumeSpace, coefficient: Coefficient = 1.0, *, degree: int | None = None
) -> ElementMatrix:
    return bilinear(
        space, trial_op="div", test_op="div", coefficient=coefficient, degree=degree
    )


def elasticity(
    space: VolumeSpace,
    lam: Coefficient = 1.0,
    mu: Coefficient = 1.0,
    *,
    degree: int | None = None,
) -> ElementMatrix:
    """Isotropic linear elasticity with Lamé parameters λ and μ."""
    a = div_div(space, lam, degree=degree)
    b = bilinear(
        space, trial_op="symgrad", test_op="symgrad", coefficient=mu, degree=degree
    )
    return ElementMatrix(a.values + 2 * b.values, a.rows, a.cols, a.shape)


def trace_values(
    space: VolumeSpace, ids: Indices, bary: Array, normals: Array, trace: str
) -> Array:
    values = space.tabulate(bary, cells=ids)
    if trace == "value":
        return values
    if space.components != space.mesh.dimension:
        raise ValueError("Normal and tangential traces require spatial vectors.")
    n = normals[:, None, None, :]
    flux = (n * values).sum(-1, keepdims=True)
    if trace == "normal":
        return np.asarray(flux)
    if trace == "tangent":
        return np.asarray(values - n * flux)
    if trace == "cross" and space.mesh.dimension == 3:
        return np.asarray(np.cross(n, values))
    if trace == "cross" and space.mesh.dimension == 2:
        return np.asarray(values[..., 1:] * n[..., 0:1] - values[..., 0:1] * n[..., 1:])
    raise ValueError("Expected a value, normal, tangent or cross trace.")


def _boundary(
    space: VolumeSpace, tags: tuple[int, ...] | None, degree: int | None, trace: str
) -> Iterator[tuple[Indices, Indices, Array, Array, Array]]:
    f = space.faces
    mesh = space.mesh
    rows = _tags(f, tags)
    b, w = rule(
        space, mesh.dimension - 1, 2 * space.degree + 1 if degree is None else degree
    )
    for k in batches(
        len(rows), len(b) * space.local_size * mesh.dimension * space.components
    ):
        faces = rows[k]
        ids = f.left[faces]
        points = facet_points(space, b, f.left_nodes[faces])
        x = (
            space.lower[ids, None] + space.lengths[ids, None] * points
            if isinstance(space, TensorSpace)
            else points @ mesh.points[mesh.cells[ids]]
        )
        v = trace_values(space, ids, points, f.normals[faces], trace)
        yield k, ids, x, v, w * f.areas[faces, None]


def boundary_load(
    space: VolumeSpace,
    source: Coefficient,
    *,
    tags: tuple[int, ...] | None = None,
    trace: str = "value",
    degree: int | None = None,
) -> ElementVector:
    """Exterior load on specified signed boundary tags."""
    ids = space.faces.left[_tags(space.faces, tags)]
    result = np.empty((len(ids), space.local_size))
    for k, rows, x, v, w in _boundary(space, tags, degree, trace):
        data = evaluate(source, x, rows, len(space.dofs), (v.shape[-1],))
        result[k] = np.einsum("cqis,cqs,cq->ci", v, data, w)
    return ElementVector(result, space.dofs[ids], space.ndofs)


def boundary_mass(
    space: VolumeSpace,
    coefficient: Coefficient = 1.0,
    *,
    tags: tuple[int, ...] | None = None,
    trace: str = "value",
    degree: int | None = None,
) -> ElementMatrix:
    """Boundary form for Robin terms, impedances and trace projections."""
    return boundary_form(
        space,
        space,
        coefficient=coefficient,
        trial_trace=trace,
        test_trace=trace,
        tags=tags,
        degree=degree,
    )


def boundary_form(
    trial: VolumeSpace,
    test: VolumeSpace,
    *,
    coefficient: Coefficient = 1.0,
    trial_trace: str = "value",
    test_trace: str = "value",
    tags: tuple[int, ...] | None = None,
    degree: int | None = None,
) -> ElementMatrix:
    """Boundary pairing with different trial and test traces.

    The normal trace is n·u, tangent is the vector tangential projection
    and cross is n×u in 3D or its out-of-plane scalar component in 2D.
    """
    if (
        trial.mesh.fingerprint != test.mesh.fingerprint
        or type(trial) is not type(test)
        or trial.periodic != test.periodic
    ):
        raise ValueError("Boundary forms require the same mesh and periodic axes.")
    f = trial.faces
    faces = _tags(f, tags)
    cells = f.left[faces]
    d = trial.mesh.dimension
    b, w = rule(
        trial, d - 1, trial.degree + test.degree + 1 if degree is None else degree
    )
    result = np.empty((len(faces), test.local_size, trial.local_size))
    work = (
        (trial.local_size + test.local_size)
        * max(trial.components, test.components)
        * len(w)
    )
    for k in batches(len(faces), work):
        rows = faces[k]
        ids = cells[k]
        sites = facet_points(trial, b, f.left_nodes[rows])
        x = physical(trial, ids, sites)
        u = trace_values(trial, ids, sites, f.normals[rows], trial_trace)
        v = (
            u
            if test is trial and test_trace == trial_trace
            else trace_values(test, ids, sites, f.normals[rows], test_trace)
        )
        result[k] = inner(
            v,
            _product(coefficient, x, ids, len(trial.dofs), u, v.shape[-1]),
            w * f.areas[rows, None],
        )
    return ElementMatrix(
        result, test.dofs[cells], trial.dofs[cells], (test.ndofs, trial.ndofs)
    )


def _sides(
    t: TraceSpace, degree: int, work: int
) -> Iterator[tuple[Indices, slice, Array, Array, Array, Array, Array]]:
    """One aligned face per element with *outward* normal and unit trace basis."""
    m, f = t.mesh, t.faces
    b, w = quadrature(m.dimension - 1, degree)
    psi = t.tabulate(b)
    for cells in batches(len(m.cells), len(b) * work):
        for j in range(m.dimension + 1):
            ids = t.face_ids[cells, j]
            sign = t.signs[cells, j]
            nodes = np.where(sign[:, None] > 0, f.left_nodes[ids], f.right_nodes[ids])
            normal = sign[:, None] * f.normals[ids]
            block = slice(j * t.face_size, (j + 1) * t.face_size)
            yield (
                cells,
                block,
                on_facet(b, nodes),
                normal,
                np.broadcast_to(psi, (len(cells), *psi.shape)),
                f.areas[ids, None] * w,
                sign,
            )


def trace_jump(
    trace: TraceSpace, test: Space, *, normal: bool = False, degree: int | None = None
) -> ElementMatrix:
    """Pair a scalar trace with the jump of a scalar or a normal component.

    With the stored left-to-right normal n, interior jumps are vL-vR
    or n·(vL-vR). The exterior trace of v is zero on boundary facets.
    The element blocks keep both sides separate for local elimination.
    """
    if (
        not isinstance(test, Space)
        or test.mesh.fingerprint != trace.mesh.fingerprint
        or test.periodic != trace.periodic
    ):
        raise ValueError(
            "Use a simplex test space with the same mesh and periodic axes."
        )
    d = test.mesh.dimension
    if test.components != (d if normal else 1):
        raise ValueError(
            "Choose a spatial vector for normal jumps or a scalar for value jumps."
        )
    order = trace.degree + test.degree + 1 if degree is None else degree
    out = np.empty((len(test.dofs), test.local_size, trace.dofs.shape[1]))
    for ids, j, x, n, psi, w, sign in _sides(
        trace, order, test.local_size * d * test.components
    ):
        v = test.tabulate(x, cells=ids)
        if normal:
            v = np.einsum("cqis,cs->cqi", v, n)[..., None]
        else:
            v = v * sign[:, None, None, None]
        out[ids, :, j] = inner(v, psi[..., None], w)
    return ElementMatrix(out, test.dofs, trace.dofs, (test.ndofs, trace.ndofs))


def cross_matrix(vector: ArrayLike) -> Array:
    """Linear map u ↦ vector × u. A 2D vector produces a one-row map."""
    v = real(vector, "cross product")
    if v.ndim < 1 or v.shape[-1] not in (2, 3):
        raise ValueError("A cross product requires two or three components.")
    if v.shape[-1] == 2:
        return np.stack((-v[..., 1], v[..., 0]), axis=-1)[..., None, :]
    return np.asarray(np.cross(v[..., None, :], np.eye(3)).swapaxes(-1, -2))
