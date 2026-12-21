"""Polynomial spaces on affine simplices, with canonical entity orientations."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike

from .._checks import count, polynomial_degree
from ..mesh import Array, Faces, Indices, Mask, Mesh, frozen, indices, real
from .quadrature import (
    basis_values,
    lattice,
    line_polynomials,
    line_values,
    polynomials,
)
from .quadrature import (
    lobatto as line_rule,
)


def _barycentric(points: ArrayLike, n: int, cells: int) -> Array:
    x = real(points, "barycentric coordinates")
    if (
        x.ndim not in (2, 3)
        or x.shape[-1] != n
        or x.shape[-2] == 0
        or (x.ndim == 3 and len(x) != cells)
        or np.any(x < -1e-10)
        or np.any(np.abs(x.sum(-1) - 1) > 1e-10)
    ):
        raise ValueError(
            f"Expected barycentric points with {n} entries summing to one."
        )
    return x


def _cells(mesh: Mesh, cells: ArrayLike | None) -> Indices:
    if cells is None:
        return np.arange(len(mesh.cells), dtype=np.int64)
    ids = indices(cells, len(mesh.cells), "element")
    if ids.ndim != 1:
        raise ValueError("Provide a vector of element indices.")
    return ids


def _tags(faces: Faces, tags: tuple[int, ...] | None) -> Indices:
    boundary = faces.right < 0
    if tags is not None:
        if any(type(t) is not int or t == 0 or t not in faces.tags for t in tags):
            raise ValueError("Use signed, one-based exterior boundary tags.")
        boundary &= np.isin(faces.tags, tags)
    return np.flatnonzero(boundary)


def _identify(keys: Indices) -> Indices:
    return np.unique(keys.reshape(-1, keys.shape[-1]), axis=0, return_inverse=True)[
        1
    ].reshape(keys.shape[:-1])


def _nodal_dofs(
    mesh: Mesh,
    alpha: Indices,
    periodic: tuple[int, ...],
    entities: Indices | None = None,
) -> Indices:
    if (
        len(alpha) == alpha.shape[1]
        and np.array_equal(alpha, np.eye(len(alpha)))
        and not periodic
    ):
        return mesh.cells if entities is None else entities
    # Each nonzero exponent contributes its vertex to this multiset.
    # A periodic identification applies only on the seam itself. Merging
    # every occurrence of an endpoint could also merge distinct edges.
    vertex = np.array([np.repeat(np.arange(len(a)), a) for a in alpha])
    keys = (mesh.cells if entities is None else entities)[:, vertex]
    for axis in periodic:
        lo, hi = mesh.bounds[axis]
        coords = mesh.points
        upper = np.all(coords[keys, axis] == hi, axis=-1)
        lookup = {tuple(p): i for i, p in enumerate(coords) if p[axis] == lo}
        shifted = coords[keys[upper]].copy()
        shifted[..., axis] = lo
        keys[upper] = np.array(
            [lookup[tuple(p)] for p in shifted.reshape(-1, mesh.dimension)],
            dtype=np.int64,
        ).reshape(keys[upper].shape)
    return _identify(np.sort(keys, axis=-1))


@lru_cache(maxsize=32)
def _whitney(n: int, size: int, degree: int) -> tuple[Indices, Indices, Indices, Mask]:
    """Trimmed polynomial forms B_α w_σ with min σ <= min supp α."""
    powers = lattice(n, degree - 1)
    pairs = []
    for entity in combinations(range(n), size):
        for m, a in enumerate(powers):
            if not np.any(a[: entity[0]]):
                pairs.append((entity, m))
    sigma = np.array([s for s, _ in pairs], dtype=np.int64)
    ids = np.array([m for _, m in pairs], dtype=np.int64)
    vertices = np.array([np.repeat(np.arange(n), a) for a in powers[ids]])
    keys = np.column_stack((sigma, vertices))
    support = powers[ids] > 0
    support[np.arange(len(ids))[:, None], sigma] = True
    return frozen(sigma), frozen(ids), frozen(keys), frozen(support)


def _vector_basis(space: "Space", ids: Indices, bary: Array, derivative: bool) -> Array:
    """Physical Whitney edge or face proxies times Bernstein polynomials."""
    mesh = space.mesh
    d = mesh.dimension
    sigma, powers, _, _ = _whitney(
        d + 1, 2 if space.family == "ND" else d, space.degree
    )
    order = np.argsort(mesh.cells[ids], axis=1)
    g = mesh.gradients[ids[:, None], order]
    x = np.take_along_axis(
        np.broadcast_to(bary, (len(ids), *bary.shape[-2:])), order[:, None, :], axis=2
    )
    b, db = polynomials(x, space.degree - 1, bernstein=True)
    b = b[..., powers]
    # w = sum_j λ_j v_j. Derivatives use the same constant vectors v_j.
    if sigma.shape[1] == 2:
        i, j = sigma.T
        v = np.stack((g[:, j], -g[:, i]), axis=2)
        if space.family == "RT":
            v = np.stack((v[..., 1], -v[..., 0]), axis=-1)
    else:
        i, j, k = sigma.T
        v = 2 * np.stack(
            (
                np.cross(g[:, j], g[:, k]),
                np.cross(g[:, k], g[:, i]),
                np.cross(g[:, i], g[:, j]),
            ),
            axis=2,
        )
    w = np.einsum("cqis,cisj->cqij", x[..., sigma], v)
    if not derivative:
        return np.asarray(b[..., None] * w)
    grad_b = np.einsum("cqis,csj->cqij", db, g)[:, :, powers]
    grad_w = np.einsum("cisj,cisk->cijk", v, g[:, sigma])
    return np.asarray(
        w[..., None] * grad_b[..., None, :] + b[..., None, None] * grad_w[:, None]
    )


def _operator(grad: Array, operator: str) -> Array:
    width, d = grad.shape[-2:]
    if operator == "grad":
        return grad.reshape(*grad.shape[:-2], width * d)
    if width != d:
        raise ValueError(f"{operator} requires vectors of dimension {d}.")
    if operator == "div":
        return np.asarray(np.trace(grad, axis1=-2, axis2=-1)[..., None])
    if operator == "symgrad":
        return ((grad + grad.swapaxes(-1, -2)) * 0.5).reshape(*grad.shape[:-2], d * d)
    if operator == "curl" and d == 2:
        return (grad[..., 1, 0] - grad[..., 0, 1])[..., None]
    if operator == "curl" and d == 3:
        return np.asarray(
            grad[..., [2, 0, 1], [1, 2, 0]] - grad[..., [1, 2, 0], [2, 0, 1]]
        )
    raise ValueError(
        "Expected value, grad, div, curl or symgrad with compatible dimension."
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Space:
    """A finite element space with global and cell-local numbering.

    H1 and L2 use Lagrange polynomials of total degree p. Interpolation
    is equispaced except on lines of degree seven and above, where the
    default is Legendre–Gauss–Lobatto. Set lobatto explicitly to override.
    ND and RT use the first Nédélec and Raviart–Thomas families, indexed
    by the highest polynomial degree (p=1 gives lowest order in both).
    CR denotes the scalar or replicated linear Crouzeix–Raviart space.
    Components of replicated scalar elements are interleaved by node.
    """

    mesh: Mesh
    family: str
    degree: int
    components: int
    periodic: tuple[int, ...]
    dofs: Indices
    ndofs: int
    _support: Mask
    faces: Faces
    lobatto: bool

    def __init__(
        self,
        mesh: Mesh,
        family: str = "H1",
        degree: int = 1,
        *,
        components: int = 1,
        periodic: tuple[int, ...] = (),
        lobatto: bool | None = None,
    ) -> None:
        d = mesh.dimension
        n = d + 1
        line = d == 1 and family in ("H1", "L2")
        minimum = 0 if family == "L2" else 1
        degree = count(degree, "polynomial degree", minimum)
        if lobatto is None:
            lobatto = line and degree >= 7
        if not isinstance(lobatto, bool) or (lobatto and (not line or not degree)):
            raise ValueError(
                "Lobatto nodes require a positive-degree H1 or L2 line space."
            )
        degree = polynomial_degree(degree, minimum, lobatto=lobatto)
        copies = count(components, "components")
        periodic = tuple(periodic)
        faces = mesh.facets(periodic)
        if family in ("H1", "L2"):
            alpha = lattice(n, degree)
            support = alpha > 0
            if family == "H1" and lobatto:
                # Interior line nodes are private. Numbering them directly
                # avoids building O(cells * p^2) vertex multisets.
                vertices = mesh.identify(periodic)
                count_inside = len(mesh.cells) * (degree - 1)
                dofs = np.empty((len(mesh.cells), degree + 1), dtype=np.int64)
                dofs[:, [0, -1]] = vertices[mesh.cells]
                dofs[:, 1:-1] = (
                    int(vertices.max())
                    + 1
                    + np.arange(count_inside).reshape(len(mesh.cells), degree - 1)
                )
            elif family == "H1":
                dofs = _nodal_dofs(mesh, alpha, periodic)
            else:
                dofs = np.arange(len(mesh.cells) * len(alpha)).reshape(
                    len(mesh.cells), -1
                )
                # All L2 coefficients are private, including facet values.
                support = np.ones_like(support)
        elif family == "CR":
            if degree != 1 or d < 2:
                raise ValueError("CR uses degree one in two or three dimensions.")
            dofs, _ = _face_map(mesh, faces)
            support = ~np.eye(n, dtype=bool)
        elif family in ("ND", "RT"):
            if d == 1 or copies != 1 or periodic:
                raise ValueError(
                    "ND and RT use one vector field on nonperiodic triangles or tetrahedra."
                )
            components = d
            _, _, keys, support = _whitney(n, 2 if family == "ND" else d, degree)
            dofs = _identify(np.sort(mesh.cells, axis=1)[:, keys])
        else:
            raise ValueError("Choose H1, L2, ND, RT or CR.")
        if copies * dofs.shape[1] > 100_000:
            raise ValueError("Too many basis functions per simplex.")
        if copies > 1:
            dofs = (dofs[..., None] * copies + np.arange(copies)).reshape(
                len(mesh.cells), -1
            )
            support = np.repeat(support, copies, axis=0)
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "periodic", periodic)
        object.__setattr__(self, "lobatto", lobatto)
        object.__setattr__(self, "dofs", frozen(dofs))
        object.__setattr__(self, "ndofs", int(dofs.max()) + 1)
        object.__setattr__(self, "_support", frozen(support))
        object.__setattr__(self, "faces", faces)

    @property
    def local_size(self) -> int:
        return int(self.dofs.shape[1])

    @property
    def interior(self) -> Indices:
        """Local indices supported strictly on a single element."""
        return np.flatnonzero(np.all(self._support, axis=1))

    def boundary_dofs(self, tags: tuple[int, ...] | None = None) -> Indices:
        """Essential trace indices on all or selected exterior facets."""
        if self.family == "L2":
            raise ValueError("Use weak boundary data for discontinuous L2 spaces.")
        f = self.faces
        rows = _tags(f, tags)
        ids = f.left[rows]
        j = opposite(f.left_nodes[rows])
        if self.family in ("ND", "RT"):
            j = np.argsort(np.argsort(self.mesh.cells[ids], axis=1), axis=1)[
                np.arange(len(ids)), j
            ]
        return np.unique(self.dofs[ids][~self._support.T[j]])

    @property
    def nodes(self) -> Array:
        """One representative location per scalar node before replication."""
        d = self.mesh.dimension
        if self.family in ("ND", "RT"):
            raise ValueError(
                "ND and RT coefficients are not point values. Use projection."
            )
        if self.family == "CR":
            bary = (1 - np.eye(d + 1)) / d
        elif self.lobatto:
            t = line_rule(self.degree)[0]
            bary = np.column_stack((1 - t, t))
        elif self.degree == 0:
            bary = np.full((1, d + 1), 1 / (d + 1))
        else:
            bary = lattice(d + 1, self.degree) / self.degree
        local = bary @ self.mesh.points[self.mesh.cells]
        dofs = self.dofs[:, :: self.components]
        first = np.unique(dofs, return_index=True)[1]
        return frozen(local.reshape(-1, d)[first])

    def tabulate(
        self,
        points: ArrayLike,
        operator: str = "value",
        *,
        cells: ArrayLike | None = None,
    ) -> Array:
        """Physical basis data [cell, point, local dof, output].

        Supply barycentric coordinates [point, vertex] or one set per cell
        in the *original* mesh order. The gradient flattens (component, axis).
        """
        ids = _cells(self.mesh, cells)
        d = self.mesh.dimension
        x = _barycentric(points, d + 1, len(ids))
        if self.family in ("ND", "RT"):
            result = _vector_basis(self, ids, x, operator != "value")
            return result if operator == "value" else _operator(result, operator)
        c = self.components
        if operator == "value":
            if self.family == "CR":
                val = 1 - d * x
            elif self.lobatto:
                val = line_values(x, self.degree)
            else:
                val = basis_values(x, self.degree)
            val = np.broadcast_to(val, (len(ids), x.shape[-2], val.shape[-1]))
            if c == 1:
                return val[..., None]
            return (val[..., None, None] * np.eye(c)).reshape(
                *val.shape[:-1], self.local_size, c
            )
        g = self.mesh.gradients[ids]
        if self.family == "CR":
            grad = np.broadcast_to(-d * g[:, None], (len(ids), x.shape[-2], d + 1, d))
        else:
            _, db = (line_polynomials if self.lobatto else polynomials)(x, self.degree)
            grad = np.asarray(db @ g[:, None])
        if c == 1:
            return _operator(grad[..., None, :], operator)
        matrix = grad[..., None, None, :] * np.eye(c)[..., None]
        return _operator(
            matrix.reshape(*grad.shape[:-2], self.local_size, c, d), operator
        )


def opposite(nodes: Indices) -> Indices:
    """Local vertex opposite each facet listed by its vertex numbers."""
    d = nodes.shape[1]
    result: Indices = d * (d + 1) // 2 - nodes.sum(axis=1)
    return result


def _face_map(mesh: Mesh, f: Faces) -> tuple[Indices, Array]:
    ids = np.empty_like(mesh.cells)
    signs = np.ones(mesh.cells.shape)
    ids[f.left, opposite(f.left_nodes)] = np.arange(len(f.left))
    other = np.flatnonzero(f.right >= 0)
    j = opposite(f.right_nodes[other])
    ids[f.right[other], j] = other
    signs[f.right[other], j] = -1
    return ids, signs


@dataclass(frozen=True, slots=True, init=False, eq=False)
class TraceSpace:
    """Scalar traces on aligned facets of adjacent affine simplices.

    The default gives one independent polynomial per facet. Oriented
    normal traces use these H^(-1/2) DOFs together with signs. With
    continuous=True, identify shared nodes for H^(1/2) traces of H¹.
    Facets are in local opposite-vertex order. Face nodes follow the mesh
    left-to-right alignment. Use signs for oriented normal traces.
    """

    mesh: Mesh
    degree: int
    faces: Faces
    periodic: tuple[int, ...]
    face_ids: Indices
    face_dofs: Indices
    continuous: bool
    signs: Array
    dofs: Indices
    ndofs: int
    face_size: int

    def __init__(
        self,
        mesh: Mesh,
        degree: int = 0,
        *,
        periodic: tuple[int, ...] = (),
        continuous: bool = False,
    ) -> None:
        if type(continuous) is not bool:
            raise ValueError("continuous must be boolean.")
        polynomial_degree(degree, int(continuous))
        periodic = tuple(periodic)
        f = mesh.facets(periodic)
        ids, signs = _face_map(mesh, f)
        alpha = lattice(mesh.dimension, degree)
        width = len(alpha)
        if continuous:
            vertices = mesh.cells[f.left[:, None], f.left_nodes]
            faces = _nodal_dofs(mesh, alpha, periodic, vertices)
        else:
            faces = np.arange(len(f.left) * width).reshape(len(f.left), width)
        dofs = faces[ids].reshape(len(ids), -1)
        object.__setattr__(self, "continuous", continuous)
        object.__setattr__(self, "face_dofs", frozen(faces))
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "faces", f)
        object.__setattr__(self, "periodic", tuple(periodic))
        object.__setattr__(self, "face_ids", frozen(ids))
        object.__setattr__(self, "signs", frozen(signs))
        object.__setattr__(self, "dofs", frozen(dofs))
        object.__setattr__(self, "ndofs", int(faces.max()) + 1)
        object.__setattr__(self, "face_size", width)

    @property
    def nodes(self) -> Array:
        d = self.mesh.dimension
        if not self.degree:
            bary = np.full((1, d), 1 / d)
        else:
            bary = lattice(d, self.degree) / self.degree
        f = self.faces
        vertices = self.mesh.cells[f.left[:, None], f.left_nodes]
        points = (bary @ self.mesh.points[vertices]).reshape(-1, d)
        if self.continuous:
            points = points[np.unique(self.face_dofs, return_index=True)[1]]
        return frozen(points)

    def tabulate(self, points: ArrayLike) -> Array:
        x = _barycentric(points, self.mesh.dimension, len(self.faces.left))
        return polynomials(x, self.degree)[0]

    def boundary_dofs(self, tags: tuple[int, ...] | None = None) -> Indices:
        rows = _tags(self.faces, tags)
        return np.unique(self.face_dofs[rows])


def on_facet(points: Array, nodes: Indices) -> Array:
    """Embed face barycentric points in one aligned set per cell side."""
    bary = np.zeros((len(nodes), len(points), nodes.shape[1] + 1))
    bary[np.arange(len(nodes))[:, None], :, nodes] = points.T
    return bary
