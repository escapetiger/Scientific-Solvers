"""Interior penalty diffusion and conservative transport on broken spaces."""

from collections.abc import Iterator

import numpy as np
from scipy import sparse

from .._checks import positive
from ..mesh import Array, Indices
from .algebra import ElementMatrix, ElementVector, batches
from .forms import (
    CellData,
    Coefficient,
    convection,
    diffusion,
    elasticity,
    evaluate,
    inner,
    rule,
)
from .spaces import _tags
from .tensor import TensorSpace, VolumeSpace, facet_points, physical


def _interfaces(
    space: VolumeSpace, b: Array, rows: Indices, exterior: bool
) -> Iterator[tuple[Indices, Indices, Array, Array, Array]]:
    f = space.faces
    mesh = space.mesh
    work = max(
        (2 * space.local_size) ** 2,
        4 * len(b) * space.local_size * mesh.dimension * space.components,
    )
    for part in batches(len(rows), work):
        ids = rows[part]
        cells = f.left[ids]
        left = facet_points(space, b, f.left_nodes[ids])
        right = facet_points(space, b, f.right_nodes[ids])
        x = physical(space, cells, left)
        dofs = space.dofs[cells]
        if not exterior:
            dofs = np.column_stack((dofs, space.dofs[f.right[ids]]))
        yield ids, dofs, left, right, x


def _jump(
    space: VolumeSpace, ids: Indices, left: Array, right: Array, exterior: bool
) -> Array:
    f = space.faces
    v = space.tabulate(left, cells=f.left[ids])
    if exterior:
        return v
    u = space.tabulate(right, cells=f.right[ids])
    return np.concatenate((v, -u), axis=2)


def _material(
    space: VolumeSpace, cells: Indices, points: Array, law: Coefficient
) -> Array:
    """Select the incident triangle on each Cartesian edge for split data."""
    if (
        isinstance(space, TensorSpace)
        and isinstance(law, CellData)
        and law.on_simplices
    ):
        m = space.mesh
        if m.dimension != 2:
            raise ValueError(
                "Split material traces require a two-dimensional Cartesian grid."
            )
        triangles = np.argsort(space.cell_boxes, kind="stable").reshape(-1, 2)[cells]
        first = triangles[:, 0]
        dx = points.mean(axis=1) - m.points[m.cells[first, 0]]
        bary = np.einsum("ci,cji->cj", dx, m.gradients[first])
        bary[:, 0] += 1.0
        sub = np.where(bary.min(axis=1) >= -1e-10, first, triangles[:, 1])
        return evaluate(law, points, sub, len(m.cells))
    return evaluate(law, points, cells, len(space.dofs))


def _flux(
    space: VolumeSpace,
    ids: Indices,
    cells: Indices,
    points: Array,
    coefficient: Coefficient,
    lam: Coefficient | None,
) -> tuple[Array, Array]:
    """Return normal stiffness per unit height and the physical traction."""
    f = space.faces
    m = space.mesh
    x = physical(space, cells, points)
    k = _material(space, cells, x, coefficient)
    if np.any(k <= 0):
        raise ValueError("Positive scalar conductivity or shear modulus is required.")
    inv_h = f.areas[ids] / (
        space.lengths[cells].prod(axis=1)
        if isinstance(space, TensorSpace)
        else m.dimension * m.volumes[cells]
    )
    d = m.dimension
    if lam is None:
        grad = space.tabulate(points, "grad", cells=cells)
        flux = np.einsum("cqij,cj->cqi", grad, f.normals[ids])
        return k * inv_h[:, None], np.asarray((k[:, :, None] * flux)[..., None])
    first = _material(space, cells, x, lam)
    if np.any(2 * k + d * first <= 0):
        raise ValueError("The bulk modulus must be positive.")
    sym = space.tabulate(points, "symgrad", cells=cells).reshape(
        len(ids), points.shape[1], space.local_size, d, d
    )
    div = np.trace(sym, axis1=-2, axis2=-1)
    sigma = 2 * k[..., None, None, None] * sym + (first[..., None] * div)[
        ..., None, None
    ] * np.eye(d)
    traction = np.einsum("cqijk,ck->cqij", sigma, f.normals[ids])
    return (first + 2 * k) * inv_h[:, None], np.asarray(traction)


def dg_diffusion(
    space: VolumeSpace,
    coefficient: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    *,
    scheme: str = "sipg",
    penalty: float = 4.0,
    tags: tuple[int, ...] | None = None,
    degree: int | None = None,
) -> tuple[sparse.csr_matrix, Array]:
    """Interior penalty matrix and the weak Dirichlet part of the load.

    Use the symmetric, incomplete or nonsymmetric variant. The average
    diffusive flux uses opposite-side weights in k/h. Exterior faces
    outside tags have natural boundary conditions. Periodic pairs act as
    interior faces. Supply volume and Neumann loads separately.
    """
    if space.family != "L2" or space.components != 1 or space.degree == 0:
        raise ValueError("DG diffusion requires scalar L2 degree at least one.")
    return _penalty(space, coefficient, None, dirichlet, scheme, penalty, tags, degree)


def dg_elasticity(
    space: VolumeSpace,
    lam: Coefficient = 1.0,
    mu: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    *,
    scheme: str = "sipg",
    penalty: float = 4.0,
    tags: tuple[int, ...] | None = None,
    degree: int | None = None,
) -> tuple[sparse.csr_matrix, Array]:
    """Interior penalty elasticity with traction σ(u)n and displacement jumps.

    The interface weights use (λ+2μ)/h. Unselected exterior faces have
    natural traction. Add the volume and prescribed traction loads separately.
    """
    if (
        space.family != "L2"
        or space.degree == 0
        or space.components != space.mesh.dimension
    ):
        raise ValueError("DG elasticity requires vector L2 degree at least one.")
    if isinstance(dirichlet, (int, float)) and dirichlet == 0:
        dirichlet = np.zeros(space.components)
    return _penalty(space, mu, lam, dirichlet, scheme, penalty, tags, degree)


def _penalty(
    space: VolumeSpace,
    coefficient: Coefficient,
    lam: Coefficient | None,
    dirichlet: Coefficient,
    scheme: str,
    penalty: float,
    tags: tuple[int, ...] | None,
    degree: int | None,
) -> tuple[sparse.csr_matrix, Array]:
    if scheme not in ("sipg", "iipg", "nipg"):
        raise ValueError("Choose sipg, iipg or nipg.")
    theta = {"sipg": 1.0, "iipg": 0.0, "nipg": -1.0}[scheme]
    p, d = space.degree, space.mesh.dimension
    stability = positive(penalty, "penalty") * (p + 1) * (p + d) / d
    f = space.faces
    b, w = rule(space, d - 1, 2 * p + 1 if degree is None else degree)
    volume = (
        diffusion(space, coefficient, degree=degree)
        if lam is None
        else elasticity(space, lam, coefficient, degree=degree)
    )
    a = volume.assemble()
    g = np.zeros(space.ndofs)
    for exterior in (False, True):
        rows = _tags(f, tags) if exterior else np.flatnonzero(f.right >= 0)
        for ids, dofs, left, right, x in _interfaces(space, b, rows, exterior):
            jump = _jump(space, ids, left, right, exterior)
            dl, flux = _flux(space, ids, f.left[ids], left, coefficient, lam)
            weights = f.areas[ids, None] * w
            if exterior:
                tau = stability * dl
                data = evaluate(
                    dirichlet, x, f.left[ids], len(space.dofs), (space.components,)
                )
                test = tau[..., None, None] * jump - theta * flux
                load = np.einsum("cqis,cqs,cq->ci", test, data, weights)
                g += ElementVector(load, dofs, space.ndofs).assemble()
            else:
                dr, other = _flux(space, ids, f.right[ids], right, coefficient, lam)
                wl = dr / (dl + dr)
                wr = dl / (dl + dr)
                flux = np.concatenate(
                    (wl[..., None, None] * flux, wr[..., None, None] * other), axis=2
                )
                tau = 2 * stability * dl * wl
            consistency = inner(jump, flux, weights)
            block = (
                inner(jump, jump, weights * tau)
                - consistency
                - theta * consistency.swapaxes(-1, -2)
            )
            a += ElementMatrix(block, dofs, dofs, a.shape).assemble()
    return a.tocsr(), g


def dg_advection(
    space: VolumeSpace,
    velocity: Coefficient,
    inflow: Coefficient = 0.0,
    *,
    flux: str = "upwind",
    degree: int | None = None,
) -> tuple[sparse.csr_matrix, Array]:
    """Conservative div(velocity u) with upwind or central interior flux.

    Returns the stiffness and inflow source in M u' + A u = g. At a
    discontinuous velocity interface use the mean normal speed.
    """
    if space.family != "L2" or space.components != 1:
        raise ValueError("DG advection requires a scalar L2 space.")
    if flux not in ("upwind", "central"):
        raise ValueError("Choose upwind or central flux.")
    p, d = space.degree, space.mesh.dimension
    f = space.faces
    b, w = rule(space, d - 1, 2 * p + 1 if degree is None else degree)
    a = -convection(space, velocity, degree=degree).assemble().T.tocsr()
    g = np.zeros(space.ndofs)
    for exterior in (False, True):
        rows = np.flatnonzero((f.right < 0) == exterior)
        for ids, dofs, left, right, x in _interfaces(space, b, rows, exterior):
            jump = _jump(space, ids, left, right, exterior)
            weights = f.areas[ids, None] * w
            v = evaluate(velocity, x, f.left[ids], len(space.dofs), (d,))
            if not exterior:
                y = physical(space, f.right[ids], right)
                v = (
                    v + evaluate(velocity, y, f.right[ids], len(space.dofs), (d,))
                ) * 0.5
            speed = np.einsum("cqs,cs->cq", v, f.normals[ids])
            if exterior:
                data = evaluate(inflow, x, f.left[ids], len(space.dofs))
                load = -np.einsum(
                    "cqi,cq,cq->ci", jump[..., 0], data, weights * np.minimum(speed, 0)
                )
                g += ElementVector(load, dofs, space.ndofs).assemble()
                numerical = jump * np.maximum(speed, 0)[..., None, None]
            else:
                dissipation = (
                    np.abs(speed) if flux == "upwind" else np.zeros_like(speed)
                )
                n = space.local_size
                numerical = (
                    np.concatenate(
                        (
                            jump[:, :, :n] * (speed + dissipation)[..., None, None],
                            -jump[:, :, n:] * (speed - dissipation)[..., None, None],
                        ),
                        axis=2,
                    )
                    * 0.5
                )
            block = inner(jump, numerical, weights)
            a += ElementMatrix(block, dofs, dofs, a.shape).assemble()
    return a.tocsr(), g
