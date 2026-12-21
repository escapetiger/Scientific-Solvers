"""Conforming simplex refinement and transfer for adaptive computations."""

from collections.abc import Iterator
from dataclasses import replace
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike

from .._checks import count, positive
from ..mesh import Array, Indices, Mesh, frozen, indices, real
from .algebra import batches
from .elliptic import Result, poisson
from .fields import Field
from .forms import CellData, Coefficient, evaluate, inner
from .quadrature import lattice, polynomials, quadrature
from .spaces import Space, on_facet


def mark(indicators: ArrayLike, fraction: float = 0.5) -> Indices:
    """Smallest set carrying a given fraction of the squared indicator sum."""
    eta = real(indicators, "indicators")
    theta = positive(fraction, "marking fraction")
    if theta > 1 or eta.ndim != 1 or not len(eta) or np.any(eta < 0):
        raise ValueError("Use nonnegative indicators and a fraction in (0, 1].")
    ids = np.argsort(-eta, kind="stable")
    if eta[ids[0]] == 0:
        return frozen(ids[:0])
    if theta == 1.0:
        return frozen(ids[eta[ids] > 0])
    sums = np.cumsum((eta[ids] / eta[ids[0]]) ** 2)
    return frozen(ids[: np.searchsorted(sums, theta * sums[-1]) + 1])


def refine(mesh: Mesh, marked: ArrayLike | None = None) -> tuple[Mesh, Indices]:
    """Bisect all edges of marked simplices and all their incident cells.

    All neighbors process the same edge sequence (longest first, then
    lexicographic vertex numbers). This gives matching subfaces without
    hanging nodes. The second return value maps each child to its parent.
    Omit marked for uniform refinement. Use with nonperiodic domains.
    """
    cells = mesh.cells
    parents = np.arange(len(cells))
    chosen = parents if marked is None else indices(marked, len(cells), "marked cell")
    if chosen.ndim != 1 or len(chosen) != len(np.unique(chosen)):
        raise ValueError("Mark cells with a vector of distinct indices.")
    if not len(chosen):
        return mesh, frozen(parents)
    pairs = np.array(list(combinations(range(mesh.dimension + 1), 2)))
    local = np.sort(cells[:, pairs], axis=-1)
    edges, inv = np.unique(local.reshape(-1, 2), axis=0, return_inverse=True)
    loc = inv.reshape(local.shape[:2])
    selected = np.unique(loc[chosen])
    start = mesh.points[edges[selected, 0]]
    delta = mesh.points[edges[selected, 1]] - start
    order = np.argsort(-np.linalg.norm(delta, axis=1), kind="stable")
    active = edges[selected[order]]
    points = np.vstack((mesh.points, (start + 0.5 * delta)[order]))
    priority = np.full(len(edges), len(active))
    priority[selected[order]] = np.arange(len(active))
    steps = np.sort(priority[loc], axis=1)
    for row in steps.T:
        slots = row[parents]
        possible = np.flatnonzero(slots < len(active))
        if not len(possible):
            break
        a, b = active[slots[possible]].T
        left = cells[possible] == a[:, None]
        right = cells[possible] == b[:, None]
        both = left.any(1) & right.any(1)
        ix = possible[both]
        mid = (len(mesh.points) + slots[ix])[:, None]
        other = np.where(left[both], mid, cells[ix])
        cells = np.vstack((cells, other))
        cells[ix] = np.where(right[both], mid, cells[ix])
        parents = np.concatenate((parents, parents[ix]))
    return Mesh(points, cells, kind="unstructured"), frozen(parents)


def prolong(field: Field, target: Mesh, parents: ArrayLike) -> Field:
    """Restrict each parent polynomial exactly to its refined simplex children.

    H¹, discontinuous L², ND and RT use a local polynomial projection.
    CR means are not nested. Periodic refinement needs paired markings.
    """
    v = field.space
    if not isinstance(v, Space) or v.family == "CR" or v.periodic:
        raise ValueError("Use nested nonperiodic simplex spaces for prolongation.")
    mesh = v.mesh
    ids = indices(parents, len(mesh.cells), "parent")
    if (
        target.bounds != mesh.bounds
        or ids.shape != (len(target.cells),)
        or not np.allclose(
            np.bincount(ids, weights=target.volumes, minlength=len(mesh.cells)),
            mesh.volumes,
            rtol=1e-10,
            atol=0.0,
        )
    ):
        raise ValueError("Parent volumes do not match the refinement.")
    w = Space(
        target,
        v.family,
        v.degree,
        components=v.components if v.family in ("H1", "L2") else 1,
        lobatto=v.lobatto,
    )
    b, weights = quadrature(mesh.dimension, 2 * v.degree)
    local = np.empty(w.dofs.shape)
    for chunk in batches(len(target.cells), len(b) * w.local_size * w.components):
        sub = ids[chunk]
        x = target.points[target.cells[chunk]]
        dx = x - mesh.points[mesh.cells[sub, 0]][:, None]
        corners = dx @ mesh.gradients[sub].swapaxes(-1, -2)
        corners[..., 0] += 1.0
        if np.any(corners < -1e-10):
            raise ValueError("Each child must lie in its recorded parent.")
        values = field.evaluate(b @ corners, cells=sub)
        basis = w.tabulate(b, cells=chunk)
        gram = inner(basis, basis, np.broadcast_to(weights, basis.shape[:2]))
        rhs = np.einsum("cqis,cqs,q->ci", basis, values, weights)
        local[chunk] = np.linalg.solve(gram, rhs[..., None])[..., 0]
    dofs = w.dofs.ravel()
    result = np.bincount(dofs, weights=local.ravel()) / np.bincount(dofs)
    if not np.allclose(result[w.dofs], local, rtol=1e-8, atol=1e-10):
        raise np.linalg.LinAlgError(
            "Inconsistent shared degrees of freedom after refinement."
        )
    return Field(w, result)


def residual_indicators(
    field: Field,
    source: Coefficient,
    *,
    conductivity: Coefficient = 1.0,
    degree: int | None = None,
) -> Array:
    """Cell residual and interior flux jumps for a Dirichlet Poisson solve.

    Use a positive scalar conductivity, constant or piecewise constant
    on the supplied mesh. Each interior face contributes half to each
    neighbor. For a varying analytic conductivity use the DPG estimator.
    """
    v = field.space
    if not isinstance(v, Space) or v.family != "H1" or v.components != 1 or v.periodic:
        raise ValueError("Estimate a nonperiodic scalar H1 simplex solution.")
    if callable(conductivity):
        raise ValueError(
            "Use constant or cellwise constant conductivity for residual estimation."
        )
    m = v.mesh
    n, d = len(m.cells), m.dimension
    k = evaluate(conductivity, m.centers[:, None], np.arange(n), n)[:, 0]
    if np.any(k <= 0):
        raise ValueError("Conductivity must be positive.")
    p = v.degree
    order = 2 * p + 4 if degree is None else degree
    b, w = quadrature(d, order)
    edge = np.array(list(combinations(range(d + 1), 2)))
    delta = m.points[m.cells[:, edge[:, 0]]] - m.points[m.cells[:, edge[:, 1]]]
    diameter = np.linalg.norm(delta, axis=-1).max(axis=1)
    squared = np.zeros(n)
    if p > 1:
        sites = lattice(d + 1, p - 1) / (p - 1)
        _, db = polynomials(b, p - 1)
    for ids in batches(n, len(b) * v.local_size * d):
        values = evaluate(source, b @ m.points[m.cells[ids]], ids, n)
        if p > 1:
            # Interpolate each degree p-1 gradient component exactly,
            # then take the divergence of that vector polynomial.
            gradients = field.evaluate(sites, "grad", cells=ids)
            shape_gradients = db @ m.gradients[ids, None]
            laplacian = np.einsum("cid,cqid->cq", gradients, shape_gradients)
            values = values + k[ids, None] * laplacian
        squared[ids] = (diameter[ids] ** 2 * m.volumes[ids]) * ((values**2) @ w)
    faces = m.faces
    interior = np.flatnonzero(faces.right >= 0)
    b, w = quadrature(d - 1, order)
    for batch in batches(len(interior), len(b) * v.local_size * d):
        rows = interior[batch]
        left, right = faces.left[rows], faces.right[rows]
        grad_left = field.evaluate(
            on_facet(b, faces.left_nodes[rows]), "grad", cells=left
        )
        grad_right = field.evaluate(
            on_facet(b, faces.right_nodes[rows]), "grad", cells=right
        )
        jump = k[left, None, None] * grad_left - k[right, None, None] * grad_right
        flux = np.einsum("cqd,cd->cq", jump, faces.normals[rows])
        length = np.minimum(diameter[left], diameter[right])
        value = 0.5 * length * faces.areas[rows] * ((flux**2) @ w)
        np.add.at(squared, left, value)
        np.add.at(squared, right, value)
    return frozen(real(np.sqrt(squared), "Poisson residual indicators"))


def _restrict(data: Coefficient, parents: Indices) -> Coefficient:
    return CellData(data.values[parents]) if isinstance(data, CellData) else data


def adaptive_poisson(
    mesh: Mesh,
    source: Coefficient = 1.0,
    *,
    conductivity: Coefficient = 1.0,
    dirichlet: Coefficient = 0.0,
    degree: int = 1,
    method: str = "cg",
    cycles: int = 3,
    fraction: float = 0.5,
    tolerance: float | None = None,
    max_cells: int = 50000,
    solver: str | None = None,
    assembly: str = "full",
) -> Iterator[Result]:
    """Solve, estimate, mark and refine. Yield each field with its indicators.

    Use CG with the residual estimator or primal DPG with the broken
    test-space residual. cycles counts solves, including the first one.
    Stop when the global indicator is zero or meets the chosen tolerance.
    """
    if method not in ("cg", "dpg"):
        raise ValueError("Choose cg or dpg for adaptive Poisson.")
    count(cycles, "adaptive cycles")
    count(max_cells, "cell limit")
    if positive(fraction, "marking fraction") > 1:
        raise ValueError("Marking fraction must be in (0, 1].")
    target = 0.0 if tolerance is None else positive(tolerance, "indicator tolerance")
    for step in range(cycles):
        if len(mesh.cells) > max_cells:
            raise ValueError("Adaptive mesh exceeds the cell limit.")
        result = poisson(
            mesh,
            source,
            conductivity=conductivity,
            dirichlet=dirichlet,
            degree=degree,
            method=method,
            solver=solver,
            assembly=assembly,
        )
        eta = result.indicators
        if eta is None:
            eta = residual_indicators(result.field, source, conductivity=conductivity)
            result = replace(result, indicators=eta)
        yield result
        if step + 1 == cycles or np.linalg.norm(eta) <= target:
            break
        mesh, parents = refine(mesh, mark(eta, fraction))
        source = _restrict(source, parents)
        conductivity = _restrict(conductivity, parents)
