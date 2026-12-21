"""Polynomial exactness, conformity and independent orientation checks."""

from itertools import product
from math import comb, factorial, prod

import numpy as np
import pytest

from scientific_solvers import Mesh, make_mesh
from scientific_solvers.fem.quadrature import quadrature
from scientific_solvers.fem.spaces import Space, TraceSpace, on_facet


@pytest.mark.parametrize("d", range(4))
def test_simplex_moments(d: int) -> None:
    for degree in (0, 1, 4, 7):
        x, w = quadrature(d, degree)
        assert np.all(w > 0) and np.all(x > 0) and not x.flags.writeable
        np.testing.assert_allclose(x.sum(-1), 1)
        for a in product(range(degree + 1), repeat=d + 1):
            if sum(a) == degree:
                exact = (
                    factorial(d) * prod(factorial(i) for i in a) / factorial(d + degree)
                )
                np.testing.assert_allclose(
                    w @ np.prod(x**a, axis=-1), exact, rtol=5e-14
                )


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("p", (1, 2, 3, 4))
def test_polynomial_dimensions_and_nodes(d: int, p: int) -> None:
    mesh = make_mesh([(-0.6, 0.88)] * d, 2, kind="unstructured")
    families = {"H1": comb(d + p, d), "L2": comb(d + p, d)}
    if d > 1:
        families["ND"] = p * comb(d + p, d - 1)
        families["RT"] = (
            comb(d + p, d - 1) * p if d == 2 else p * (p + 1) * (p + 3) // 2
        )
    for family, size in families.items():
        space = Space(mesh, family, p)
        x, w = quadrature(d, 2 * p)
        v = space.tabulate(x, cells=[0])
        g = space.tabulate(x, "grad", cells=[0])
        assert v.shape == (1, len(w), size, space.components)
        assert g.shape == (1, len(w), size, space.components * d)
        assert space.local_size == size
        gram = np.einsum("qij,qkj,q->ik", v[0], v[0], w)
        assert np.linalg.matrix_rank(gram) == size
        if family in ("H1", "L2"):
            np.testing.assert_allclose(v.sum(2), 1, atol=2e-14)
            np.testing.assert_allclose(g.sum(2), 0, atol=5e-13)
            points = space.nodes[space.dofs[0]]
            origin = mesh.points[mesh.cells[0, 0]]
            y = (points - origin) @ mesh.gradients[0].T
            y[:, 0] += 1
            np.testing.assert_allclose(
                space.tabulate(y, cells=[0])[0, ..., 0], np.eye(size), atol=2e-13
            )
        else:
            with pytest.raises(ValueError, match="point"):
                _ = space.nodes


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("p", (1, 2, 3))
def test_trace_continuity_under_permutation(d: int, p: int) -> None:
    base = make_mesh([(-1, 1)] * d, 2, kind="unstructured")
    rng = np.random.default_rng(16)
    mesh = Mesh(base.points, np.stack([rng.permutation(cell) for cell in base.cells]))
    f = mesh.faces
    points, w = quadrature(d - 1, 2 * p)
    on_boundary = f.right < 0
    interior = ~on_boundary
    for family in ("H1", "ND", "RT", "CR"):
        if family == "CR" and p > 1:
            continue
        s = Space(mesh, family, p)
        coefficients = rng.normal(size=s.ndofs)
        # Homogeneous trace for each of the four spaces.
        coefficients[s.boundary_dofs()] = 0
        traces = []
        for ids, nodes in ((f.left, f.left_nodes), (f.right, f.right_nodes)):
            active = np.flatnonzero(ids >= 0)
            rows = ids[active]
            b = on_facet(points, nodes[active])
            v = s.tabulate(b, cells=rows)
            values = np.einsum("cqij,ci->cqj", v, coefficients[s.dofs[rows]])
            n = f.normals[active, None, :]
            flux = (n * values).sum(axis=-1, keepdims=True)
            if family == "ND":
                values = values - flux * n
            if family == "RT":
                values = flux
            if family == "CR":
                values = np.einsum("q,cqj->cj", w, values)
            traces.append(values)
        np.testing.assert_allclose(traces[0][interior], traces[1], atol=1e-11)
        np.testing.assert_allclose(traces[0][on_boundary], 0, atol=1e-11)


@pytest.mark.parametrize("d", (1, 2, 3))
def test_periodic_seams_and_traces(d: int) -> None:
    m = make_mesh([(0, 1)] * d, 2)
    periodic = tuple(range(d))
    for p in (1, 2, 3):
        v = Space(m, "H1", p, periodic=periodic, components=d)
        assert v.ndofs == d * (2 * p) ** d
        assert len(v.nodes) * d == v.ndofs
        assert not len(v.boundary_dofs())
    t = TraceSpace(m, 2, periodic=periodic)
    assert not len(t.boundary_dofs())
    assert len(t.nodes) == t.ndofs
    np.testing.assert_array_equal(np.bincount(t.dofs.ravel()), 2)
    np.testing.assert_array_equal(
        np.bincount(t.face_ids.ravel(), weights=t.signs.ravel()), 0
    )
    np.testing.assert_allclose(t.tabulate(quadrature(d - 1, 4)[0]).sum(-1), 1)
    wall = Space(m, "H1", 2)
    assert len(wall.boundary_dofs((-1,))) == 5 ** (d - 1)
    with pytest.raises(ValueError, match="boundary"):
        wall.boundary_dofs((0,))


def test_space_contracts() -> None:
    m = make_mesh([(0, 1)], 2)
    for fam, degree in (
        ("H1", 0),
        ("foo", 1),
        ("L2", -1),
        ("RT", 1),
        ("ND", 1),
        ("CR", 1),
    ):
        with pytest.raises(ValueError):
            Space(m, fam, degree)
    with pytest.raises(ValueError, match="weak"):
        Space(m, "L2", 0).boundary_dofs()
    with pytest.raises(ValueError, match="barycentric"):
        Space(m).tabulate([[0.2, 0.3]])
    with pytest.raises(ValueError, match="compatible"):
        Space(m).tabulate([[0.3, 0.7]], "curl")
    with pytest.raises(ValueError):
        TraceSpace(m, -1)
    for d, p in ((4, 1), (3, -1), (-1, 0)):
        with pytest.raises(ValueError):
            quadrature(d, p)
