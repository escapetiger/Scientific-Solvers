"""Galerkin assembly, trace operators, projection, element action and lifting."""

import numpy as np
import pytest

from scientific_solvers import fem as fe
from scientific_solvers import make_mesh
from scientific_solvers.mesh import Array


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("p", (1, 2, 3))
def test_de_rham_complex(d: int, p: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    h = fe.Space(m, "H1", p)
    edge = fe.Space(m, "ND", p)
    face = fe.Space(m, "RT", p)
    cell = fe.Space(m, "L2", p - 1)
    g = fe.discrete_operator(h, edge, "grad")
    c = fe.discrete_operator(edge, face if d == 3 else cell, "curl")
    div = fe.discrete_operator(face, cell, "div")
    assert np.abs(c @ g).max() < 2e-10
    if d == 3:
        assert np.abs(div @ c).max() < 2e-10
    u = fe.interpolate(h, lambda x: x.sum(-1))
    v = fe.Field(edge, g @ u.coefficients)
    assert v.l2_error(np.ones(d)) < 1e-12
    rt = fe.project(face, lambda x: x)
    assert rt.l2_error(lambda x: x) < 1.0e-12
    assert rt.l2_error(d, "div") < 1.0e-11
    np.testing.assert_allclose(div @ rt.coefficients, d, atol=2e-11)
    assert fe.transfer(rt, cell, "div").l2_error(d) < 1.0e-11
    with pytest.raises(ValueError, match="nested"):
        fe.discrete_operator(cell, face, "grad")


@pytest.mark.parametrize("d", (1, 2, 3))
def test_cell_and_boundary_integrals(d: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    v = fe.Space(m, "H1", 2)
    a = fe.diffusion(v, np.diag(np.arange(1, d + 1)))
    u = fe.interpolate(v, lambda x: x.sum(-1))
    x = u.coefficients
    np.testing.assert_allclose(x @ a.apply(x), d * (d + 1) / 2)
    np.testing.assert_allclose(u.integral(), [d / 2])
    np.testing.assert_allclose(u.at([0.3] * d), [0.3 * d])
    np.testing.assert_allclose(fe.load(v, 1.0).assemble() @ x, d / 2)
    np.testing.assert_allclose(fe.load(v, np.ones(d), "grad").assemble() @ x, d)
    adv = fe.convection(v, np.ones(d)).assemble()
    direct = fe.bilinear(v, trial_op="grad", coefficient=np.ones(d)).assemble()
    np.testing.assert_allclose((adv - direct).toarray(), 0, atol=1.0e-13)
    np.testing.assert_allclose((adv @ x).sum(), d)
    np.testing.assert_allclose(fe.boundary_load(v, 1.0).assemble().sum(), 2 * d)
    np.testing.assert_allclose(
        fe.boundary_load(v, 1.0, tags=(1,)).assemble() @ x, (d + 1) / 2
    )
    np.testing.assert_allclose(fe.boundary_mass(v, tags=(-1,)).assemble().sum(), 1.0)
    np.testing.assert_allclose(
        fe.mass(v).lump().assemble().diagonal(),
        fe.load(v, 1.0).assemble(),
        atol=2.0e-15,
    )
    cell = fe.CellData(np.arange(len(m.cells)))
    np.testing.assert_allclose(
        fe.mass(v, cell).assemble().sum(), m.volumes @ cell.values
    )
    points = np.linspace(0, 1, 7)
    out = u.on_grid([points] * d)
    np.testing.assert_allclose(
        out[..., 0],
        np.sum(np.meshgrid(*([points] * d), indexing="ij"), axis=0),
        atol=5.0e-13,
    )
    assert not x.flags.writeable
    grid = fe.Space(m, "L2", 3)
    lifted = fe.discrete_operator(v, grid, "value") @ x
    assert fe.Field(grid, lifted).l2_error(lambda x: x.sum(-1)) < 2.0e-12


def test_replicated_vector_and_traces() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 3, kind="unstructured")
    v = fe.Space(m, "H1", 2, components=2)
    rigid = fe.interpolate(v, lambda x: np.stack((-x[..., 1], x[..., 0]), axis=-1))
    np.testing.assert_allclose(
        fe.elasticity(v).apply(rigid.coefficients), 0, atol=3e-14
    )
    jacobian = fe.interpolate(v, lambda x: x)
    np.testing.assert_allclose(
        fe.elasticity(v).apply(jacobian.coefficients) @ jacobian.coefficients, 8.0
    )
    assert rigid.l2_error(2.0, "curl") < 2.0e-14
    nd = fe.Space(m, "ND", 2)
    fixed, data = fe.essential(nd, lambda x: x)
    np.testing.assert_allclose(
        fe.project(nd, lambda x: x).coefficients[fixed], data, atol=2.0e-14
    )
    rt = fe.Space(m, "RT", 2)
    fixed, data = fe.essential(rt, 1.0, tags=(1, 2))
    np.testing.assert_allclose(
        fe.project(rt, lambda x: x).coefficients[fixed], data, atol=2.0e-14
    )
    t = fe.TraceSpace(m, 2)
    trace = fe.TraceField(t, np.ones(t.ndofs))
    np.testing.assert_allclose(trace.evaluate(fe.quadrature(1, 5)[0]), 1.0)
    fixed, data = fe.essential(t, lambda x: x[..., 0], tags=(1,))
    np.testing.assert_allclose(data, 1.0)


def test_discontinuous_grid_values_and_inverse() -> None:
    m = make_mesh([(0.0, 1.0)], 2)
    v = fe.Space(m, "L2", 1)
    u = fe.Field(v, [0, 1, 2, 4])
    with pytest.raises(ValueError, match="trace"):
        u.at([0.5])
    np.testing.assert_allclose(u.at([0.5], cell=0), [1])
    np.testing.assert_allclose(u.at([0.5], cell=1), [2])
    np.testing.assert_allclose(u.on_grid([[0, 0.5, 1]])[:, 0], [0, 1.5, 4])
    a = fe.mass(v)
    np.testing.assert_allclose(
        a.inverse().apply(a.apply(u.coefficients)), u.coefficients, atol=1e-15
    )
    load = fe.load(v, fe.CellData([2, 4]))
    np.testing.assert_allclose(load.assemble(), [0.5, 0.5, 1.0, 1.0])


@pytest.mark.parametrize("solver", ("direct", "cg", "gmres", "minres", "bicgstab"))
def test_lifted_linear_solve_and_reconstruction(solver: str) -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 4, kind="unstructured")
    v = fe.Space(m, "H1", 3)

    def exact(x: Array) -> Array:
        return np.asarray(1.0 + x[..., 0] + x[..., 0] ** 2 - x[..., 1] ** 2 + x[..., 1])

    a = fe.diffusion(v) + fe.mass(v)
    b = fe.load(v, exact)
    fixed = fe.essential(v, exact)
    np.testing.assert_allclose(a.T.assemble().toarray(), a.assemble().T.toarray())
    x = np.arange(v.ndofs, dtype=np.float64)
    np.testing.assert_allclose(a.apply(x), a.assemble() @ x, atol=2.0e-12)
    full = fe.solve_linear(
        a.assemble() if solver == "direct" else a.as_operator(),
        b.assemble(),
        essential=fixed,
        solver=solver,
        rtol=1e-12,
    )
    reduced = fe.static_condensation(
        a, b, v.interior, essential=fixed, solver=solver, rtol=1e-12
    )
    assert reduced.system_size == full.system_size - len(m.cells)
    assert fe.Field(v, full.x).l2_error(exact) < 1.0e-9
    np.testing.assert_allclose(reduced.x, full.x, atol=1e-9)
    with pytest.raises(ValueError, match="private"):
        fe.static_condensation(a, b, [0], essential=fixed)
    with pytest.raises(ValueError, match="interior"):
        fe.static_condensation(a, b, np.array([], dtype=int), essential=fixed)


def test_invalid_forms_and_data() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 3)
    v = fe.Space(m)
    with pytest.raises(ValueError, match="same mesh"):
        fe.bilinear(v, fe.Space(make_mesh([(0, 2)] * 2, 3)))
    with pytest.raises(ValueError, match="component"):
        fe.bilinear(v, trial_op="grad")
    with pytest.raises(ValueError, match="mapping"):
        fe.diffusion(v, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="coefficient"):
        fe.load(v, [1.0, 2.0])
    with pytest.raises(ValueError, match="counts"):
        fe.load(v, fe.CellData([1.0, 2.0]))
    with pytest.raises(ValueError, match="coefficients"):
        fe.Field(v, np.ones(v.ndofs + 1))
    with pytest.raises(ValueError, match="finite"):
        fe.mass(v, np.inf)
    with pytest.raises(ValueError, match="essential"):
        fe.solve_linear(np.eye(2), [1, 2], essential=([0, 0], [1, 2]))
    with pytest.raises(ValueError, match="Krylov"):
        fe.solve_linear(fe.mass(v).as_operator(), np.zeros(v.ndofs))
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        fe.solve_linear(np.zeros((2, 2)), [1.0, 2.0])
    with pytest.raises(np.linalg.LinAlgError, match="converge"):
        fe.solve_linear(np.diag(np.arange(1, 21)), np.ones(20), solver="cg", maxiter=1)


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("tensor", (True, False))
def test_green_and_stokes_identities(d: int, tensor: bool) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="structured" if tensor else "unstructured")
    basis = fe.TensorSpace if tensor else fe.Space
    scalar = basis(m, "H1", 2)
    rt = basis(m, "RT", 2)
    nd = basis(m, "ND", 2)
    # (grad u,v)+(u,div v) = <u,n·v>
    a = fe.bilinear(scalar, rt, trial_op="grad") + fe.bilinear(
        scalar, rt, test_op="div"
    )
    b = fe.boundary_form(scalar, rt, test_trace="normal")
    assert np.abs((a.assemble() - b.assemble())).max() < 2e-13
    # (curl u,v) - (u,curl v) = <n×u,v>
    if d == 3:
        c = fe.bilinear(nd, trial_op="curl")
        boundary = fe.boundary_form(nd, nd, trial_trace="cross")
        assert np.abs((c - c.T).assemble() - boundary.assemble()).max() < 1e-13
    else:
        z = np.array([[0.0, -1.0], [1.0, 0.0]])
        c = fe.bilinear(nd, scalar, trial_op="curl") + fe.bilinear(
            nd, scalar, test_op="grad", coefficient=z.T
        )
        boundary = fe.boundary_form(nd, scalar, trial_trace="cross")
        assert np.abs(c.assemble() - boundary.assemble()).max() < 1e-13
    assert np.abs((2 * fe.mass(scalar) - fe.mass(scalar) * 2).values).max() < 1e-14


@pytest.mark.parametrize("d", (2, 3))
def test_skeleton_cancellation(d: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    t = fe.TraceSpace(m, 2)
    for family, normal in (("H1", False), ("RT", True)):
        v = fe.Space(m, family, 2)
        a = fe.trace_jump(t, v, normal=normal)
        b = fe.boundary_load(v, 1.0, trace="normal" if normal else "value")
        interior = np.setdiff1d(np.arange(t.ndofs), t.boundary_dofs())
        assert np.abs(a.assemble()[:, interior]).max() < 1e-13
        np.testing.assert_allclose(a.apply(np.ones(t.ndofs)), b.assemble(), atol=1e-13)
        with pytest.raises(ValueError, match="jump"):
            fe.trace_jump(t, v, normal=not normal)


def test_mixed_cross_coefficient() -> None:
    m = make_mesh([(0.0, 1.0)] * 3, 2)
    v = fe.Space(m, "ND", 2)
    u = fe.project(v, np.array([1.0, -2.0, 3.0]))
    w = fe.Space(m, "RT", 2)
    a = fe.bilinear(v, w, coefficient=fe.cross_matrix)
    source = fe.load(w, lambda x: np.cross(x, np.array([1.0, -2.0, 3.0])))
    np.testing.assert_allclose(a.apply(u.coefficients), source.assemble(), atol=1e-14)
    np.testing.assert_allclose(fe.cross_matrix([2.0, 3.0]) @ [4.0, 7.0], [2.0])
    with pytest.raises(ValueError, match="cross"):
        fe.cross_matrix([0.0])


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("p", (1, 2, 3, 4))
def test_continuous_trace(d: int, p: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    h = fe.Space(m, "H1", p)
    t = fe.TraceSpace(m, p, continuous=True)
    interior = h.dofs[:, h.interior].ravel()
    skeleton = np.setdiff1d(np.arange(h.ndofs), interior)
    np.testing.assert_allclose(t.nodes, h.nodes[skeleton], atol=2.0e-15)
    assert t.ndofs == h.ndofs - len(interior)
    assert t.ndofs <= fe.TraceSpace(m, p).ndofs

    def u(x: Array) -> Array:
        return np.sum(x**p, axis=-1)

    field = fe.TraceField(t, u(t.nodes))
    x, _ = fe.quadrature(d - 1, 4)
    f = m.faces
    points = x @ m.points[m.cells[f.left[:, None], f.left_nodes]]
    np.testing.assert_allclose(field.evaluate(x), u(points), atol=1.0e-13)
    for tags in (None, (-1,)):
        ids, values = fe.trace_projection(t, u, tags=tags)
        np.testing.assert_allclose(values, field.coefficients[ids], atol=1.0e-13)
        np.testing.assert_array_equal(skeleton[ids], h.boundary_dofs(tags))
    jump = fe.trace_jump(t, h)
    ones = jump.apply(np.ones(t.ndofs))
    np.testing.assert_allclose(ones, fe.boundary_load(h, 1.0).assemble(), atol=1.0e-13)


def test_periodic_skeleton_and_validation() -> None:
    mesh = make_mesh([(0.0, 1.0), (0.0, 1.0)], 3)
    v = fe.Space(mesh, "H1", 2, periodic=(0,))
    trace = fe.TraceSpace(mesh, 2, periodic=(0,), continuous=True)
    assert trace.ndofs == v.ndofs
    np.testing.assert_array_equal(trace.boundary_dofs(), v.boundary_dofs())
    with pytest.raises(ValueError):
        fe.TraceSpace(mesh, 0, continuous=True)
    with pytest.raises(ValueError):
        fe.TraceSpace(mesh, 1, continuous=1)  # type: ignore[arg-type]
