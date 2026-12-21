"""Cartesian elements use boxes for assembly and independent sampling simplices."""

from itertools import product
from math import prod

import numpy as np
import pytest

from scientific_solvers import Mesh, make_mesh
from scientific_solvers import fem as fe
from scientific_solvers.mesh import Array


def graded(d: int) -> Mesh:
    m = make_mesh([(0.0, 1.0)] * d, (3, 2, 2)[:d])
    points = m.points**1.4
    return Mesh(points, m.cells, kind="structured")


def exact(x: Array) -> Array:
    return np.asarray(np.sum(x * x, axis=-1))


def linear(x: Array) -> Array:
    return x


@pytest.mark.parametrize("d", (1, 2, 3))
def test_cartesian_quadrature_dofs_and_boundary_integrals(d: int) -> None:
    x, w = fe.tensor_quadrature(d, 5)
    for powers in product(range(6), repeat=d):
        expected = prod(1 / (i + 1) for i in powers)
        assert abs(w @ np.prod(x**powers, axis=1) - expected) < 1e-14
    m = graded(d)
    s = fe.TensorSpace(m, degree=2)
    assert s.ndofs == 7 * 5 ** (d - 1)
    assert len(s.interior) == 1
    assert np.allclose(
        s.lengths.prod(axis=1), np.bincount(s.cell_boxes, weights=m.volumes)
    )
    u = fe.interpolate(s, exact)
    assert u.l2_error(exact) < 1e-14
    assert u.l2_error(lambda x: 2 * x, "grad") < 5e-14
    np.testing.assert_allclose(u.integral(), d / 3, atol=3e-15)
    for i in range(d):
        for sign in (-1, 1):
            tags = (sign * (i + 1),)
            active = s.boundary_dofs(tags)
            fixed, values = fe.essential(s, linear if d == 1 else exact, tags=tags)
            np.testing.assert_array_equal(fixed, active)
            np.testing.assert_allclose(s.nodes[fixed, i], int(sign > 0))
            np.testing.assert_allclose(values, exact(s.nodes[fixed]))
            assert len(active) == s.ndofs // (7 if i == 0 else 5)
            b = fe.boundary_load(s, 1.0, tags=tags).assemble()
            B = fe.boundary_mass(s, tags=tags).assemble()
            np.testing.assert_allclose(b, B @ np.ones(s.ndofs), atol=1e-15)
            assert (
                abs(float(b @ u.coefficients) - ((d - 1) / 3 + int(sign > 0))) < 2e-14
            )
    axes = [np.linspace(0, 1, 7)] * d
    sites = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    np.testing.assert_allclose(u.on_grid(axes)[..., 0], exact(sites), atol=2e-14)


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("p", (1, 2))
def test_tensor_de_rham_spaces(d: int, p: int) -> None:
    m = graded(d)
    v = fe.TensorSpace(m, degree=p)
    nd = fe.TensorSpace(m, "ND", p)
    rt = fe.TensorSpace(m, "RT", p)
    q = fe.TensorSpace(m, "L2", p - 1)
    assert nd.local_size == d * p * (p + 1) ** (d - 1)
    assert rt.local_size == d * (p + 1) * p ** (d - 1)
    assert q.local_size == p**d
    assert v.ndofs - nd.ndofs + (rt.ndofs - q.ndofs if d == 3 else q.ndofs) == 1
    g = fe.discrete_operator(v, nd, "grad")
    c = fe.discrete_operator(nd, rt if d == 3 else q, "curl")
    div = fe.discrete_operator(rt, q, "div")
    assert np.abs(c @ g).max() < 2e-10
    if d == 3:
        assert np.abs(div @ c).max() < 2e-10
    else:
        assert nd.ndofs == rt.ndofs
    vector = fe.project(rt, linear)
    np.testing.assert_allclose(div @ vector.coefficients, d, atol=2e-12)
    assert (
        abs(
            fe.boundary_load(rt, 1.0, trace="normal").assemble() @ vector.coefficients
            - d
        )
        < 1e-13
    )


@pytest.mark.numerical
@pytest.mark.parametrize("method", ("cg", "condensed", "sipg", "iipg", "nipg"))
@pytest.mark.parametrize("d", (1, 2, 3))
def test_tensor_poisson(d: int, method: str) -> None:
    m = graded(d)
    result = fe.poisson(
        m, -2 * d, degree=2, method=method, dirichlet=exact, tensor=True
    )
    assert result.field.l2_error(exact) < 5e-12
    if method == "condensed":
        space = result.field.space
        assert result.system_size == result.ndofs - len(space.dofs) - len(
            space.boundary_dofs()
        )


@pytest.mark.numerical
@pytest.mark.parametrize("d", (2, 3))
def test_tensor_vector_equations_and_mixed_flux(d: int) -> None:
    m = graded(d)
    # For p=2 the RT flux is exact even though pressure is only piecewise Q1.
    mixed = fe.mixed_darcy(m, -2 * d, degree=2, dirichlet=exact, tensor=True)
    assert mixed.flux
    assert mixed.flux.l2_error(lambda x: -2 * x) < 2e-12
    assert mixed.flux.l2_error(-2 * d, "div") < 2e-11
    projected = fe.project(mixed.field.space, exact)
    np.testing.assert_allclose(
        mixed.field.coefficients, projected.coefficients, atol=1e-12
    )
    maxwell = fe.maxwell(m, linear, tangent=linear, tensor=True, degree=2)
    assert maxwell.field.l2_error(linear) < 1e-12
    elasticity = fe.linear_elasticity(
        m, np.zeros(d), dirichlet=linear, condense=True, tensor=True, degree=2
    )
    assert elasticity.field.l2_error(linear) < 2e-12
    # (x_i - 0.5) has constant normal trace +0.5 on the unit box.
    grad_div = fe.grad_div(
        m, lambda x: x - 0.5, normal=0.5, tensor=True, degree=2, condense=True
    )
    assert grad_div.field.l2_error(lambda x: x - 0.5) < 2e-12


@pytest.mark.parametrize("d", (1, 2, 3))
def test_periodic_tensor_transport(d: int) -> None:
    m = graded(d)
    axes = tuple(range(d))
    for family, method in [("H1", "supg"), ("L2", "upwind")]:
        s = fe.TensorSpace(m, family, 2, periodic=axes)
        assert not np.any(s.faces.right < 0)
        if family == "H1":
            assert s.ndofs == 6 * 4 ** (d - 1)
            assert not len(s.boundary_dofs())
        u = fe.interpolate(s, 1.3)
        history = fe.transport(
            u, np.ones(d), end=0.01, method=method, dt=0.002, frames=3
        )
        np.testing.assert_allclose(history.coefficients, 1.3, atol=5e-12)


def test_trace_choice_and_validation() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 2)
    w = fe.TensorSpace(m, "L2", 0)
    u = fe.Field(w, [0.0, 1.0, 2.0, 3.0])
    assert u.at([0.5, 0.5], cell=2)[0] == 2
    assert u.at([0.25, 0.25])[0] == 0
    with pytest.raises(ValueError, match="trace"):
        u.at([0.5, 0.5])
    grid = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(
        u.on_grid([grid, grid])[..., 0], grid[:, None] * 2 + grid
    )
    with pytest.raises(ValueError, match="outside"):
        u.at([0.0, 0.0], cell=2)
    with pytest.raises(ValueError, match="unit"):
        w.tabulate([[2.0, 2.0]])
    with pytest.raises(ValueError, match="structured"):
        fe.TensorSpace(make_mesh(m.bounds, 2, kind="unstructured"))
    with pytest.raises(ValueError, match="periodic"):
        fe.TensorSpace(m, periodic=(0, 0))
    with pytest.raises(ValueError, match="Cartesian"):
        fe.TensorSpace(m, "CR")
    with pytest.raises(ValueError, match="Cartesian"):
        fe.poisson(m, 1.0, method="hybrid", tensor=True)


def test_oversized_rules_and_spaces_fail_before_allocation() -> None:
    m = graded(2)
    for basis in (fe.Space, fe.TensorSpace):
        with pytest.raises(ValueError, match="degree"):
            basis(m, degree=10**9)
        with pytest.raises(ValueError, match="basis"):
            basis(m, components=10**9)
    with pytest.raises(ValueError, match="degree"):
        fe.TraceSpace(m, 10**9)
    with pytest.raises(ValueError, match="degree"):
        fe.NURBSPatch.box(m.bounds, 2, degree=10**9)
    for rule in (fe.quadrature, fe.tensor_quadrature):
        with pytest.raises(ValueError, match="points"):
            rule(1, 10**9)


def test_matrix_free_vector_and_block_action() -> None:
    m = graded(2)
    s = fe.TensorSpace(m, "RT", 2)
    q = fe.TensorSpace(m, "L2", 1)
    mat = fe.bilinear(s, q, trial_op="div")
    op = mat.as_operator()
    rng = np.random.default_rng(42)
    for a, b in [(op, mat.assemble()), (op.T, mat.assemble().T)]:
        for cols in (1, 5):
            x = rng.normal(size=(a.shape[1], cols))
            np.testing.assert_allclose(a @ x, b @ x, atol=1e-14)


def test_split_material_in_a_quadrilateral() -> None:
    from scientific_solvers import Inputs, Problem, solve

    p = Problem("darcy")
    m = make_mesh(p.bounds, 4)
    k = np.where(m.centers[:, 0] > m.centers[:, 1], 8.0, 1.0)
    law = fe.CellData(k, on_simplices=True)
    s = fe.TensorSpace(m, degree=2)

    def u(x: Array) -> Array:
        return np.asarray(x[..., 0] + x[..., 1])

    # Conductivity jumps across x=y. The gradient (1,1) has zero normal
    # component on this line. Averaging the two triangles breaks this patch.
    for method in ("cg", "sipg"):
        patch = fe.poisson(
            m, 0.0, dirichlet=u, degree=2, tensor=True, method=method, conductivity=law
        )
        assert patch.field.l2_error(u) < 1e-12
    value = fe.interpolate(s, lambda x: x[..., 0])
    # ∫ k x = 1/2 + 7∫ x² dx, independently of the Cartesian spacing.
    expected = 0.5 + 7 / 3
    assert abs(fe.load(s, law).assemble() @ value.coefficients - expected) < 1e-13
    matrix = fe.mass(s, law).assemble()
    assert abs(np.sum(matrix @ value.coefficients) - expected) < 1e-13
    vel = fe.CellData(np.column_stack((k, np.zeros_like(k))), on_simplices=True)
    assert (
        abs(
            value.coefficients @ fe.convection(s, vel).apply(value.coefficients)
            - expected
        )
        < 1e-13
    )
    with pytest.raises(ValueError, match="counts"):
        fe.diffusion(s, fe.CellData(k))
    data = Inputs(permeability=k)
    for name in ("q_h1", "q_dg", "q_mixed"):
        result = solve(p, m, method=name, degree=2, inputs=data)
        assert result.native
        if result.native.flux:
            assert result.native.flux.l2_error(p.parameters["beta"], "div") < 1e-10
    swapped = k.copy()
    swapped[:2] = k[:2][::-1]
    a = solve(p, m, method="q_h1", degree=2, inputs=data)
    b = solve(p, m, method="q_h1", degree=2, inputs=Inputs(permeability=swapped))
    assert np.abs(a.values - b.values).max() > 1e-6
