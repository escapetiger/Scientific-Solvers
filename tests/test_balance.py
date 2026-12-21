"""Verify the control basis and conservation independently of the time loop."""

from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import EQUATIONS, Problem, Solution, fem, make_mesh, solve
from scientific_solvers.discretizations import uses_balance_law
from scientific_solvers.fem.quadrature import polynomials, quadrature
from scientific_solvers.inputs import conserved
from scientific_solvers.numerical.bernstein import moments, partials
from scientific_solvers.numerical.laws import Transport
from scientific_solvers.numerical.space import Space
from scientific_solvers.numerical.viscosity import ViscousForm


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_exact_bernstein_products(d: int, p: int) -> None:
    points, w = quadrature(d, 2 * p)
    v, g = polynomials(points, p, bernstein=True)
    ref = (v.T * w) @ v
    mass = moments(d, p, p)
    np.testing.assert_allclose(mass, ref, rtol=5e-14, atol=5e-17)
    assert not mass.flags.writeable
    np.testing.assert_allclose(mass.sum(axis=1), 1.0 / len(ref), atol=1e-14)
    np.testing.assert_allclose(
        partials(d, p), np.einsum("q,qi,qjk->ijk", w, v, g), atol=8e-15
    )


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_global_operators_and_seams(d: int, dg: bool, p: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 3 if d < 3 else 2, kind="unstructured", seed=4)
    s = Space(m, tuple(range(d)), dg=dg, degree=p)
    assert np.min(s.mass) > 0
    np.testing.assert_allclose(s.mass.sum(), 1.0, atol=1e-13)
    np.testing.assert_allclose(s.consistent @ np.ones(s.size), s.mass, atol=1e-15)
    for c in s.derivative:
        np.testing.assert_allclose(c @ np.ones(s.size), 0.0, atol=4e-15)
        np.testing.assert_allclose((c + c.T).data, 0.0, atol=4e-15)
    coeff = np.random.default_rng(42).normal(size=(s.size, 2))
    values = s.nodal(coeff)
    for a, b in zip(coeff.T, values.T, strict=True):
        field = fem.Field(s.basis, b)
        np.testing.assert_allclose(field.integral(), s.mass @ a, atol=1e-13)
        np.testing.assert_allclose(
            s.consistent @ a,
            s.transform.T @ (fem.mass(s.basis).assemble() @ b),
            atol=1e-13,
        )
    stiffness = s.unit_diffusion
    np.testing.assert_allclose(stiffness @ np.ones(s.size), 0.0, atol=5e-12)
    np.testing.assert_allclose((stiffness - stiffness.T).data, 0.0, atol=1e-12)
    # The face orientation must match even when its endpoints live on opposite seams.
    continuous = s.pressure_space
    a, b = continuous.left, continuous.right
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_affine_input_and_physical_derivatives(dg: bool, p: int) -> None:
    m = make_mesh([(-2.0, 1.0), (4.0, 4.5)], 3, kind="unstructured", seed=2)
    s = Space(m, dg=dg, degree=p)
    slope = np.array([0.75, -1.25])
    control = s.restrict((m.points @ slope + 1.0)[:, None])[:, 0]
    np.testing.assert_allclose(
        s.nodal(control), s.basis.nodes @ slope + 1.0, atol=1e-13
    )
    for c, a in zip(s.derivative, slope, strict=True):
        np.testing.assert_allclose((c @ control) / s.mass, a, atol=1e-11)


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("p", [2, 3])
def test_gas_viscous_volume_against_independent_quadrature(d: int, p: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured", seed=13)
    s = Space(m, degree=p)
    rng = np.random.default_rng(602)
    rho = 1.0 + rng.random(s.size)
    u = rng.normal(size=(s.size, d))
    diffusion = 0.1 + rng.random((d, d))
    form = ViscousForm(s, diffusion)
    target = np.zeros((s.size, d + 2))
    form.add(target, rho, u)
    # Direct physical-gradient integration uses a higher degree rule.
    b, w = quadrature(d, 4 * p + 1)
    phi, db = polynomials(b, p, bernstein=True)
    ref = np.zeros_like(target)
    for cell, ids in enumerate(s.dofs):
        grad = db @ m.gradients[cell]
        dv = grad.swapaxes(-1, -2) @ u[ids]
        flux = -(phi @ rho[ids])[:, None, None] * dv * diffusion.T
        work = (flux * (phi @ u[ids])[:, None, :]).sum(axis=-1, keepdims=True)
        rhs = grad @ np.concatenate((flux, work), axis=2)
        ref[ids, 1:] += m.volumes[cell] * np.einsum("q,qij->ij", w, rhs)
    np.testing.assert_allclose(target, ref, atol=2e-13)
    assert np.max(form.rate(rho)) > 0


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("dg", [False, True])
def test_viscous_flux_balance_and_uniform_flow(d: int, dg: bool) -> None:
    p = Problem(f"{d}d_cfd", parameters={"eta": 0.1, "zeta": 0.03})
    m = make_mesh(p.bounds, 2, kind="unstructured", seed=2)
    s = Space(m, p.periodic, dg=dg, degree=3)
    v = np.random.default_rng(64).random((s.size, d + 2)) + 0.5
    q = conserved(p, v)
    law = Transport(p, s)
    assert law.step_limit(v) > 0
    for load in law.wave_loads(q, v):
        np.testing.assert_allclose(load.sum(axis=0), 0.0, atol=2e-12)
    uniform = np.full_like(v, 0.75)
    for load in law.wave_loads(conserved(p, uniform), uniform):
        np.testing.assert_allclose(load, 0.0, atol=2e-13)


@pytest.mark.parametrize("family", [k for k in EQUATIONS if uses_balance_law(k)])
@pytest.mark.parametrize("method", ["cg", "dg"])
def test_benchmark_polynomial_history(family: str, method: str, tmp_path: Path) -> None:
    p = Problem(family, end=0.001, boundary="wall" if family == "swe" else None)
    m = make_mesh(p.bounds, (10, 4, 2)[len(p.bounds) - 1], kind="unstructured", seed=16)
    result = solve(p, m, method=method, degree=2, frames=3)
    assert result.native and result.diagnostics["basis"] == "Bernstein"
    assert isinstance(result.native.space, fem.Space)
    assert result.native.space.degree == 2 and result.method == method
    assert result.broken == (method == "dg")
    result.save(tmp_path / "field.npz")
    s = Solution.load(tmp_path / "field.npz")
    assert s.native
    np.testing.assert_array_equal(result.values, s.values)
    np.testing.assert_array_equal(result.native.coefficients, s.native.coefficients)
    if family in ("swe", "burgers") or family.endswith("_cfd"):
        assert float(s.diagnostics["balance_drift"]) < 2e-12
        if family != "burgers":
            assert np.min(s.values[..., 0]) > 0.0
            if family != "swe":
                assert np.min(s.values[..., -1]) > 0.0
    if family == "ns_incom":
        assert float(s.diagnostics["weak_divergence"]) < 1e-6


def test_preflight_control_space() -> None:
    m = make_mesh([(0.0, 1.0)] * 3, 3)
    with pytest.raises(ValueError, match="degree or mesh size"):
        Space(m, degree=15)
    with pytest.raises(ValueError, match="degree"):
        Space(m, degree=0)
