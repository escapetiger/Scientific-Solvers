"""Heat dissipation, conservative waves and generalized eigenproblems."""

import numpy as np
import pytest

from scientific_solvers import Problem, make_mesh, solve
from scientific_solvers import fem as fe
from scientific_solvers.mesh import Array


def sine(x: Array) -> Array:
    return np.asarray(np.prod(np.sin(x * np.pi), axis=-1))


@pytest.mark.numerical
@pytest.mark.parametrize("tensor", (True, False))
@pytest.mark.parametrize("family", ("H1", "L2"))
def test_heat_and_wave_accuracy(tensor: bool, family: str) -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 8, kind="structured" if tensor else "unstructured")
    s = (fe.TensorSpace if tensor else fe.Space)(m, family, 2)
    u = fe.interpolate(s, sine)
    M = fe.mass(s).assemble()
    t = 0.2
    h = fe.heat(u, end=t, conductivity=0.1)
    assert (
        h.field().l2_error(lambda x: np.exp(-0.1 * 2 * np.pi**2 * t) * sine(x)) < 0.002
    )
    scale = np.array([v @ (M @ v) for v in h.coefficients])
    assert np.all(np.diff(scale) < 0)
    w, v = fe.wave(u, end=t, dt=0.001)
    assert w.steps >= 200
    assert (
        w.field().l2_error(lambda x: np.cos(np.pi * np.sqrt(2) * t) * sine(x)) < 0.002
    )
    A = fe.diffusion(s).assemble() if family == "H1" else fe.dg_diffusion(s)[0]
    energy = np.array(
        [
            q @ (A @ q) + r @ (M @ r)
            for q, r in zip(w.coefficients, v.coefficients, strict=True)
        ]
    )
    np.testing.assert_allclose(energy, energy[0], rtol=3e-12)


@pytest.mark.parametrize("family", ("H1", "L2"))
def test_nonzero_fixed_data(family: str) -> None:
    m = make_mesh([(0.0, 1.0)], 5)
    v = fe.Space(m, family, 2)

    def stationary(x: Array) -> Array:
        return np.asarray(1.0 + x[..., 0] ** 2)

    u = fe.interpolate(v, stationary)
    for theta in (0.5, 1.0):
        result = fe.heat(u, source=-2.0, dirichlet=stationary, theta=theta)
        assert result.field().l2_error(stationary) < 1e-12
    w, vel = fe.wave(u, source=-8.0, speed=2.0, dirichlet=stationary)
    assert w.field().l2_error(stationary) < 2e-12
    assert vel.field().l2_error() < 1e-11


def test_velocity_and_output_time_grid() -> None:
    p = Problem("wave_1d", parameters={"speed": 2.0}, end=0.125)
    m = make_mesh(p.bounds, 32)
    result = solve(p, m, degree=3, frames=4, dt=0.0005)
    x = np.array([0.253])
    freq = 2 * np.pi
    expected = [sine(x) * np.cos(freq * p.end), -freq * sine(x) * np.sin(freq * p.end)]
    np.testing.assert_allclose(result.at(x), expected, atol=2e-5)
    steps = int(result.diagnostics["steps"])
    assert steps % 3 == 0 and steps >= 250
    v = fe.Space(m, degree=3)
    y = fe.interpolate(v, lambda x: np.where((x[..., 0] == 1.0), 0.0, sine(x)))
    u, _ = fe.wave(fe.interpolate(v, 0.0), velocity=y, end=0.5, dt=0.0005)
    assert u.field().l2_error(lambda x: sine(x) / np.pi) < 1e-6


@pytest.mark.numerical
@pytest.mark.parametrize("n", (8, 18))
def test_laplacian_modes(n: int) -> None:
    m = make_mesh([(0.0, 1.0)] * 2, n)
    v = fe.Space(m, degree=2)
    A, M = fe.diffusion(v), fe.mass(v)
    eig = fe.eigenmodes(A, M, 4, fixed=v.boundary_dofs())
    np.testing.assert_allclose(
        eig.values, np.pi**2 * np.array([2.0, 5.0, 5.0, 8.0]), rtol=0.004
    )
    assert np.max(eig.residuals) < 1e-9
    assert not eig.vectors.flags.writeable
    np.testing.assert_allclose(
        eig.vectors.T @ (M.assemble() @ eig.vectors), np.eye(4), atol=1e-10
    )
    free = fe.eigenmodes(A, M, 3)
    assert abs(free.values[0]) < 1e-9
    np.testing.assert_allclose(free.values[1:], np.pi**2, rtol=0.001)


def test_periodic_heat_and_modal_limits() -> None:
    m = make_mesh([(0.0, 1.0)], 10)
    periodic = fe.Space(m, degree=2, periodic=(0,))
    u = fe.interpolate(periodic, lambda x: 0.5 + np.sin(2 * np.pi * x))
    out = fe.heat(u, dt=0.001, end=0.1)
    np.testing.assert_allclose(out.field().integral(), 0.5, atol=1e-13)
    v = fe.Space(m, degree=2)
    with pytest.raises(ValueError, match="boundary"):
        fe.wave(fe.interpolate(v, 1.0))
    with pytest.raises(ValueError, match="share"):
        fe.wave(u, fe.interpolate(v, 0.0))
    with pytest.raises(ValueError, match="steps"):
        fe.heat(u, dt=0.01, max_steps=2)
    with pytest.raises(ValueError, match="theta"):
        fe.heat(u, theta=0.4)
    with pytest.raises(ValueError, match="speed"):
        fe.wave(u, speed=0.0)
    with pytest.raises(ValueError, match="symmetric"):
        fe.eigenmodes(fe.convection(v, [1.0]), fe.mass(v))
    with pytest.raises(ValueError, match="positive"):
        fe.eigenmodes(fe.diffusion(v), -fe.mass(v))
    with pytest.raises(ValueError, match="modes"):
        fe.eigenmodes(fe.diffusion(v), fe.mass(v), modes=40)
    with pytest.raises(ValueError, match="forms"):
        fe.eigenmodes(fe.diffusion(v), fe.mass(periodic))
