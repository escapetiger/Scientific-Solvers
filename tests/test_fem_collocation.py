"""Independent identities for stage integration and conservative nonlinear forms."""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm

from scientific_solvers import (
    Inputs,
    Problem,
    Solution,
    compare_analytic,
    fem,
    make_mesh,
    solve,
)
from scientific_solvers.basics import exact, profile
from scientific_solvers.discretizations import settings
from scientific_solvers.fem.collocation import radau_factor, tableau
from scientific_solvers.mesh import Array
from scientific_solvers.numerical.space import Space
from scientific_solvers.studies import configure
from scientific_solvers.workbench.config import preview


@pytest.mark.parametrize("size", [2, 3, 4, 8, 17, 33])
def test_radau_tableau(size: int) -> None:
    a = tableau(size)
    nodes = a.sum(axis=1)
    assert np.all(np.diff(nodes) > 0) and nodes[0] > 0
    assert nodes[-1] == pytest.approx(1.0)
    for k in range(size):
        np.testing.assert_allclose(a @ nodes**k, nodes ** (k + 1) / (k + 1), atol=3e-14)
    for k in range(2 * size - 1):
        assert a[-1] @ nodes**k == pytest.approx(1 / (k + 1), abs=4e-14)


@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("line", [False, True])
def test_stages_match_dense_equations(wave: bool, line: bool) -> None:
    rng = np.random.default_rng(312)
    n = 6
    m, k = rng.normal(size=(2, n, n))
    m = m.T @ m + np.eye(n)
    k = k.T @ k
    loads = rng.normal(size=(5, n))
    dt = 0.36
    a = dt * tableau(5)
    lhs = np.kron(np.eye(5), m) + np.kron(a @ a if wave else a, k)
    expected = np.linalg.solve(lhs, (a @ loads).ravel())
    factor = radau_factor(
        sparse.csr_matrix(m), sparse.csr_matrix(k), dt, 5, line=line, wave=wave
    )
    np.testing.assert_allclose(factor(loads).ravel(), expected, rtol=3e-12, atol=3e-14)


@pytest.mark.parametrize("kind", ["H1", "L2"])
@pytest.mark.parametrize(("wave", "index"), [(False, 0), (True, 0), (True, 1)])
def test_time_convergence_with_static_lifting(
    kind: str, wave: bool, index: int
) -> None:
    m = make_mesh([(0.0, 1.0)], 4, kind="unstructured", seed=27)
    v = fem.Space(m, kind, 3)
    # Each discrete eigenmode gives an exact solution of the spatial ODE.
    mass = fem.mass(v).assemble().toarray()
    if kind == "L2":
        stiffness = fem.dg_diffusion(v)[0].toarray()
        free = np.arange(v.ndofs)
    else:
        stiffness = fem.diffusion(v).assemble().toarray()
        free = np.setdiff1d(np.arange(v.ndofs), v.boundary_dofs())
    from scipy.linalg import eigh

    select = np.ix_(free, free)
    ev, vec = eigh(stiffness[select], mass[select])
    mode = np.zeros(v.ndofs)
    mode[free] = vec[:, index]
    start = fem.Field(v, mode + 0.7)
    duration = 0.375 if wave else 0.18
    exact_mode = (
        expm(np.array([[0, 1], [-ev[index], 0]]) * duration) @ np.array([1.0, 0.4])
        if wave
        else np.array([np.exp(-ev[index] * duration)])
    )
    errors = []
    for intervals in (16, 32, 64) if wave else (4, 8, 16):
        dt = duration / intervals
        if wave:
            u, velocity = fem.wave(
                start,
                fem.Field(v, 0.4 * mode),
                dirichlet=0.7,
                frames=2,
                end=duration,
                dt=dt,
                integrator="radau",
            )
            error = np.linalg.norm(velocity.coefficients[-1] - mode * exact_mode[1])
        else:
            u = fem.heat(
                start, dirichlet=0.7, frames=2, end=duration, dt=dt, integrator="radau"
            )
            error = 0.0
        assert u.steps == intervals
        errors.append(
            error + np.linalg.norm(u.coefficients[-1] - 0.7 - mode * exact_mode[0])
        )
    if wave and index == 0:
        # At 64 steps the first wave mode has only ~5e-12 truncation error.
        # Check its absolute error there. The second mode resolves both slopes.
        assert errors[-1] < 1e-11
        errors = errors[:2]
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all((rates > 4.65) & (rates < 5.35)), (errors, rates)


@pytest.mark.parametrize("family", ["heat_2d", "wave_2d", "heat_3d", "wave_3d"])
@pytest.mark.parametrize("method", ["cg", "dg", "q_h1", "q_dg"])
def test_radau_spatial_refinement(family: str, method: str, tmp_path: Path) -> None:
    p = Problem(family, end=0.19)
    d = len(p.bounds)
    errors = []
    for n in (2, 3):
        mesh = make_mesh(p.bounds, n)
        result = solve(
            p, mesh, method=method, degree=2, integrator="radau", frames=3, dt=0.07
        )
        measurement = compare_analytic(result)
        assert measurement and result.diagnostics["time_integrator"] == "Radau IIA 3"
        errors.append(sum((v["l2"] or 0.0) ** 2 for v in measurement.values()))
        assert result.values.shape[-1] == (2 if p.model == "wave" else 1)
        if d == 2:
            path = tmp_path / f"{family}-{n}.npz"
            result.save(path)
            assert compare_analytic(Solution.load(path)) == measurement
    assert errors[1] < errors[0]


def test_cole_hopf_solution_and_parameters() -> None:
    p = Problem(
        "burgers_1d",
        parameters={"nu": 0.05, "contrast": -0.66, "mean": -0.37, "phase": 0.28},
        bounds=[(-1.0, 1.4)],
    )
    x = np.linspace(-1.0, 1.4, 67)[:, None]
    t = 0.072

    def u(x: Array, t: float) -> Array:
        result = exact(p, x, t)
        assert result is not None
        return result[:, 0]

    eps = 5.0e-5
    base = u(x, t)
    assert base[0] == pytest.approx(base[-1])
    np.testing.assert_array_equal(profile(p, x), u(x, 0.0))
    dx = (u(x + eps, t) - u(x - eps, t)) / (2 * eps)
    dxx = (u(x + eps, t) + u(x - eps, t) - 2 * base) / eps**2
    dt = (u(x, t + eps) - u(x, t - eps)) / (2 * eps)
    np.testing.assert_allclose(dt + base * dx, p.parameters["nu"] * dxx, atol=8.0e-8)
    for bad in ({"nu": 0.0}, {"contrast": 1.0}, {"contrast": -1.0}):
        with pytest.raises(ValueError):
            Problem("burgers_1d", parameters=bad)
    assert Problem(
        "burgers", parameters={"nu": np.pi * 0.05}
    ).burgers_diffusivity == pytest.approx(0.05)
    with pytest.raises(ValueError, match="Burgers"):
        _ = Problem("advection").burgers_diffusivity


@pytest.mark.parametrize("method", ["cg", "dg"])
@pytest.mark.parametrize("degree", range(1, 7))
def test_cole_hopf_convergence(method: str, degree: int) -> None:
    p = Problem("burgers_1d")
    errors = []
    for n in (16, 32):
        m = make_mesh(p.bounds, n)
        s = solve(p, m, method=method, degree=degree, frames=3)
        metrics = compare_analytic(s)
        assert metrics and s.native
        assert s.diagnostics["scheme"] == "galerkin"
        assert float(s.diagnostics["balance_drift"]) < 1.0e-12
        errors.append(metrics["u"]["l2"] or 0.0)
    assert abs(np.log2(errors[0] / errors[1]) - (degree + 1)) < 0.2


@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("degree", [1, 2, 4, 8, 16])
def test_nodal_bernstein_roundtrip_and_solver(dg: bool, degree: int) -> None:
    p = Problem("burgers_1d")
    mesh = make_mesh(p.bounds, 7, kind="unstructured")
    s = Space(mesh, p.periodic, dg=dg, degree=degree)
    values = profile(p, s.basis.nodes)[:, None]
    np.testing.assert_allclose(
        s.nodal(s.control(values)), values, rtol=1.0e-12, atol=1.0e-13
    )
    r = solve(
        p, mesh, method="dg" if dg else "cg", scheme="graph", degree=degree, frames=3
    )
    assert r.native and r.diagnostics["scheme"] == "graph"
    np.testing.assert_allclose(r.native.coefficients[0], values[:, 0], rtol=1.0e-12)
    np.testing.assert_allclose(
        r.values[0, :, 0], profile(p, mesh.points[s.vertex]), rtol=1.0e-12
    )
    assert float(r.diagnostics["balance_drift"]) < 2.0e-10


@pytest.mark.parametrize("method", ["cg", "dg"])
@pytest.mark.parametrize("scheme", ["graph", "galerkin"])
def test_identical_discrete_burgers_problem(
    method: str, scheme: str, tmp_path: Path
) -> None:
    basic = Problem("burgers_1d", parameters={"mean": 0.33, "nu": 0.1})
    benchmark = Problem("burgers", parameters={"nu": np.pi * 0.1}, end=basic.end)
    m = make_mesh(basic.bounds, 16, kind="unstructured")
    initial = Inputs(state=profile(basic, m.points)[:, None])
    reference = solve(basic, m, method=method, degree=1, frames=4, scheme=scheme)
    applied = solve(
        benchmark, m, method=method, degree=1, frames=4, scheme=scheme, inputs=initial
    )
    np.testing.assert_allclose(
        reference.values, applied.values, rtol=1.0e-13, atol=1.0e-14
    )
    assert compare_analytic(applied) is None
    other = solve(
        benchmark, m, method=method, degree=3, frames=4, scheme=scheme, inputs=initial
    )
    assert other.native and initial.state is not None
    order = np.argsort(m.points[:, 0])
    assert isinstance(other.native.space, fem.Space)
    x = other.native.space.nodes[:, 0]
    np.testing.assert_allclose(
        other.native.coefficients[0],
        np.interp(x, m.points[order, 0], initial.state[order, 0]),
        atol=1.0e-13,
    )
    path = tmp_path / "query.npz"
    other.save(path)
    np.testing.assert_array_equal(Solution.load(path).values, other.values)


def test_preview_and_time_limits(tmp_path: Path) -> None:
    p = Problem("burgers_1d")
    study = configure(
        {
            "problem": {"family": p.family},
            "methods": ["cg@1", "cg@3", "dg"],
            "fem": {"dg": {"scheme": "graph"}},
            "convergence": 3,
            "mesh": {"resolution": 4},
        }
    )
    estimate = preview(study, tmp_path, None)
    for method in ("cg@1", "cg@3"):
        solution = solve(
            p, study.levels[-1], method="cg", frames=study.frames, **study.fem[method]
        )
        assert estimate["steps_by_method"][method] == solution.diagnostics["steps"]
    with pytest.raises(ValueError, match="budget"):
        solve(p, study.mesh, method="cg", max_steps=2)
    with pytest.raises(ValueError, match="periodic"):
        solve(Problem("burgers", boundary="outflow"), study.mesh, scheme="galerkin")
    with pytest.raises(ValueError, match="periodic"):
        configure(
            {
                "problem": {"family": "burgers", "boundary": "outflow"},
                "method": "cg",
                "fem": {"cg": {"scheme": "galerkin"}},
            }
        )
    for scheme in ("unknown", ""):
        with pytest.raises(ValueError, match="stabilization"):
            settings(p.family, "dg", scheme=scheme)
    with pytest.raises(ValueError, match="Burgers"):
        settings("advection", "cg", scheme="galerkin")
    with pytest.raises(ValueError, match="integrator|radau"):
        settings("heat_1d", "dg", integrator="newmark")


def test_galerkin_validation() -> None:
    m = make_mesh([(0.0, 1.0)], 4)
    start = fem.interpolate(fem.Space(m), 1.0)
    with pytest.raises(ValueError, match="periodic"):
        fem.scalar_conservation(start, np.square, np.abs)
    s = fem.interpolate(fem.Space(m, periodic=(0,)), 1.0)
    with pytest.raises(ValueError, match="shape"):
        fem.scalar_conservation(s, lambda u: u.ravel()[:2], np.abs)
    with pytest.raises(ValueError, match="nonnegative"):
        fem.scalar_conservation(s, np.square, lambda u: -np.abs(u))
    with pytest.raises(ValueError, match="nonnegative"):
        fem.scalar_conservation(s, np.square, np.abs, viscosity=-0.1)
    with pytest.raises(ValueError, match="penalty"):
        fem.scalar_conservation(s, np.square, np.abs, penalty=3.0)
    with pytest.raises(ValueError, match="theta"):
        fem.heat(start, theta=1.0, integrator="radau")
    with pytest.raises(ValueError, match="newmark"):
        fem.wave(start, integrator="theta")
