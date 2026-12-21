"""High-order line interpolation, evolution, archives and reference checks."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from scientific_solvers import Problem, Solution, fem, make_mesh, solve
from scientific_solvers.comparison import compare_analytic
from scientific_solvers.fem.quadrature import lobatto
from scientific_solvers.representation import Native


@pytest.mark.parametrize("p", [1, 2, 7, 16, 32, 64, 96])
def test_lobatto_basis_and_derivative(p: int) -> None:
    x, w, D = lobatto(p)
    assert not x.flags.writeable and not w.flags.writeable and not D.flags.writeable
    assert x[0] == 0.0 and x[-1] == 1.0 and np.all(np.diff(x) > 0)
    mesh = make_mesh([(-2.0, 1.0)], 4, kind="unstructured", seed=3)
    v = fem.Space(mesh, "H1", p, lobatto=True)
    b = np.column_stack((1 - x, x))
    np.testing.assert_array_equal(v.tabulate(b)[0, :, :, 0], np.eye(p + 1))
    np.testing.assert_allclose(D @ (x**p), p * (x ** (p - 1)), atol=2e-11)
    r = min(p, 8)
    u = fem.interpolate(v, lambda z: ((z[..., 0] + 2.0) / 3.0) ** r)
    t = np.linspace(0, 1, 25)
    b = np.column_stack((1.0 - t, t))
    physical = b @ mesh.points[mesh.cells]
    np.testing.assert_allclose(u.evaluate(b), ((physical + 2.0) / 3.0) ** r, atol=2e-14)
    np.testing.assert_allclose(
        u.evaluate(b, "grad"),
        (r / 3.0) * ((physical + 2.0) / 3.0) ** (r - 1),
        atol=5e-11,
    )
    np.testing.assert_allclose(u.integral(), 3.0 / (r + 1), atol=1e-14)
    np.testing.assert_allclose(
        fem.PartialForm(v).apply(u.coefficients),
        fem.mass(v).assemble() @ u.coefficients,
        atol=1e-13,
    )


@pytest.mark.parametrize("name", ["advection_1d", "poisson_1d"])
@pytest.mark.parametrize("method", ["cg", "dg"])
@pytest.mark.parametrize("p", [16, 32, 64])
def test_high_order_accuracy_and_archive(
    name: str, method: str, p: int, tmp_path: Path
) -> None:
    query = Problem(name)
    mesh = make_mesh(query.bounds, 3, kind="unstructured", seed=4)
    s = solve(query, mesh, method=method, degree=p, frames=4)
    error = compare_analytic(s)
    assert error and error["u"]["l2"] is not None and error["u"]["l2"] < 2e-11
    assert s.native and s.native.lobatto
    assert s.metadata()["format"] == "scientific-solvers/field/3"
    path = tmp_path / "line.npz"
    s.save(path)
    restored = Solution.load(path)
    assert restored.native and restored.native.lobatto
    np.testing.assert_array_equal(s.native.coefficients, restored.native.coefficients)
    np.testing.assert_array_equal(restored.at([0.3]), s.at([0.3]))
    assert s.native.probe_geometry(mesh)["nodes"] == lobatto(p)[0].tolist()
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["line_nodes"][1] += 1e-4
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="nodes"):
        Solution.load(path)


def test_archive_retains_equispaced_interpretation(tmp_path: Path) -> None:
    p = Problem("poisson_1d")
    m = make_mesh(p.bounds, 4)
    space = fem.Space(m, "H1", 8, lobatto=False)
    f = fem.interpolate(space, lambda x: x[..., 0] ** 3)
    original = Native(space, f.coefficients[None])
    v = original.vertices(m, m, np.arange(len(m.cells)), (0,))
    old = Solution(p, m, "h1", np.zeros(1), v, {"degree": 8}, original)
    file = tmp_path / "legacy.npz"
    old.save(file)
    restored = Solution.load(file)
    assert restored.native and not restored.native.lobatto
    assert restored.metadata()["format"] == "scientific-solvers/field/2"
    np.testing.assert_allclose(restored.at([0.312]), [0.312**3], atol=1e-14)


@pytest.mark.parametrize("family", ["H1", "L2"])
@pytest.mark.parametrize("p", [1, 3, 8])
def test_preassembled_affine_taylor_matches_stages(family: str, p: int) -> None:
    m = make_mesh([(0.0, 1.0)], 5)
    v = fem.Space(m, family, p)
    method = "h1" if family == "H1" else "upwind"
    u = fem.interpolate(v, lambda x: np.sin(2 * x[..., 0]))

    # Identical step length. One long call uses the polynomial update and
    # two short calls use the stage recurrence, including the inflow load.
    def run(start: fem.Field, end: float) -> fem.Field:
        result = fem.transport(
            start,
            [-0.5],
            inflow=0.37,
            end=end,
            frames=2,
            dt=1.0 / 1024,
            method=method,
            integrator="taylor",
        )
        assert result.steps == int(1024 * end)
        return result.field()

    once = run(u, 1.0 / 16)
    twice = run(run(u, 1.0 / 32), 1.0 / 32)
    np.testing.assert_allclose(
        once.coefficients, twice.coefficients, rtol=0.0, atol=4e-14
    )


def test_explicit_cg_factorization_and_invalid_controls() -> None:
    m = make_mesh([(0.0, 1.0)], 10)
    v = fem.Space(m, "H1", 3, periodic=(0,))
    u = fem.interpolate(v, lambda x: np.sin(2 * np.pi * x[..., 0]))
    a = fem.transport(u, [0.25], integrator="taylor", end=0.04)
    b = fem.transport(
        u,
        [0.25],
        integrator="taylor",
        end=0.04,
        mass_factor=lambda matrix: splu(matrix.tocsc()).solve,
    )
    np.testing.assert_allclose(a.coefficients, b.coefficients, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="factor"):
        fem.transport(u, [1.0], integrator="midpoint", mass_factor=lambda f: f)
    with pytest.raises(ValueError, match="degree"):
        fem.Space(m, degree=10**9)
    with pytest.raises(ValueError, match="degree"):
        fem.Space(m, degree=64, lobatto=False)
    with pytest.raises(ValueError, match="Lobatto"):
        fem.Space(m, "L2", 0, lobatto=True)
    with pytest.raises(ValueError, match="Lobatto"):
        fem.Space(make_mesh([(0.0, 1.0)] * 2, 2), degree=3, lobatto=True)


@pytest.mark.parametrize("method", ["dg", "central", "q_dg", "q_central"])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_constant_transport_space(method: str, dimension: int, tmp_path: Path) -> None:
    from scientific_solvers.studies import configure

    p = Problem(f"advection_{dimension}d")
    m = make_mesh(p.bounds, (24, 5, 3)[dimension - 1])
    if dimension == 1 and method.startswith("q_"):
        with pytest.raises(ValueError, match="method"):
            solve(p, m, method=method, degree=0)
        return
    study = configure(
        {"problem": {"family": p.family}, "methods": [f"{method}@0", f"{method}@1"]}
    )
    assert study.fem[method + "@0"]["degree"] == 0
    s = solve(p, m, method=method, degree=0, frames=4)
    assert s.native and s.broken and s.native.polynomial_degree == 0
    assert (
        np.max(
            np.ptp(s.values[:, :, 0].reshape(len(s.times), len(m.cells), -1), axis=2)
        )
        < 1.0e-13
    )
    fields = s.values[:, :, 0].reshape(len(s.times), len(m.cells), -1)
    np.testing.assert_allclose(fields[:, :, 0] @ m.volumes, 0.0, atol=2.0e-8)
    path = tmp_path / "field.npz"
    s.save(path)
    np.testing.assert_array_equal(Solution.load(path).values, s.values)


def test_dg0_cell_averages_and_rate() -> None:
    from scientific_solvers import MatchedFields, compare_analytic

    p = Problem("advection_1d", parameters={"phase": 0.0})
    errors = []
    for n in (64, 128):
        m = make_mesh(p.bounds, n)
        result = solve(p, m, method="dg", degree=0, frames=3)
        ends = m.points[m.cells, 0]
        expected = (
            np.diff(-np.cos(2 * np.pi * ends), axis=1).ravel()
            / np.diff(ends, axis=1).ravel()
            / (2 * np.pi)
        )
        np.testing.assert_allclose(result.values[0, ::2, 0], expected, atol=3e-14)
        error = compare_analytic(result)
        assert error
        errors.append(error["u"]["l2"] or 0.0)
    assert 0.9 < np.log2(errors[0] / errors[1]) < 1.1
    m = make_mesh(p.bounds, 2)
    group = MatchedFields(
        [solve(p, m, method="dg", degree=i, frames=3) for i in [0, 1, 48]]
    )
    assert group.names == ("dg@0", "dg@1", "dg@48")
    norms, _ = group.metrics("u")
    assert norms["dg@48"] == pytest.approx(1 / np.sqrt(2))
    for name in ("heat_1d", "burgers_1d", "poisson_1d"):
        with pytest.raises(ValueError, match="degree"):
            solve(Problem(name), m, method="dg", degree=0)


@pytest.mark.parametrize("order", [16, 20, 32, 64, 100, 172, 512, 2048])
def test_dense_series_with_nonzero_inflow_source(order: int) -> None:
    from scientific_solvers.fem.transport import _taylor_map

    rng = np.random.default_rng(order)
    g = 0.1 * rng.normal(size=(11, 11))
    x, b = rng.normal(size=(2, 11))
    actual = _taylor_map(g, b, order)(x)
    term = g @ x + b
    expected = x + term
    for k in range(2, order + 1):
        term = (g @ term) / k
        expected += term
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=2e-15)
