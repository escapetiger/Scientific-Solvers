"""Forward coverage, conservation, accuracy and independent NOEM controls."""

from math import exp
from pathlib import Path

import numpy as np
import pytest
from scripts.check_dynamics import CASES, dam_break, relative
from scripts.refinement import (
    balance,
    darcy_error,
    gas_error,
    gas_wave,
    transport_error,
    wave_inputs,
)

from scientific_solvers import (
    EQUATIONS,
    MESHES,
    Inputs,
    Problem,
    Solution,
    fit_element,
    initial_fields,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import cg_control, compare
from scientific_solvers.inputs import conserved
from scientific_solvers.mesh import Array
from scientific_solvers.neural.simplex import ElementOperator
from scientific_solvers.numerical.laws import Transport
from scientific_solvers.numerical.space import Constrained, Space

pytestmark = pytest.mark.numerical


@pytest.fixture(scope="module")
def element() -> ElementOperator:
    return fit_element()


@pytest.mark.parametrize("family", tuple(EQUATIONS))
@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_all_weak_problems(
    family: str, kind: str, method: str, element: ElementOperator
) -> None:
    p = Problem(family, end=EQUATIONS[family].end * 0.015, seed=13)
    m = make_mesh(p.bounds, (24, 6, 3)[p.equation.dimension - 1], kind=kind)
    data = initial_fields(p, m)
    ids = np.arange(0, len(m.cells), 3, dtype=np.int64) if method == "noem" else None
    operator = element if method == "noem" else None
    progress = []
    r = solve(
        p,
        m,
        inputs=data,
        method=method,
        frames=4,
        dt=p.end / 7 if p.end else None,
        operator=operator,
        elements=ids,
        progress=lambda phase, t, steps: progress.append(t),
    )
    assert np.isfinite(r.values).all() and not r.values.flags.writeable
    assert r.fields == p.equation.fields
    assert r.times[-1] == p.end and r.values.shape[0] == (4 if p.end else 1)
    assert (
        progress[0] == 0.0
        and progress[-1] == 1.0
        and min(np.diff(progress)) >= -1.0e-12
    )
    if p.family == "ns_incom":
        assert float(r.diagnostics["weak_divergence"]) < 1.0e-7
        for name in ("vx", "vy"):
            traces = r.local(name)
            f = r.mesh.faces
            exterior = f.right < 0
            # A DG node at the same coordinate in a different cell need
            # not be part of a boundary facet.
            assert (
                np.max(abs(traces[f.left[exterior, None], f.left_nodes[exterior]]))
                < 1e-10
            )
    if method == "noem":
        assert ids is not None
        assert int(r.diagnostics["spatial_dofs"]) - int(
            r.diagnostics["retained_dofs"]
        ) == 2 * len(ids)
        assert r.diagnostics["operator"] == element.fingerprint
        ref = cg_control(
            r, data, coarse=m, elements=ids, dt=p.end / 7 if p.end else None
        )
        errors = compare(r, ref)
        for k in r.fields:
            assert float(errors[k]["l2"] or 0.0) < 2.0e-6
    if family in ("burgers", "advection") or family.endswith("cfd"):

        def totals(i: int) -> list[float]:
            v = conserved(p, r.values[i])
            local = (
                v.reshape(*r.mesh.cells.shape, -1)
                if method == "dg"
                else v[r.mesh.cells]
            )
            return list(r.mesh.volumes @ local.mean(axis=1))

        assert np.allclose(totals(0), totals(-1), atol=2.0e-10)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
@pytest.mark.parametrize("kind", MESHES)
def test_refinement(kind: str, method: str, element: ElementOperator) -> None:
    for p, sizes, measure in [
        (Problem("advection", profile="sine", end=0.25), (16, 64), transport_error),
        (Problem("darcy", profile="uniform"), (4, 16), darcy_error),
    ]:
        errors = []
        for n in sizes:
            m = make_mesh(p.bounds, n, kind=kind, seed=4)
            r = solve(
                p,
                m,
                method=method,
                operator=element if method == "noem" else None,
                frames=2,
            )
            errors.append(measure(r))
        assert errors[1] < 0.0025 and errors[1] < errors[0] * 0.25


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_logistic_and_water_equilibria(method: str, element: ElementOperator) -> None:
    q = Problem(
        "1d_reacdiff", parameters={"rho": 2.0, "nu": 5.0}, profile="uniform", end=0.5
    )
    model = element if method == "noem" else None
    r = solve(
        q, make_mesh(q.bounds, 12, kind="unstructured"), method=method, operator=model
    )
    assert np.max(abs(r.field("u") - 1.0 / (1.0 + exp(-1.0)))) < 1.0e-9
    for bc in ("wall", "periodic", "outflow"):
        p = Problem("swe", profile="uniform", end=0.05, boundary=bc)
        r = solve(
            p,
            make_mesh(p.bounds, 4, kind="unstructured"),
            method=method,
            operator=model,
        )
        assert np.allclose(r.values, r.values[:1], atol=1.0e-9)


@pytest.mark.parametrize("method", ("dg", "cg", "noem"))
def test_mesh_conforming_shocks(method: str, element: ElementOperator) -> None:
    model = element if method == "noem" else None
    for name in (
        "Sod2.hdf5",
        "Sod3.hdf5",
        "2D_shock.hdf5",
        "KH_M01_dk10_Re1e3.hdf5",
        "OTVortex.hdf5",
        "BlastWave.hdf5",
    ):
        from scientific_solvers.catalog import PRESETS

        p = Problem(PRESETS[name].family, preset=name, end=0.001)
        m = make_mesh(
            p.bounds, (32, 8, 4)[p.equation.dimension - 1], kind="unstructured"
        )
        r = solve(p, m, method=method, frames=2, dt=0.0002, operator=model)
        assert np.min(r.field("pressure")) > 0.0 and np.min(r.field("density")) > 0.0


def test_discontinuous_observations_and_exports(tmp_path: Path) -> None:
    p = Problem("advection", end=0.125)
    m = make_mesh(p.bounds, 2)
    x = np.arange(8, dtype=float).reshape(2, 4, 1)
    r = Solution(p, m, "dg", np.array([0.0, 0.125]), x)
    with pytest.raises(ValueError, match="trace"):
        r.at([0.5])
    assert r.at([0.5], cell=0)[0] == 5.0
    assert r.at([0.5], cell=1)[0] == 6.0
    with pytest.raises(ValueError):
        r.at([0.01], cell=1)
    assert r.integral("u") == 5.5
    archive = tmp_path / "field.npz"
    r.save(archive)
    loaded = Solution.load(archive)
    assert loaded.mesh.fingerprint == m.fingerprint and np.array_equal(loaded.values, x)
    meshio = pytest.importorskip("meshio")
    dest = tmp_path / "trace.vtu"
    r.write_vtu(dest)
    points = meshio.read(dest)
    assert len(points.points) == 4 and np.array_equal(
        points.point_data["u"], x[-1, :, 0]
    )


def test_only_explicit_methods_and_diagnostic_failures(
    element: ElementOperator,
) -> None:
    p = Problem("advection")
    m = make_mesh(p.bounds, 12)
    for k in ("fd", "fv", "auto", "hybrid", "neural", "noem"):
        with pytest.raises(ValueError):
            solve(p, m, method=k)
    with pytest.raises(ValueError):
        solve(p, m, operator=element)
    with pytest.raises(ValueError):
        solve(p, m, elements=[0, 1])
    with pytest.raises(ValueError, match="budget"):
        solve(p, m, dt=1.0e-7, max_steps=100)
    with pytest.raises(ValueError):
        solve(p, m, method="noem", operator=element, elements=[1, 1])
    with pytest.raises(ValueError):
        solve(p, m, inputs=Inputs(np.zeros((12, 2))))
    with pytest.raises(ValueError):
        solve(
            Problem("1d_cfd"),
            make_mesh(((-1.0, 1.0),), 12),
            inputs=Inputs(np.zeros((13, 3))),
        )
    with pytest.raises(ValueError):
        solve(Problem("swe"), m)
    with pytest.raises(ValueError):
        solve(p, m, inputs=Inputs(np.array([[np.inf]])))


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_sorption_affine_steady_state(method: str, element: ElementOperator) -> None:
    # D u'(1)+u(1)=0 and u(0)=1. Storage has no effect on a steady state.
    p = Problem("diff_sorp", parameters={"diffusion": 0.2}, end=1.0)
    mesh = make_mesh(p.bounds, 16, kind="unstructured", seed=6)
    r = solve(
        p,
        mesh,
        method=method,
        frames=4,
        inputs=Inputs(1 - mesh.points / 1.2),
        operator=element if method == "noem" else None,
        elements=[0, 3, 8] if method == "noem" else None,
    )
    exact = 1 - r.mesh.points[r.mesh.cells, 0] / 1.2
    np.testing.assert_allclose(r.local("concentration"), exact, atol=2e-8, rtol=0.0)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_fitzhugh_nagumo_homogeneous_kinetics(
    method: str, element: ElementOperator
) -> None:
    from scipy.integrate import solve_ivp

    p = Problem("2d_reacdiff", profile="uniform", end=0.5)
    mesh = make_mesh(p.bounds, 5, kind="unstructured", seed=13)

    def rhs(t: float, y: list[float]) -> list[float]:
        u, v = y
        return [u - u**3 - v - p.parameters["k"], u - v]

    oracle = solve_ivp(
        rhs, (0, p.end), [0.2, 0.2], method="DOP853", rtol=1.0e-12, atol=1.0e-14
    )
    errors = []
    for dt in [0.025, 0.00625]:
        r = solve(
            p,
            mesh,
            method=method,
            dt=dt,
            frames=2,
            operator=element if method == "noem" else None,
        )
        errors.append(float(np.max(np.abs(r.values[-1] - oracle.y[:, -1]))))
    assert oracle.success and errors[1] < 3.0e-5 and errors[1] < 0.3 * errors[0]


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_incompressible_tracer_at_rest(method: str, element: ElementOperator) -> None:
    p = Problem("ns_incom", end=0.2)
    mesh = make_mesh(p.bounds, 5, kind="unstructured", seed=6)
    x, y = mesh.points.T
    zero = np.zeros(len(x))
    inputs = Inputs(
        np.column_stack((zero, zero, np.sin(x + y))), force=np.zeros_like(mesh.points)
    )
    r = solve(
        p,
        mesh,
        inputs=inputs,
        method=method,
        frames=2,
        operator=element if method == "noem" else None,
    )
    np.testing.assert_allclose(r.values[-1], r.values[0], rtol=0.0, atol=1.0e-9)


@pytest.mark.parametrize("family", ("1d_cfd", "2d_cfd", "3d_cfd"))
@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_moving_gas_preserves_uniform_velocity_and_pressure(
    family: str, method: str, element: ElementOperator
) -> None:
    p = Problem(family, end=0.005, parameters={"eta": 0.001, "zeta": 0.001})
    dim = p.equation.dimension
    mesh = make_mesh(p.bounds, (24, 5, 2)[dim - 1], kind="unstructured", seed=7)
    x = mesh.points[:, 0]
    state = np.full((len(x), dim + 2), 0.2)
    state[:, 0] = 1 + 0.1 * np.sin(2 * np.pi * x)
    state[:, -1] = 2.0
    r = solve(
        p,
        mesh,
        inputs=Inputs(state),
        method=method,
        frames=2,
        operator=element if method == "noem" else None,
        elements=np.arange(0, len(mesh.cells), 4) if method == "noem" else None,
    )
    np.testing.assert_allclose(r.values[-1, :, 1:-1], 0.2, rtol=0.0, atol=3e-9)
    np.testing.assert_allclose(r.values[-1, :, -1], 2.0, rtol=0.0, atol=3e-9)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("dimension", (1, 2))
def test_periodic_gas_wave_accuracy(
    method: str, kind: str, dimension: int, element: ElementOperator
) -> None:
    p = gas_wave(dimension)
    n = 32 if dimension == 1 else 12
    mesh = make_mesh(p.bounds, n, kind=kind, seed=19)
    cells = np.arange(0, len(mesh.cells), 4) if method == "noem" else None
    r = solve(
        p,
        mesh,
        inputs=wave_inputs(p, mesh),
        method=method,
        frames=2,
        operator=element if cells is not None else None,
        elements=cells,
    )
    assert gas_error(r) < (0.04 if dimension == 1 else 0.14)
    assert balance(r) < 1.0e-9
    assert r.diagnostics["limited_stages"] == 0


def test_cold_high_speed_contact_uses_conservative_positivity_bound() -> None:
    p = Problem("1d_cfd", end=0.003, parameters={"eta": 0.0, "zeta": 0.0})
    m = make_mesh(p.bounds, 16, kind="unstructured", seed=4)
    rng = np.random.default_rng(4)
    n = len(m.points)
    state = np.exp(
        np.column_stack(
            (
                rng.uniform(-2.5, 2.5, n),
                rng.uniform(-0.3, 0.3, n),
                rng.uniform(-3.0, 0.5, n),
            )
        )
    )
    state[:, 1] *= 20.0
    state[-1] = state[0]
    r = solve(p, m, inputs=Inputs(state), frames=2, dt=p.end)
    assert int(r.diagnostics["limited_stages"]) >= 1
    assert int(r.diagnostics["unfiltered_stages"]) >= 1
    assert r.field("pressure").min() > 0.0
    assert r.field("density").min() > 0.0
    assert balance(r) < 1.0e-9


@pytest.mark.parametrize("dg", (False, True))
def test_directional_density_weighted_viscosity_and_work(dg: bool) -> None:
    """Integrate the viscous weak form exactly against each coordinate."""
    p = Problem("2d_cfd", boundary="outflow", parameters={"eta": 0.07, "zeta": 0.03})
    inviscid = Problem("2d_cfd", boundary="outflow", parameters={"eta": 0, "zeta": 0})
    m = make_mesh(p.bounds, (5, 7), kind="unstructured", seed=130)
    space = Space(m, dg=dg)
    xy = m.points[m.cells.ravel()] if dg else m.points
    g = np.array([0.6, 1.9])
    gradient = np.array([[0.7, 0.4], [-0.3, 1.1]])
    offset = np.array([0.2, -0.5])
    state = np.column_stack((1 + xy @ g, xy @ gradient.T + offset, np.ones(len(xy))))
    q = conserved(p, state)
    viscous = Transport(p, space)
    rhs = viscous.residual(q, state) - Transport(inviscid, space).residual(q, state)
    directional = gradient * (0.07 + (0.03 + 0.07 / 3) * np.eye(2))
    mean_rho = 1.0 + g.mean()
    momentum = (offset + gradient.mean(axis=1)) * mean_rho + gradient @ g / 12
    np.testing.assert_allclose(rhs.sum(axis=0), 0, atol=2e-14)
    np.testing.assert_allclose(
        xy.T @ rhs[:, 1:-1], -mean_rho * directional.T, atol=2e-14
    )
    np.testing.assert_allclose(xy.T @ rhs[:, -1], -directional.T @ momentum, atol=2e-14)
    scaled = state * np.array([3.5, 1, 1, 3.5])
    assert viscous.step_limit(scaled) == pytest.approx(
        viscous.step_limit(state), rel=1e-13
    )


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_gas_units_leave_velocity_and_time_grid_unchanged(
    method: str, element: ElementOperator
) -> None:
    p = Problem("2d_cfd", end=0.01, parameters={"eta": 0.04, "zeta": 0.03})
    m = make_mesh(p.bounds, 5, kind="unstructured", seed=231)
    state = initial_fields(p, m).state
    assert state is not None
    scale = np.array([5.0, 1.0, 1.0, 5.0])

    def run(data: Inputs) -> Solution:
        return solve(
            p,
            m,
            inputs=data,
            method=method,
            frames=4,
            dt=0.001,
            operator=element if method == "noem" else None,
            elements=np.arange(0, len(m.cells), 4) if method == "noem" else None,
        )

    a = run(Inputs(state))
    b = run(Inputs(scale * state))
    assert a.diagnostics["steps"] == b.diagnostics["steps"]
    np.testing.assert_allclose(b.values, a.values * scale, rtol=3e-11, atol=3e-11)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_darcy_source_scaling(method: str, element: ElementOperator) -> None:
    p = Problem("darcy", seed=210)
    m = make_mesh(p.bounds, (5, 7), kind="unstructured")
    data = initial_fields(p, m)
    scaled = []
    for beta in (0.01, 1.0, 100.0):
        case = Problem("darcy", parameters={"beta": beta})
        r = solve(
            case,
            m,
            method=method,
            inputs=data,
            operator=element if method == "noem" else None,
        )
        scaled.append(r.field("pressure") / beta)
    np.testing.assert_allclose(scaled[0], scaled[1], rtol=1.0e-12, atol=1.0e-13)
    np.testing.assert_allclose(scaled[0], scaled[2], rtol=1.0e-12, atol=1.0e-13)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
@pytest.mark.parametrize("kind", MESHES)
def test_viscous_burgers_wave(kind: str, method: str, element: ElementOperator) -> None:
    problem = next(p for p in CASES if p.family == "burgers")
    coarse, fine = (relative(problem, kind, method, n, element)["u"] for n in (16, 64))
    assert fine < min(0.02, 0.3 * coarse)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
@pytest.mark.parametrize("kind", MESHES)
def test_tracer_hydrostatic_gradient(
    kind: str, method: str, element: ElementOperator
) -> None:
    # Constant tracer at rest. The entire body force is a pressure gradient.
    problem = Problem("ns_incom", parameters={"nu": 0.0}, end=0.2)
    mesh = make_mesh(problem.bounds, 12, kind=kind, seed=12)
    initial = Inputs(
        np.tile([0.0, 0.0, 0.75], (len(mesh.points), 1)),
        force=np.tile([1.0, -0.5], (len(mesh.points), 1)),
    )
    result = solve(
        problem,
        mesh,
        inputs=initial,
        method=method,
        frames=2,
        dt=problem.end,
        operator=element if method == "noem" else None,
    )
    assert np.max(np.abs(result.values[-1, :, :2])) < 2.0e-8
    np.testing.assert_allclose(result.field("tracer"), 0.75, atol=1.0e-9, rtol=0.0)
    exact = result.mesh.points @ np.array([0.75, -0.375])
    exact -= exact.mean()
    expected = exact[result.mesh.cells]
    error = result.local("pressure") - expected
    assert np.linalg.norm(error) < 0.04 * np.linalg.norm(expected)


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_wet_dam_break_and_mass(method: str, element: ElementOperator) -> None:
    errors = dam_break("unstructured", method, 15, element)
    assert errors["mass_drift"] < 1e-10
    assert errors["min_depth"] > 0.9 and errors["max_depth"] < 2.1
    assert errors["mean_absolute_height"] < 0.065
    assert errors["mean_absolute_vx"] < 0.06


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_smooth_periodic_waves(method: str, element: ElementOperator) -> None:
    water = next(p for p in CASES if p.family == "swe")
    wave = relative(water, "structured", method, 12, element)
    assert max(wave.values()) < 0.1
    flow = next(p for p in CASES if p.family == "ns_incom")
    vortex = relative(flow, "structured", method, 12, element)
    assert max(vortex["vx"], vortex["vy"]) < 0.16
    assert vortex["pressure"] < 0.45


@pytest.mark.parametrize("method", ("cg", "dg", "noem"))
def test_inviscid_tracer_range(method: str, element: ElementOperator) -> None:
    p = Problem("ns_incom", parameters={"nu": 0.0, "speed": 0.8}, seed=394)
    mesh = make_mesh(p.bounds, 10, seed=517)
    result = solve(
        p,
        mesh,
        method=method,
        operator=element if method == "noem" else None,
        elements=np.arange(0, len(mesh.cells), 4) if method == "noem" else None,
    )
    tracer = result.values[:, :, 2]
    assert tracer.min() >= tracer[0].min() - 1.0e-9
    assert tracer.max() <= tracer[0].max() + 1.0e-9
    assert float(result.diagnostics["weak_divergence"]) < 1.0e-7


def test_periodic_space_with_vanishing_edge_integrals() -> None:
    # Periodic folding cancels both P1 derivative matrices on this coarse grid.
    p = Problem("ns_incom", boundary="periodic", end=0.1)
    mesh = make_mesh(p.bounds, 2)
    result = solve(p, mesh)
    assert np.isfinite(result.values).all()
    assert float(result.diagnostics["weak_divergence"]) < 1e-10


def test_wave_filter_contraction_and_scaled_residual() -> None:
    from scipy import sparse

    fixed = np.array([], dtype=np.int64)
    diag = np.linspace(1.0, 2.0, 32)
    off = sparse.diags([np.ones(31), np.ones(31)], [-1, 1])
    rhs = np.random.default_rng(7017).normal(size=(32, 4))
    rhs *= np.array([0.0, 1.0e-12, 1.0, 1.0e8])
    for scale in (0.0, 0.04, 0.28):
        form = (sparse.diags(diag) + scale * off).tocsr()
        standard = Constrained(form, fixed)
        compressed = Constrained(form, fixed, wave_filter=True)
        assert (compressed.sweeps is not None) == (scale < 0.1)
        for values in (rhs, rhs[:, 2]):
            reference = standard(values)
            actual = compressed(values)
            norms = np.max(np.abs(values), axis=0)
            assert np.all(np.max(abs(actual - reference), axis=0) <= 1.0e-14 * norms)
            assert np.all(
                np.max(abs(form @ actual - values), axis=0) <= 1.0e-14 * norms
            )
        if scale == 0.04:
            compressed.sweeps = 0
            with pytest.raises(FloatingPointError, match="residual"):
                compressed(rhs)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", MESHES)
def test_sparse_volume_integrates_identical_viscous_work(kind: str, d: int) -> None:
    p = Problem(f"{d}d_cfd", parameters={"eta": 0.1, "zeta": 0.037})
    s = Space(make_mesh(p.bounds, (5, 4, 3)[:d], kind=kind), p.periodic)
    law = Transport(p, s)
    assert not law.large_volume
    rng = np.random.default_rng(422)
    density = np.exp(rng.normal(size=s.size))
    velocity = rng.normal(size=(s.size, d))
    original = np.zeros((s.size, d + 2))
    sparse = np.zeros_like(original)
    assert law.viscous is not None
    law.viscous.add(original, density, velocity)
    law.viscous._sparse_volume(sparse, density, velocity)
    np.testing.assert_allclose(sparse, original, rtol=1.0e-13, atol=2.0e-14)
    np.testing.assert_allclose(sparse.sum(axis=0), 0.0, atol=2.0e-14)


@pytest.mark.parametrize("method", ("cg", "noem"))
def test_large_tetrahedral_wave_filter(method: str, element: ElementOperator) -> None:
    p = Problem("3d_cfd", seed=7017, end=0.0003)
    mesh = make_mesh(p.bounds, 13)
    r = solve(
        p,
        mesh,
        method=method,
        frames=2,
        operator=element if method == "noem" else None,
        elements=[15, 21, 66] if method == "noem" else None,
    )
    assert r.diagnostics["iterative_forms"] == 1 and r.diagnostics["direct_forms"] == 0
    assert 0 < int(r.diagnostics["max_jacobi_sweeps"]) <= 20
    assert balance(r) < 1.0e-10


@pytest.mark.parametrize("index", range(1, 8))
def test_wave_resolved_sod_integrals(index: int) -> None:
    from scripts.check_shocks import reference

    p = Problem.from_filename(f"Sod{index}.hdf5")
    mesh = make_mesh(p.bounds, 17, kind="unstructured", seed=9)
    x, w, fields, residual = reference(p, mesh.points[:, 0])
    assert np.all(np.diff(x) > 0) and np.all(w > 0) and residual < 1.0e-12
    assert w.sum() == pytest.approx(2.0) and w @ (x**10) == pytest.approx(2 / 11)
    assert np.all(fields[:, [0, 2]] > 0.0)
    if index in (6, 7):
        u = 0.0 if index == 6 else 0.1
        assert np.all(fields[:, 1] == u) and np.all(fields[:, 2] == 1.0)
        np.testing.assert_array_equal(fields[:, 0], np.where(x < u * p.end, 1.4, 1.0))
        assert w[x < u * p.end].sum() == pytest.approx(1.0 + u * p.end, abs=1.0e-13)
    if index == 2:
        # The two rarefactions expand symmetrically into the middle.
        g = p.parameters["gamma"]
        sound = np.sqrt(g * 0.4)
        fraction = (sound - (g - 1)) / sound
        center = fields[abs(x) < 0.01]
        assert len(center)
        np.testing.assert_allclose(center[:, 1], 0.0, atol=2.0e-15)
        np.testing.assert_allclose(center[:, 0], fraction**3)
        np.testing.assert_allclose(center[:, 2], 0.4 * fraction**5)
    if index == 4:
        assert fields[:, 2].max() > max(fields[0, 2], fields[-1, 2])


def test_sod_check_distinguishes_zero_velocity_and_invalid_horizon() -> None:
    from dataclasses import replace

    from scripts.check_shocks import measure, reference

    p = Problem.from_filename("Sod6.hdf5")
    mesh = make_mesh(p.bounds, 16)
    values = measure(solve(p, mesh, method="cg"))
    assert values["fields"]["vx"]["relative_rms"] is None
    assert values["fields"]["vx"]["rms"] < 1.0e-10
    assert values["fields"]["pressure"]["rms"] < 1.0e-10
    with pytest.raises(ValueError, match="boundary"):
        reference(
            replace(Problem.from_filename("Sod1.hdf5"), end=2.0), mesh.points[:, 0]
        )
    with pytest.raises(ValueError, match="Sod"):
        reference(Problem("advection"), mesh.points[:, 0])


def test_oblique_vortex_reference_and_quadrature() -> None:
    from itertools import product
    from math import factorial

    from scripts.refinement import _tetra_rule, vortex

    # Check every monomial of total degree through five under normalized volume.
    phi, w = _tetra_rule()
    np.testing.assert_allclose(phi.sum(axis=1), 1.0)
    assert np.min(phi) > 0 and np.min(w) > 0
    for powers in product(range(6), repeat=3):
        if sum(powers) > 5:
            continue
        exact = 6 * np.prod([factorial(k) for k in powers]) / factorial(sum(powers) + 3)
        assert w @ np.prod(phi[:, :3] ** powers, axis=1) == pytest.approx(
            exact, abs=1.0e-14
        )
    p = Problem("3d_cfd", end=0.1, parameters={"eta": 0.0, "zeta": 0.0})
    t = 0.058
    x = np.random.default_rng(576).uniform(size=(100, 3))
    v = vortex(x, t)
    assert np.all(np.ptp(v, axis=0) > 0.25)
    for axis in np.eye(3):
        np.testing.assert_allclose(vortex(x + axis, t), v, atol=2.0e-14)

    def flux(y: Array, j: int) -> Array:
        state = vortex(y, t)
        q = conserved(p, state)
        f = q * state[:, j + 1, None]
        f[:, j + 1] += state[:, -1]
        f[:, -1] += state[:, -1] * state[:, j + 1]
        return f

    # Differentiate the independent analytic states and physical Euler fluxes.
    h = 1.0e-6
    residual = conserved(p, vortex(x, t + h)) - conserved(p, vortex(x, t - h))
    for j, d in enumerate(h * np.eye(3)):
        residual += flux(x + d, j) - flux(x - d, j)
    assert np.max(np.abs(residual / (2 * h))) < 1.0e-8


@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_shared_comparison_partition_preserves_each_trace(kind: str, d: int) -> None:
    from scientific_solvers.comparison import MatchedFields
    from scientific_solvers.numerical.condensation import element_mesh

    p = Problem(f"{d}d_cfd", end=0.1)
    m = make_mesh(p.bounds, 3, kind=kind, seed=61)
    ids = np.array([len(m.cells) - 1, 0, 1], dtype=np.int64)
    fine = element_mesh(m, ids)
    times = np.array([0.0, p.end])
    q = d + 1
    # Deliberate jumps, with a different value in every local corner.
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, m.cells.size, d + 2))
    dg = Solution(p, m, "dg", times, raw)

    def affine(x: Array) -> Array:
        return 2.0 + x @ np.arange(1, d + 1)

    cg = Solution(
        p,
        m,
        "cg",
        times,
        np.broadcast_to(affine(m.points)[None, :, None], (2, len(m.points), d + 2)),
    )
    enriched = Solution(
        p,
        fine,
        "noem",
        times,
        np.broadcast_to(
            affine(fine.points)[None, :, None], (2, len(fine.points), d + 2)
        ),
    )
    paired = MatchedFields([enriched, dg, cg], elements=ids.tolist())
    assert paired.mesh.fingerprint == fine.fingerprint
    trace = paired.local("vx", 1)
    np.testing.assert_allclose(trace["noem"], trace["cg"], atol=1.0e-14)
    np.testing.assert_allclose(
        trace["cg"], affine(fine.points[fine.cells]), atol=1.0e-14
    )
    coarse_values = raw[1, :, 1].reshape(-1, q)
    # Independent parent lookup via barycentric coordinates of the child center.
    for i, point in enumerate(fine.centers):
        diff = point - m.points[m.cells[:, 0]]
        w = np.einsum("ni,nji->nj", diff, m.gradients)
        w[:, 0] += 1.0
        parents = np.flatnonzero(np.min(w, axis=1) > 0.0)
        assert len(parents) == 1
        parent = int(parents[0])
        for node, corner in enumerate(fine.points[fine.cells[i]]):
            assert trace["dg"][i, node] == pytest.approx(
                dg.at(corner, cell=parent)[1], abs=2.0e-12
            )
    mass = (np.eye(q) + 1.0) / (q * (q + 1))
    exact = np.sqrt(
        np.einsum("ci,ij,cj,c->", coarse_values, mass, coarse_values, m.volumes)
    )
    assert paired.norm(trace["dg"]) == pytest.approx(exact, rel=1.0e-13)
    assert paired.norm(np.zeros_like(trace["dg"])) == 0
    with pytest.raises(ValueError, match="cell traces"):
        paired.norm(coarse_values)
    with pytest.raises(ValueError, match="region"):
        MatchedFields([dg, enriched], elements=ids[::-1])


def test_comparison_rejects_mismatched_cases() -> None:
    from dataclasses import replace

    from scientific_solvers.comparison import MatchedFields

    p = Problem("advection", end=0.125)
    m = make_mesh(p.bounds, 9)
    a = solve(p, m, method="cg", frames=3)
    b = solve(p, m, method="dg", frames=3)
    with pytest.raises(ValueError, match="distinct"):
        MatchedFields([a, a])
    with pytest.raises(ValueError, match="Only NOEM"):
        MatchedFields([a, b], elements=np.array([2]))
    with pytest.raises(ValueError, match="coarse mesh"):
        other = solve(
            p, make_mesh(p.bounds, 9, kind="unstructured"), method="dg", frames=3
        )
        MatchedFields([a, other])
    for trial in (
        replace(b, times=np.array([0.0, 0.07, p.end])),
        replace(b, problem=replace(p, seed=3)),
        replace(
            b, diagnostics={**b.diagnostics, "input_sample": 1, "input_sha256": "other"}
        ),
    ):
        with pytest.raises(ValueError, match="same problem"):
            MatchedFields([trial, a])
