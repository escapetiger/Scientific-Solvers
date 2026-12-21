"""An equation specifies the data. A formulation and degree specify the solve."""

from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import (
    ALL_EQUATIONS,
    BASIC_EQUATIONS,
    EQUATIONS,
    PDEBENCH_EQUATIONS,
    PRESETS,
    Inputs,
    Problem,
    Solution,
    formulations_for,
    make_mesh,
    method_groups,
    methods_for,
    solve,
)
from scientific_solvers.basics import (
    exact,
    has_reference,
    profile,
    references,
    velocity,
)
from scientific_solvers.comparison import (
    MatchedFields,
    compare_analytic,
    observed_order,
)
from scientific_solvers.discretizations import series_method, settings
from scientific_solvers.mesh import Array
from scientific_solvers.studies import (
    Record,
    canonical,
    catalog,
    configure,
    paired_study,
)


def test_equations_and_methods_do_not_encode_polynomial_order() -> None:
    assert len(BASIC_EQUATIONS) == 19 and len(EQUATIONS) == 11
    assert EQUATIONS is PDEBENCH_EQUATIONS and len(PRESETS) == 375
    assert not BASIC_EQUATIONS.keys() & PDEBENCH_EQUATIONS.keys()
    assert {v.family for v in PRESETS.values()} == set(EQUATIONS)
    for k in ALL_EQUATIONS:
        methods = methods_for(k)
        groups = method_groups(k)
        forms = formulations_for(k)
        assert tuple(groups) == methods
        assert all(g == variants[0] for g, variants in groups.items())
        assert len(set(forms)) == len(forms)
        assert set(forms).isdisjoint({"h1", "sipg", "upwind"})
        if "cg" in methods:
            assert "dg" in methods
            for name in ("cg", "dg"):
                assert settings(k, name)["degree"] == (2 if k in BASIC_EQUATIONS else 1)
                assert settings(k, name, degree=4)["degree"] == 4
        assert (("neural" in methods) and ("noem" in methods)) == (k in EQUATIONS)
    data = catalog(None)
    assert {eq["id"] for eq in data["basics"]} == set(BASIC_EQUATIONS)
    assert {eq["id"] for eq in data["equations"]} == set(EQUATIONS)
    assert len({eq["model"] for eq in data["basics"]}) == 8
    assert "fem_equations" not in data
    for eq in (*data["basics"], *data["equations"]):
        definition = ALL_EQUATIONS[eq["id"]]
        assert (
            eq["expression"] == definition.expression and "=" in definition.expression
        )
        assert eq["description"] == definition.description and definition.description
        for method, region in eq["fem"].items():
            assert region["family"] in {"H1", "L2", "NURBS", "CR", "ND", "RT"}
            assert data["fem_methods"][method]["requires_grid"] == (
                method.startswith("q_") or method == "iga"
            )


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("shape", ["sine", "gaussian", "waves", "uniform"])
def test_periodic_profiles(d: int, shape: str) -> None:
    limits = [(-float(i), float(i + 2)) for i in range(d)]
    speed = [-0.5, 0.3, 0.0][:d]
    v = dict(zip(("vx", "vy", "vz")[:d], speed, strict=True))
    p = Problem(
        f"advection_{d}d",
        profile=shape,
        bounds=limits,
        parameters={**v, "amplitude": 1.7, "phase": 0.0},
    )
    assert has_reference(p)
    points = np.random.default_rng(42).random((3, 4, d))
    np.testing.assert_array_equal(velocity(p), speed)
    a = exact(p, points + p.end * np.asarray(speed), p.end)
    assert a is not None
    np.testing.assert_allclose(a[..., 0], profile(p, points), atol=2e-15)
    np.testing.assert_allclose(
        profile(p, points + np.diff(limits).ravel()), a[..., 0], atol=1.0e-14
    )
    if shape == "sine":
        x = np.array(limits)[:, 0] + 0.25 * np.diff(limits).ravel()
        np.testing.assert_allclose(profile(p, x), 1.7)


@pytest.mark.parametrize(
    "method", ["cg", "dg", "supg", "central", "q_h1", "q_supg", "q_dg", "q_central"]
)
@pytest.mark.parametrize("d", [2, 3])
def test_multidimensional_transport_and_cell_ordering(method: str, d: int) -> None:
    p = Problem(
        f"advection_{d}d",
        profile="uniform",
        end=0.04,
        parameters={"amplitude": 2.25, "vx": -1.0},
    )
    m = make_mesh(p.bounds, [2, 3, 2][:d], kind="structured")
    result = solve(p, m, method=method, degree=2, frames=4, dt=0.005)
    assert result.native and int(result.diagnostics["steps"]) >= 8
    np.testing.assert_allclose(result.native.coefficients, 2.25, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.integral("u"), 2.25, atol=1e-12, rtol=0)
    e = compare_analytic(result)
    assert e and e["u"]["l2"] is not None and e["u"]["l2"] < 1e-12


@pytest.mark.numerical
@pytest.mark.parametrize("method", ["cg", "dg", "q_h1", "q_dg"])
def test_oblique_transport_error_decreases(method: str) -> None:
    p = Problem(
        "advection_2d",
        bounds=[(-1.0, 1.0), (1.0, 2.0)],
        parameters={"vx": -2.0, "vy": 1.0},
        end=0.1,
    )
    errors = []
    for n in (3, 6):
        m = make_mesh(p.bounds, n)
        result = solve(p, m, method=method, degree=3, frames=3)
        e = compare_analytic(result)
        assert e and e["u"]["l2"] is not None
        assert e["u"]["reference_l2"] is not None
        np.testing.assert_allclose(e["u"]["reference_l2"], np.sqrt(0.5), rtol=1e-10)
        errors.append(e["u"]["l2"])
        assert abs(result.integral("u") - result.integral("u", 0)) < 1e-12
    assert errors[1] < 0.16 * errors[0]


@pytest.mark.numerical
@pytest.mark.parametrize("degree", range(1, 7))
def test_time_accuracy_tracks_spatial_order(degree: int) -> None:
    p = Problem("advection_1d")
    errors = []
    for n in (8, 16):
        m = make_mesh(p.bounds, n)
        s = solve(p, m, method="dg", degree=degree, frames=3)
        e = compare_analytic(s)
        assert e and e["u"]["l2"] is not None
        errors.append(e["u"]["l2"])
    assert np.log2(errors[0] / errors[1]) > degree + 0.8


@pytest.mark.parametrize("method", ["cg", "dg", "central", "supg"])
@pytest.mark.parametrize("speed", [-1.0, 1.25])
def test_open_transport_characteristics(method: str, speed: float) -> None:
    p = Problem("advection", boundary="outflow", parameters={"beta": speed}, end=0.2)
    m = make_mesh(p.bounds, 18, kind="unstructured")
    data = Inputs(1.0 + 2.0 * m.points)
    s = solve(p, m, inputs=data, method=method, degree=3, frames=3, integrator="taylor")
    # The upstream end contributes its initial value, the other end is open.
    x = np.array([0.05, 0.5, 0.95])
    ref = 1.0 + 2.0 * np.clip(x - p.end * speed, 0.0, 1.0)
    np.testing.assert_allclose(
        [s.at([float(a)])[0] for a in x], ref, rtol=0, atol=0.008
    )


@pytest.mark.parametrize("method", ["cg", "dg"])
def test_same_kernel_with_source_appropriate_inputs(method: str) -> None:
    m = make_mesh(((0.0, 1.0),), 8)
    basic = Problem("advection_1d", parameters={"phase": 0.0})
    bench = Problem("advection", end=basic.end, profile="sine")
    a = solve(basic, m, method=method, degree=4, frames=3)
    b = solve(bench, m, method=method, degree=4, frames=3)
    assert a.native and b.native and compare_analytic(b) is None
    np.testing.assert_allclose(a.values[0], b.values[0], atol=1e-13)
    x = 1 / 32
    np.testing.assert_allclose(a.at([x], frame=0), [np.sin(2 * np.pi * x)], atol=1e-14)
    np.testing.assert_allclose(
        b.at([x], frame=0), [0.25 * np.sin(np.pi / 4)], atol=1e-14
    )
    with pytest.raises(ValueError, match="analytic"):
        solve(basic, m, method=method, inputs=Inputs(m.points))
    with pytest.raises(ValueError, match="endpoint"):
        solve(bench, m, method=method, inputs=Inputs(m.points))
    with pytest.raises(ValueError, match="steps"):
        solve(basic, m, method=method, degree=3, max_steps=2)


@pytest.mark.parametrize(
    ("name", "alias", "method"),
    [
        ("poisson_2d", "sipg", "dg"),
        ("poisson_2d", "h1", "cg"),
        ("advection", "upwind", "dg"),
        ("advection", "h1", "cg"),
    ],
)
def test_read_previous_formulations(
    name: str, alias: str, method: str, tmp_path: Path
) -> None:
    p = Problem(name)
    m = make_mesh(p.bounds, 4)
    previous = solve(p, m, method=alias)
    options = settings(name, alias)
    current = solve(
        p, m, method=method, degree=2, integrator="midpoint" if p.end else None
    )
    assert options["degree"] == 2
    previous.save(tmp_path / "a.npz")
    old = Solution.load(tmp_path / "a.npz")
    assert old.method == alias and current.method == method
    assert old.native and current.native
    np.testing.assert_array_equal(old.native.coefficients, current.native.coefficients)


def test_repeated_methods_keep_numerical_ids_and_distinct_plot_labels() -> None:
    p = Problem("poisson_1d")
    m = make_mesh(p.bounds, 5)
    results = [solve(p, m, method="dg", degree=k) for k in [1, 3]]
    f = MatchedFields(results)
    assert f.names == ("dg@1", "dg@3")
    norms, distances = f.metrics("u")
    assert tuple(norms) == f.names and distances["dg@3"]["dg@1"] > 0
    assert list(f.probe_samples("u", -1)) == ["dg@3"]
    with pytest.raises(ValueError, match="labels"):
        MatchedFields(results, names=["dg@2", "dg@3"])
    with pytest.raises(ValueError, match="distinct"):
        MatchedFields([results[0]] * 2)
    assert series_method("cg@12") == ("cg", 12)


@pytest.mark.parametrize(
    "bad", ["dg@03", "dg@-2", "dg@1@1", "cg@2048", "dg@", "neural@1", "dg@０", "cg@0"]
)
def test_invalid_degree_label(bad: str) -> None:
    with pytest.raises(ValueError):
        series_method(bad)


def test_convergence_configuration() -> None:
    request: Record = {
        "problem": {"family": "advection_2d"},
        "methods": ["dg@2", "dg@4"],
        "mesh": {"kind": "unstructured", "resolution": [3, 4], "seed": 13},
        "convergence": 3,
    }
    study = configure(request)
    assert len(study.cases) == 3 and len(study.levels) == 3
    assert study.cases[0] == study.cases[-1] and study.fem["dg@4"]["degree"] == 4
    for i, m in enumerate(study.levels):
        assert study.at_level(i).mesh is m and len(m.cells) == 24 * 4**i
        assert 0 < m.diameter < (study.levels[i - 1].diameter if i else 1)
    assert configure(canonical(request, study)).fem == study.fem


@pytest.mark.parametrize(
    "extra",
    [
        {"methods": ["cg", "h1"]},
        {"methods": ["dg@2", "dg"]},
        {"methods": ["cg@1", "cg@2"], "fem": {"cg@2": {"degree": 3}}},
        {"method": "dg@2"},
        {"convergence": 1},
        {"convergence": 5},
        {"convergence": True},
        {"sweep": {"parameter": "source", "values": [1, 2]}},
        {"adapt": {"levels": 1, "fraction": 0.25}},
        {"mesh": {"points": [[0], [0.5], [1]], "cells": [[0, 1], [1, 2]]}},
        {"problem": {"family": "poisson_1d", "profile": "gaussian"}},
        {"problem": {"family": "advection"}},
        {"problem": {"family": "wave_1d", "parameters": {"source": 1}}},
        {
            "problem": {"family": "poisson_3d"},
            "mesh": {"resolution": 6},
            "convergence": 4,
        },
        {"method": "dg", "fem": {"dg": {"degree": 33}}},
    ],
)
def test_invalid_study(extra: Record) -> None:
    with pytest.raises(ValueError):
        configure({"problem": {"family": "poisson_1d"}, "convergence": 2, **extra})


def test_empirical_orders() -> None:
    assert observed_order(3.0, 1.0, 1.0, 1 / 27) == pytest.approx(3.0)
    assert observed_order(1.0, 0.5, 1.0, 2.0) == pytest.approx(-1)
    assert observed_order(1.0, 1.1, 1.0, 2.0) is None
    assert observed_order(1.0, 0.5, 1.0, 0.0) is None
    assert observed_order(1.0, 0.5, 1e-14, 1e-15, scale=1.0) is None
    with pytest.raises(ValueError):
        observed_order(1.0, 0.5, -1.0, 0.0)


@pytest.mark.parametrize(
    "basic,application",
    [("poisson_2d", "darcy"), ("advection_1d", "advection"), ("burgers_1d", "burgers")],
)
def test_pair_preserves_discretization_and_isolates_data(
    basic: str, application: str
) -> None:
    from copy import deepcopy

    plan: Record = {
        "problem": {"family": basic, "seed": 37},
        "methods": ["cg@1", "cg@2", "dg"],
        "fem": {"dg": {"degree": 3}},
        "mesh": {
            "kind": "unstructured",
            "resolution": [4] * BASIC_EQUATIONS[basic].dimension,
            "seed": 77,
        },
        "convergence": 2,
    }
    if BASIC_EQUATIONS[basic].end:
        plan.update(dt=0.01, frames=4)
    previous = deepcopy(plan)
    normalized = canonical(plan, configure(plan))
    for target in [
        None,
        next(v.filename for v in PRESETS.values() if v.family == application),
    ]:
        paired = paired_study(plan, preset=target)
        assert paired["problem"] == Problem(application, preset=target).to_dict()
        for key in ["fem", "methods", "mesh", "frames", "dt"]:
            assert paired.get(key) == normalized.get(key)
        assert not paired.keys() & {
            "sample",
            "project_input",
            "sweep",
            "convergence",
            "adapt",
            "elements",
        }
        restored = paired_study(paired)
        assert restored["problem"] == Problem(basic).to_dict()
        assert restored["fem"] == paired["fem"]
        paired["mesh"]["resolution"][0] = 100
        assert plan == previous
    assert set(formulations_for(basic)) == set(formulations_for(application)) - {
        "neural",
        "noem",
    }


def test_paired_study_fails_closed() -> None:
    with pytest.raises(ValueError, match="no paired model"):
        paired_study({"problem": {"family": "maxwell_2d"}})
    with pytest.raises(ValueError, match="only finite element"):
        paired_study({"problem": {"family": "advection"}, "methods": ["noem", "cg"]})
    with pytest.raises(ValueError, match="published preset"):
        paired_study({"problem": {"family": "burgers_1d"}}, preset="not-a-benchmark")
    with pytest.raises(ValueError, match="generated grid"):
        paired_study(
            {
                "problem": {"family": "poisson_2d"},
                "mesh": {
                    "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                    "cells": [[0, 1, 2], [0, 2, 3]],
                },
            }
        )


def test_degree_study_keeps_the_custom_mesh_and_solver_parameters() -> None:
    p = Problem("poisson_2d")
    m = make_mesh(p.bounds, 4, kind="unstructured", seed=9)
    request: Record = {
        "problem": {"family": p.family},
        "mesh": {"points": m.points.tolist(), "cells": m.cells.tolist()},
        "methods": ["cg", "dg"],
        "convergence": {"degrees": [1, 2, 4, 6]},
        "fem": {"dg": {"penalty": 6.5}, "cg": {"assembly": "partial"}},
    }
    study = configure(request)
    assert not study.levels and len(study.cases) == len(study.degrees) == 4
    for i, degree in enumerate(study.degrees):
        current = study.at_level(i)
        assert current.mesh is study.mesh and current.mesh.fingerprint == m.fingerprint
        assert current.fem["cg"] == {
            "degree": degree,
            "solver": "cg",
            "assembly": "partial",
        }
        assert current.fem["dg"] == {
            "degree": degree,
            "solver": "direct",
            "penalty": 6.5,
        }
    assert study.fem["cg"]["degree"] == 1
    assert configure(canonical(request, study)).degrees == study.degrees
    with pytest.raises(ValueError, match="generated grid"):
        paired_study(request)
    del request["mesh"]
    applied = paired_study(request)
    assert applied["problem"]["family"] == "darcy"
    assert applied["fem"] == study.at_level(-1).fem
    assert "convergence" not in applied


@pytest.mark.parametrize(
    "plan",
    [
        {"method": "cg", "convergence": {"degrees": [1]}},
        {"method": "cg", "convergence": {"degrees": [0, 1]}},
        {"method": "cg", "convergence": {"degrees": [1, 1, 2]}},
        {"method": "cg", "convergence": {"degrees": [3, 2, 1]}},
        {"method": "cg", "convergence": {"degrees": [1, 2, 33]}},
        {"method": "cg", "convergence": {"degrees": [1, True]}},
        {"method": "cg", "convergence": {"degrees": list(range(1, 10))}},
        {"method": "cg", "convergence": {"degrees": "1, 2, 3"}},
        {"method": "dg", "convergence": {"levels": [1, 2]}},
        {"method": "dg", "convergence": {"degrees": [1, 2], "levels": 2}},
        {"methods": ["cg@1", "cg@2"]},
        {"methods": ["h1", "cg"]},
        {"method": "cg", "fem": {"cg": {"degree": True}}},
        {"method": "dg", "fem": {"dg": {"degree": 2}}},
        {"method": "dg", "sweep": {"parameter": "vx", "values": [1, 2]}},
        {"problem": {"family": "poisson_1d"}, "adapt": {"levels": 1}},
        {"problem": {"family": "advection"}},
        {"problem": {"family": "poisson_2d"}, "method": "cr"},
    ],
)
def test_degree_study_checks_every_degree_before_running(plan: Record) -> None:
    with pytest.raises(ValueError):
        configure(
            {
                "problem": {"family": "advection_1d"},
                "convergence": {"degrees": [1, 2]},
                **plan,
            }
        )


@pytest.mark.parametrize("method", ["central", "supg"])
def test_shared_transport_defaults_and_previous_setup_integration(method: str) -> None:
    for name in ("advection_1d", "advection"):
        assert settings(name, method)["integrator"] == "taylor"
    setup = {
        "problem": {"family": "advection"},
        "method": method,
        "fem": {method: {"degree": 3}},
    }
    study = configure(setup)
    assert study.fem[method]["integrator"] == "taylor"
    exported = canonical(setup, study)
    assert configure(exported).fem == study.fem
    del exported["fem"][method]["integrator"]
    assert configure(exported).fem[method]["integrator"] == "midpoint"


@pytest.mark.numerical
@pytest.mark.parametrize(
    ("family", "shape"),
    [(name, mode) for name in BASIC_EQUATIONS for mode in references(name)],
)
def test_exact_field_satisfies_equation_and_traces(family: str, shape: str) -> None:
    """Differentiate reference values directly, independently of FE operators."""
    d = BASIC_EQUATIONS[family].dimension
    bounds = [(-1.25, 0.75), (0.25, 1.75), (-0.5, 2.5)][:d]
    params = {
        key: (1.3 + i * 0.07) * value
        for i, (key, value) in enumerate(Problem(family).parameters.items())
    }
    if "boundary_value" in params:
        params["boundary_value"] = -0.75
    if "phase" in params:
        params["phase"] = -0.45
    p = Problem(family, bounds=bounds, profile=shape, parameters=params)
    lo, hi = np.array(bounds).T
    x = lo + np.random.default_rng(358).uniform(0.11, 0.89, (7, d)) * (hi - lo)
    t = p.end * 0.23

    def value(points: Array, time: float = t) -> Array:
        u = exact(p, points, time)
        assert u is not None
        return u

    u = value(x)
    for axis in range(d):
        left, right = x.copy(), x.copy()
        left[:, axis], right[:, axis] = bounds[axis]
        if p.periodic:
            np.testing.assert_allclose(value(left), value(right), atol=1e-13)
            continue
        for field in (value(left), value(right)):
            if p.model == "maxwell":
                field = np.delete(field, axis, axis=-1)
            if p.model == "grad_div":
                field = field[:, axis]
            np.testing.assert_allclose(
                field, params.get("boundary_value", 0.0), atol=1e-13
            )

    h = 5e-5
    e = np.eye(d) * h
    laplace = np.sum([value(x + r) - 2 * u + value(x - r) for r in e], axis=0) / h**2
    source = profile(p, x)
    a = p.parameters
    if p.end:
        np.testing.assert_allclose(value(x, 0.0)[:, 0], source, atol=1e-13)
        dt = (value(x, t + h) - value(x, t - h)) / (2 * h)
        if p.model == "heat":
            residual = dt - a["conductivity"] * laplace
        elif p.model == "wave":
            np.testing.assert_allclose(value(x, 0.0)[:, 1], 0.0, atol=1e-13)
            np.testing.assert_allclose(dt[:, 0], u[:, 1], atol=2e-6)
            residual = dt[:, 1] - a["speed"] ** 2 * laplace[:, 0]
        else:
            grad = np.column_stack([(value(x + r) - value(x - r)) / (2 * h) for r in e])
            if p.model == "burgers":
                residual = dt + u * grad - a["nu"] * laplace
            else:
                speed = [a["v" + key] for key in "xyz"[:d]]
                residual = dt[:, 0] + grad @ speed
    elif p.model == "poisson":
        residual = -a["conductivity"] * laplace[:, 0] - source
    else:
        grad_div = np.zeros_like(u)
        for i, ei in enumerate(e):
            for j, ej in enumerate(e):
                mixed = (
                    value(x + ei + ej)
                    - value(x + ei - ej)
                    - value(x - ei + ej)
                    + value(x - ei - ej)
                ) / (4 * h**2)
                grad_div[:, i] += mixed[:, j]
        if p.model == "elasticity":
            mu = a["shear_modulus"]
            residual = -mu * laplace - (a["lame_lambda"] + mu) * grad_div - source
        elif p.model == "maxwell":
            residual = (
                a["curl_weight"] * (grad_div - laplace) + a["mass_weight"] * u - source
            )
        else:
            residual = -a["div_weight"] * grad_div + a["mass_weight"] * u - source
    np.testing.assert_allclose(residual, 0.0, atol=8e-6)


def test_fem_example_uses_current_comparison_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.finite_elements import compare_methods

    compare_methods(make_mesh([(0.0, 1.0)] * 2, 3, kind="unstructured", seed=3))
    rows = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in rows] == ["cg", "dg", "mixed", "dpg"]
    assert all("L2 gap from cg" in row for row in rows)
    assert float(rows[0].split()[5]) == 0
    assert all(float(row.split()[-1]) > 0 for row in rows)
