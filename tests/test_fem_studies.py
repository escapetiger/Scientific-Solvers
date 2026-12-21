"""Native and sampled fields, solver settings, transport and matched metrics."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import (
    BASIC_EQUATIONS,
    FEM_METHODS,
    MESHES,
    Problem,
    Solution,
    fem,
    fit_element,
    formulations_for,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import (
    MatchedFields,
    compare,
    compare_analytic,
    compare_frame,
    compare_grid,
)
from scientific_solvers.discretizations import series_method
from scientific_solvers.pdebench import Frame
from scientific_solvers.studies import (
    Record,
    canonical,
    configure,
    prepare_mesh,
)


@pytest.mark.parametrize("pde", list(BASIC_EQUATIONS) + ["advection", "darcy"])
@pytest.mark.parametrize("kind", MESHES)
def test_native_study_archive(pde: str, kind: str, tmp_path: Path) -> None:
    p = Problem(pde)
    mesh = make_mesh(p.bounds, 2 if len(p.bounds) == 3 else 3, kind=kind)
    for method in formulations_for(pde):
        if method not in FEM_METHODS:
            continue
        if (method == "iga" or method.startswith("q_")) and kind == "unstructured":
            with pytest.raises(ValueError, match="structured"):
                solve(p, mesh, method=method)
            continue
        s = solve(p, mesh, method=method, frames=3)
        assert s.native is not None
        r = tmp_path / "field.npz"
        s.save(r)
        u = Solution.load(r)
        assert u.native is not None and u.method == method
        assert u.metadata() == s.metadata()
        assert s.native.arrays().keys() == u.native.arrays().keys()
        for k, a in s.native.arrays().items():
            np.testing.assert_array_equal(u.native.arrays()[k], a)
        center = mesh.centers[0]
        np.testing.assert_allclose(
            s.at(center), u.finite_element().at(center), atol=1.0e-13
        )
        refined, v, rho = u.visualization()
        assert len(refined.cells) == len(mesh.cells) * rho**mesh.dimension
        assert np.all(np.isfinite(v)) and len(v) == len(u.times)
        if u.broken:
            f = mesh.faces
            shared = f.right >= 0
            if isinstance(u.native.space, fem.TensorSpace):
                boxes = u.native.space.cell_boxes
                shared &= boxes[f.left] != boxes[f.right]
                # Internal rendering diagonals carry only one trace.
                x = u.native.space.lower[0] + u.native.space.lengths[0] / 2
                np.testing.assert_allclose(u.at(x), s.at(x, cell=0), atol=1e-12)
            j = int(np.flatnonzero(shared)[0])
            nodes = mesh.cells[mesh.faces.left[j], mesh.faces.left_nodes[j]]
            with pytest.raises(ValueError, match="trace"):
                u.at(mesh.points[nodes].mean(axis=0))
        assert not u.native.coefficients.flags.writeable


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("method", ("h1", "upwind", "central", "supg"))
def test_constant_transport(d: int, method: str) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    s = fem.Space(
        m, "H1" if method in ("supg", "h1") else "L2", 1, periodic=tuple(range(d))
    )
    u = fem.interpolate(s, 2.4)
    h = fem.transport(u, np.ones(d), end=0.2, dt=0.01, frames=4, method=method)
    assert h.steps % 3 == 0 and 0.2 / h.steps <= 0.01
    np.testing.assert_allclose(h.coefficients, 2.4, atol=2.0e-12)
    np.testing.assert_allclose(u.integral(), h.field().integral(), atol=1.0e-12)


@pytest.mark.parametrize("method", ("h1", "upwind", "central", "supg"))
def test_transport_accuracy_and_step_limit(method: str) -> None:
    p = Problem("advection", profile="sine", end=0.5)
    errors = []
    for n in (12, 24, 48):
        m = make_mesh(p.bounds, n)
        result = solve(p, m, method=method, degree=2, frames=6)
        field = result.finite_element()
        errors.append(field.l2_error(lambda x: -np.sin(2 * np.pi * x)))
        assert abs(result.integral("u") - result.integral("u", 0)) < 1.0e-12
        with pytest.raises(ValueError, match="steps"):
            solve(p, m, method=method, dt=1.0e-5, max_steps=10)
    assert errors[2] < errors[1] < errors[0] and errors[-1] < 0.002
    open_line = Problem("advection", boundary="outflow", profile="uniform")
    constant = solve(open_line, m, method=method, frames=3)
    np.testing.assert_allclose(constant.values, constant.values[0, 0, 0], atol=1e-12)


def test_native_probe_metrics_and_grid(tmp_path: Path) -> None:
    p = Problem("poisson_1d", profile="uniform")
    m = make_mesh(p.bounds, 2)
    a = solve(p, m, method="h1", degree=2)
    b = solve(p, m, method="iga", degree=2)
    c = solve(p, m, method="sipg", degree=2)
    point = 0.33
    np.testing.assert_allclose(a.at([point]), [point * (1 - point) * 0.5], atol=1e-14)
    np.testing.assert_allclose(a.integral("u"), 1 / 12, atol=1.0e-14)
    x = np.linspace(0, 1, 65)
    exact = x * (1 - x) / 2
    observed = Frame(p.family, 0, 0, 1, 0.0, (x,), {"u": exact})
    for s in (a, b, c):
        np.testing.assert_allclose(s.on_grid([x])[:, 0], exact, atol=1.0e-13)
        assert float(compare_grid(s, observed)["u"]["rmse"] or 0.0) < 1.0e-13
        assert float(compare_frame(s, observed)["u"]["l2"] or 0.0) > 1.0e-3
    group = MatchedFields([a, b, c])
    norms, distances = group.metrics("u")
    for k in norms:
        np.testing.assert_allclose(norms[k], np.sqrt(1 / 120), atol=1.0e-13)
        assert distances["h1"][k] < 1.0e-13
    # The plotted P1 interpolant has a different norm.
    assert abs(group.norm(group.local("u")["h1"]) - norms["h1"]) > 1.0e-8
    archive = tmp_path / "bad.npz"
    a.save(archive)
    with np.load(archive, allow_pickle=False) as data:
        contents = {k: data[k] for k in data.files}
    contents["values"][0, 0, 0] = 1.0
    np.savez(archive, **contents)
    with pytest.raises(ValueError, match="disagree"):
        Solution.load(archive)


def test_comparison_with_noem_refinement() -> None:
    p = Problem("darcy")
    m = make_mesh(p.bounds, 3, kind="unstructured")
    elements = np.arange(0, len(m.cells), 3)
    noem = solve(p, m, method="noem", operator=fit_element(), elements=elements)
    h = solve(p, m, method="h1", degree=3)
    r = solve(p, m, method="mixed", degree=2)
    dg = solve(p, m, method="dg")
    matched = MatchedFields([h, dg, r, noem], elements=elements)
    names = matched.local("pressure")
    for j in np.linspace(0, len(matched.mesh.cells) - 1, 12, dtype=int):
        for result in (h, r, dg, noem):
            corners = matched.mesh.points[matched.mesh.cells[j]]
            # Select the unique original cell at the center, then choose its side at vertices.
            mid = corners.mean(axis=0)
            delta = mid - result.mesh.points[result.mesh.cells[:, 0]]
            bary = np.einsum("ni,nji->nj", delta, result.mesh.gradients)
            bary[:, 0] += 1.0
            cell = int(np.argmax(np.min(bary, axis=1)))
            samples = [result.at(v, cell=cell)[0] for v in corners]
            np.testing.assert_allclose(names[result.method][j], samples, atol=2.0e-13)
    norms, gaps = matched.metrics("pressure")
    np.testing.assert_allclose(norms["h1"], h.finite_element().l2_error(), atol=2.0e-13)
    gap = compare(h, r)["pressure"]["l2"]
    assert gap is not None
    np.testing.assert_allclose(gaps["h1"]["mixed"], gap, atol=2.0e-13)
    # Independent quadrature and physical point location on the NOEM partition.
    b, w = fem.quadrature(2, 9)
    squared = 0.0
    for i, cell_ids in enumerate(noem.mesh.cells):
        q = b @ noem.mesh.points[cell_ids]
        diff = np.array([h.at(z)[0] - noem.at(z, cell=i)[0] for z in q])
        squared += float(noem.mesh.volumes[i] * (w @ diff**2))
    np.testing.assert_allclose(gaps["h1"]["noem"], np.sqrt(squared), atol=1.0e-13)


@pytest.mark.parametrize(
    "change",
    [
        {"method": "neural"},
        {"method": "cg@2"},
        {"methods": ["dg", "dg@2"]},
        {"method": "nd"},
        {"method": "h1", "fem": {"h1": {"degree": True}}},
        {"method": "h1", "fem": {"h1": {"degree": 500}}},
        {"method": "h1", "fem": {"h1": {"penalty": 4}}},
        {"method": "mixed", "fem": {"mixed": {"solver": "cg"}}},
        {"method": "iga", "mesh": {"kind": "unstructured"}},
        {"method": "q_h1", "mesh": {"kind": "unstructured"}},
        {"method": "q_mixed", "fem": {"q_mixed": {"solver": "cg"}}},
        {"method": "dpg", "fem": {"dpg": {"enrichment": 35}}},
        {"method": "dpg", "mesh": {"resolution": 155}},
        {"method": "h1", "fem": {"mixed": {"degree": 1}}},
        {"method": "h1", "fem": {"h1": {"other": 3}}},
    ],
)
def test_bad_fem_options(change: Record) -> None:
    with pytest.raises(ValueError):
        configure({"problem": {"family": "poisson_2d"}, **change})


def test_per_method_settings() -> None:
    setup: Record = {
        "problem": {"family": "poisson_2d"},
        "methods": ["mixed", "hdg", "dpg", "condensed"],
        "fem": {
            "mixed": {"degree": 2},
            "hdg": {"penalty": 7.0},
            "dpg": {"enrichment": 2},
        },
    }
    study = configure(setup)
    assert study.fem["mixed"]["degree"] == 2
    assert study.fem["condensed"]["degree"] == 3
    assert study.fem["dpg"]["enrichment"] == 2
    assert study.fem["hdg"]["penalty"] == 7.0
    assert configure(canonical(setup, study)).fem == study.fem


@pytest.mark.parametrize(
    "change",
    [
        "degree",
        "huge",
        "missing",
        "extra",
        "flux",
        "family",
        "times",
        "history",
        "method",
        "trace",
        "cells",
        "fields",
        "problem",
        "params",
        "kind",
    ],
)
def test_corrupt_native_archive(tmp_path: Path, change: str) -> None:
    p = Problem("poisson_2d")
    m = make_mesh(p.bounds, 2)
    s = solve(p, m, method="hybrid", degree=2)
    archive = tmp_path / "test.npz"
    s.save(archive)
    with np.load(archive, allow_pickle=False) as data:
        record = {k: data[k] for k in data.files}
    info = json.loads(str(record["metadata"]))
    if change == "degree":
        info["diagnostics"]["degree"] = 1.0
    elif change == "huge":
        info["diagnostics"]["degree"] = 10**10
    elif change == "missing":
        del record["coefficients"]
    elif change == "extra":
        record["indicators"] = np.ones(len(m.cells))
    elif change == "flux":
        record["flux"] = record["flux"][:-1]
    elif change == "family":
        info["problem"]["family"] = "heat_2d"
    elif change == "times":
        record["times"] = np.zeros(2)
    elif change == "history":
        record["coefficients"] = record["coefficients"].ravel()
    elif change == "method":
        info["method"] = "upwind"
    elif change == "trace":
        del record["trace"]
    elif change == "cells":
        del record["cells"]
    elif change == "fields":
        info["fields"] = ["pressure"]
    elif change == "problem":
        del info["problem"]
    elif change == "params":
        info["problem"]["unknown"] = {}
    elif change == "kind":
        del info["kind"]
    record["metadata"] = np.array(json.dumps(info))
    np.savez(archive, **record)
    with pytest.raises(ValueError):
        Solution.load(archive)


def test_native_space_mismatch() -> None:
    p = Problem("poisson_2d")
    m = make_mesh(p.bounds, 2)
    other = make_mesh(p.bounds, 2, kind="unstructured")
    s = solve(p, m, method="hybrid", degree=2)
    assert s.native is not None
    with pytest.raises(ValueError, match="mesh"):
        replace(s, mesh=other)
    with pytest.raises(ValueError, match="auxiliary"):
        replace(s, native=replace(s.native, flux=None))
    v = fem.Space(other, "RT", 2)
    flux = fem.Field(v, np.zeros(v.ndofs))
    with pytest.raises(ValueError, match="flux"):
        replace(s, native=replace(s.native, flux=flux))
    t = fem.TraceSpace(m, 2)
    trace = fem.TraceField(t, np.zeros(t.ndofs))
    with pytest.raises(ValueError, match="trace"):
        replace(s, native=replace(s.native, trace=trace))
    spline = solve(p, m, method="iga", degree=2)
    assert spline.native is not None
    with pytest.raises(ValueError, match="identity"):
        replace(spline, mesh=other)


@pytest.mark.parametrize("family", list(BASIC_EQUATIONS))
def test_reference_modes(family: str) -> None:
    problem = Problem(family)
    d = len(problem.bounds)
    bounds = [(1.0, 2.0 + i * 0.15) for i in range(d)]
    problem = Problem(family, bounds=bounds)
    values = []
    for n in (2, 4):
        m = make_mesh(bounds, n)
        result = solve(problem, m, frames=4)
        metrics = compare_analytic(result)
        assert metrics and set(metrics) == set(result.fields)
        values.append(sum(float(v["l2"] or 0.0) ** 2 for v in metrics.values()))
    assert 0 < values[1] < values[0]
    assert metrics
    if family.startswith("poisson_"):
        expected = np.sqrt(np.prod([0.5 * (hi - lo) for lo, hi in bounds])) / sum(
            (np.pi / (hi - lo)) ** 2 for lo, hi in bounds
        )
        np.testing.assert_allclose(
            metrics["u"]["reference_l2"] or -1.0, expected, rtol=1.0e-10
        )


def test_reference_boundaries_and_zero_norm() -> None:
    p = Problem(
        "poisson_1d",
        profile="uniform",
        bounds=[(-1.0, 2.0)],
        parameters={"conductivity": 2.5, "source": 0.5, "boundary_value": -1.0},
    )
    m = make_mesh(p.bounds, 4)
    for method in ("h1", "sipg", "hdg", "dpg", "iga"):
        obs = compare_analytic(solve(p, m, method=method, degree=2))
        assert obs is not None
        assert float(obs["u"]["l2"] or 0) < 1.0e-11
    m = make_mesh([(0.0, 1.0)], 8)
    p = Problem("wave_1d", profile="second_mode", end=0.25)
    result = solve(p, m, frames=3)
    at_start = compare_analytic(result, frame=0)
    assert at_start and at_start["velocity"]["relative_l2"] is None
    final = compare_analytic(result)
    assert final and final["u"]["relative_l2"] is None
    np.testing.assert_allclose(
        final["velocity"]["reference_l2"] or -1.0, np.sqrt(2) * np.pi, rtol=1.0e-12
    )
    for q in (
        Problem("advection"),
        Problem("poisson_1d", profile="gaussian"),
        Problem("heat_1d", parameters={"source": 1.0}),
        Problem("wave_1d", profile="gaussian"),
    ):
        assert compare_analytic(solve(q, m, method="h1", frames=3)) is None


@pytest.mark.parametrize(
    ("name", "methods", "frames"),
    [
        ("poisson-comparison", 4, 1),
        ("poisson-adaptive", 3, 1),
        ("wave-comparison", 2, 41),
        ("advection-convergence", 4, 11),
        ("advection-degrees", 2, 11),
        ("burgers-convergence", 4, 5),
    ],
)
def test_open_example_studies(name: str, methods: int, frames: int) -> None:
    path = Path(__file__).parents[1] / "examples" / f"{name}.json"
    request = json.loads(path.read_text())
    base = configure(request)
    assert json.loads(json.dumps(canonical(request, base))) == request
    study = prepare_mesh(base)
    assert len(study.methods) == methods and study.frames == frames
    if study.adapt:
        assert study.refinements == (128, 152, 276)
    solutions = [
        solve(
            study.cases[0],
            study.mesh,
            method=series_method(m)[0],
            frames=frames,
            **study.fem[m],
        )
        for m in study.methods
    ]
    for result in solutions:
        assert bool(compare_analytic(result)) == (study.adapt is None)
    matched = MatchedFields(solutions)
    for field in solutions[0].fields:
        norms, distances = matched.metrics(field, -1)
        assert tuple(norms) == study.methods
        for key in norms:
            assert np.isfinite(norms[key]) and distances[key][key] == 0.0


@pytest.mark.parametrize("method", ["cg", "dg", "q_h1", "q_dg"])
def test_temporal_and_spatial_interpolation_of_native_components(method: str) -> None:
    p = Problem("wave_2d", end=0.1)
    m = make_mesh(p.bounds, 4)
    s = solve(p, m, method=method, degree=3, frames=3, integrator="radau")
    x = np.linspace(0, 1, 7)
    reference = Frame(
        p.family,
        0,
        1,
        4,
        0.02,
        (x, x),
        {"u": np.full((7, 7), 0.125), "velocity": np.full((7, 7), -0.25)},
    )
    report = compare_frame(s, reference, frame=None)
    # Integrate directly at physical coordinates with another polynomial rule.
    b, w = fem.quadrature(2, 15)
    pts = b @ m.points[m.cells]
    ids = np.arange(len(m.cells))
    assert s.native is not None
    expected = 0.6 * s.native.sample(m, ids, pts, 0) + 0.4 * s.native.sample(
        m, ids, pts, 1
    )
    for j, key in enumerate(s.fields):
        target = reference.fields[key][0, 0]
        error = float(np.sqrt(m.volumes @ ((expected[..., j] - target) ** 2 @ w)))
        assert report[key]["l2"] == pytest.approx(error, rel=1e-12)
        assert report[key]["reference_l2"] == pytest.approx(abs(target), rel=1e-12)
