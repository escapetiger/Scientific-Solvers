"""Numerical boundaries and offline evidence for the four workspaces."""

import csv
from dataclasses import replace
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest

from scientific_solvers import (
    FieldNetwork,
    Inputs,
    MatchedFields,
    Problem,
    Protocol,
    Route,
    Scheme,
    Solution,
    compare_analytic,
    fit_operator,
    initial_fields,
    make_mesh,
    nodal_observations,
    solve,
)
from scientific_solvers._codec import digest, encode
from scientific_solvers.benchmarks import case_kind
from scientific_solvers.comparison import compare
from scientific_solvers.lab import Grid, Source, preview, run
from scientific_solvers.lab.exports import bundle
from scientific_solvers.neural.library import model_path
from scientific_solvers.studies import (
    Record,
    canonical,
    configure,
    library,
    run_study,
    worker,
)

APP = {"family": "advection", "end": 0.25}
GRID = {"resolution": 16, "kind": "unstructured", "seed": 11}


def setup(**changes: Any) -> Record:
    return {"problem": APP, "mesh": GRID, "frames": 5, **changes}


@pytest.mark.parametrize("method,degree", [("cg", 1), ("dg", 0), ("dg", 1), ("dg", 3)])
def test_shared_teacher(method: str, degree: int) -> None:
    p = Problem("advection", end=0.25)
    grid = Grid(16, 5, "unstructured", 11)
    m = grid.build(p)
    raw = {"degree": degree}
    teacher = Scheme(method, raw)
    raw["degree"] = 7
    assert teacher.options["degree"] == degree
    source = Source(grid, source="scheme", scheme=teacher)
    data, y = next(source.pairs(p, m, "train", 1))
    direct = solve(p, m, method=method, degree=degree, inputs=data, frames=5)
    original = direct.values.copy()
    observed = nodal_observations(direct)
    if method == "dg":
        for i in range(len(m.points)):
            cells, vertices = np.nonzero(m.cells == i)
            traces = original[:, cells * 2 + vertices, 0]
            np.testing.assert_allclose(
                observed[:, i, 0], np.average(traces, weights=m.volumes[cells], axis=1)
            )
    else:
        np.testing.assert_array_equal(original, observed)
    np.testing.assert_array_equal(y[1:], observed[1:])
    np.testing.assert_array_equal(y[0], data.state)
    np.testing.assert_array_equal(original, direct.values)
    assert Scheme.from_dict(teacher.to_dict()) == teacher


@pytest.mark.parametrize("during_save", [False, True])
def test_stop_generation_in_solver_or_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_save: bool
) -> None:
    from scientific_solvers.lab.worker import Progress

    original = Progress.__call__
    observed: list[float] = []
    stopped_at: list[float] = []

    def interrupt(self: Progress, phase: str, fraction: float, **notes: Any) -> None:
        hit = (
            phase.startswith("Saving 1/")
            if during_save
            else phase.startswith("Reference · train 1/") and "step " in phase
        )
        if hit:
            stopped_at.append(fraction)
            (self.root / "stop").touch()
        original(self, phase, fraction, **notes)
        observed.append(self.state["fraction"])

    monkeypatch.setattr(Progress, "__call__", interrupt)
    cfg: Record = {
        "operation": "generate",
        "dataset": "short",
        "problem": APP,
        "samples": 8,
        "validation": 2,
        "data": {
            "source": "scheme",
            "scheme": {"method": "dg", "options": {"degree": 2}},
            "grid": {"resolution": 16, "frames": 5},
        },
    }
    result = run(cfg, models=tmp_path)
    assert result["status"] == "cancelled"
    assert observed == sorted(observed)
    assert len(stopped_at) == 1
    if during_save:
        assert 0.9 < stopped_at[0] < 1
    else:
        assert 0.01 < stopped_at[0] < 0.1
    assert "report" not in result
    assert not list((tmp_path / ".operators" / "datasets" / "operator-data").glob("*"))


def test_scheme_source_and_portable_partitions(tmp_path: Path) -> None:
    raw = setup()
    raw.pop("mesh")
    raw.pop("frames")
    raw.update(
        operation="generate",
        dataset="pulse",
        samples=8,
        validation=2,
        development=2,
        data={
            "source": "scheme",
            "scheme": {"method": "dg", "options": {"degree": 2}},
            "grid": {"resolution": 16, "frames": 4},
        },
    )
    assert preview(raw, models=tmp_path)["summary"]["samples"] == 14
    invalid: list[Record] = [
        {"dataset": "../x"},
        {"data": {"source": "cg"}},
        {"data": {"source": "scheme"}},
        {"data": {"scheme": {"method": "dg"}}},
        {"data": {"source": "scheme", "scheme": {"method": "neural"}}},
        {
            "data": {
                "source": "scheme",
                "scheme": {"method": "dg", "options": {"degree": 97}},
            }
        },
    ]
    for change in invalid:
        with pytest.raises(ValueError):
            preview({**raw, **change}, models=tmp_path)
    state = run(raw, models=tmp_path)
    assert state["status"] == "success"
    report = state["report"]
    assert report["partitions"] == {"train": 8, "validation": 2, "id": 2, "ood": 2}
    train = {k: v for k, v in raw.items() if k in ("problem", "samples", "validation")}
    train["data"] = {"source": "library", "dataset": "pulse"}
    existing = preview(train, models=tmp_path)
    assert existing["request"]["data"]["digest"] == report["digest"]
    assert existing["summary"]["teacher"] == report["teacher"]
    assert existing["summary"]["teacher"]["scheme"]["options"]["degree"] == 2
    assert existing["request"]["data"]["grid"]["frames"] == 4
    with pytest.raises(ValueError, match="unused"):
        run(raw, models=tmp_path)
    stream = BytesIO()
    bundle(tmp_path, state["id"], stream)
    with ZipFile(stream) as z:
        assert "operator-data/pulse/manifest.json" in z.namelist()
        assert "operator-data/pulse/train-0.npz" in z.namelist()
        assert len([name for name in z.namelist() if name.endswith(".npz")]) == 14
    with pytest.raises(ValueError, match="manifest"):
        preview(
            {**train, "data": {**train["data"], "digest": "f" * 64}}, models=tmp_path
        )
    path = next(tmp_path.rglob("ood-1.npz"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        bundle(tmp_path, state["id"], BytesIO())


@pytest.fixture(scope="module")
def net() -> FieldNetwork:
    pytest.importorskip("torch")
    p = Problem("advection", end=0.25)
    return fit_operator(
        p, make_mesh(p.bounds, 16), frames=5, samples=8, iterations=3, width=8, seed=811
    )


@pytest.mark.parametrize("strategy", ["input_gate", "agreement_gate"])
def test_route_honors_components_and_threshold(
    strategy: str, net: FieldNetwork
) -> None:
    p = replace(net.problem, seed=44)
    m = make_mesh(p.bounds, 16, kind="unstructured", seed=11)
    data = initial_fields(p, m)
    route = Route(strategy, 0, Scheme("dg", {"degree": 2}), net.fingerprint)
    left = route.solve(p, m, model=net, inputs=data, frames=5)
    assert left.method == "dg" and left.diagnostics["route_action"] == "scheme"
    direct = solve(p, m, method="dg", degree=2, inputs=data, frames=5)
    np.testing.assert_array_equal(left.values, direct.values)
    if strategy == "input_gate":
        assert left.diagnostics["route_predict_seconds"] == 0
    else:
        assert float(left.diagnostics["route_predict_seconds"]) > 0
    limit = float(left.diagnostics["route_score"])
    right = replace(route, limit=limit).solve(p, m, model=net, inputs=data, frames=5)
    prediction = solve(p, m, method="neural", operator=net, inputs=data, frames=5)
    np.testing.assert_array_equal(right.values, prediction.values)
    assert right.diagnostics["route_action"] == "predict"
    if strategy == "agreement_gate":
        assert limit == compare(prediction, direct)[p.equation.fields[0]]["relative_l2"]
    else:
        assert limit == net.input_rms(m, data)
        assert right.diagnostics["route_scheme_seconds"] == 0
    assert MatchedFields([left, direct]).names == (strategy, "dg")
    with pytest.raises(ValueError, match="model"):
        replace(route, operator="0" * 64).solve(p, m, model=net)
    with pytest.raises(ValueError, match="model"):
        route.solve(replace(p, end=0.5), m, model=net)
    with pytest.raises(ValueError):
        route.solve(p, m, model=net, dt=-1)


def test_route_undefined_denominator_and_failure(
    monkeypatch: pytest.MonkeyPatch, net: FieldNetwork
) -> None:
    p = net.problem
    m = make_mesh(p.bounds, 16)
    data = Inputs(state=np.zeros((len(m.points), 1)))
    route = Route("agreement_gate", 1000)
    left = route.solve(p, m, model=net, inputs=data, frames=5)
    assert left.method == "cg" and left.diagnostics["route_reason"] == "undefined_ratio"
    assert "route_score" not in left.diagnostics
    assert (
        Protocol("cg").evaluate(
            left, control=solve(p, m, method="cg", inputs=data, frames=5)
        )["value"]
        is None
    )

    def fail(*args: Any, **kwargs: Any) -> None:
        raise FloatingPointError("unstable")

    monkeypatch.setattr(FieldNetwork, "predict", fail)
    with pytest.raises(FloatingPointError):
        route.solve(p, m, model=net)
    result = replace(route, on_error="scheme").solve(p, m, model=net)
    assert result.diagnostics["route_reason"] == "prediction_failed"
    assert (
        result.method == "cg"
        and result.diagnostics["route_error"] == "FloatingPointError"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"workspace": "operators"},
        {"workspace": "schemes", "method": "neural"},
        {"workspace": "schemes", "method": "noem"},
        {"workspace": "orchestrators", "method": "dg"},
        {"workspace": "schemes", "benchmark": {}},
        {"workspace": "schemes", "seeds": [0, 1]},
        {"method": "input_gate"},
        {"method": "input_gate", "routes": {"input_gate": {"limit": -2}}},
        {"method": "input_gate", "routes": {"input_gate": {"limit": True}}},
        {
            "method": "input_gate",
            "routes": {"input_gate": {"limit": 1, "component": "u"}},
        },
        {
            "method": "agreement_gate",
            "routes": {"agreement_gate": {"limit": 1, "component": "bad"}},
        },
        {
            "method": "agreement_gate",
            "routes": {"agreement_gate": {"limit": 1, "scheme": {"method": "noem"}}},
        },
        {
            "method": "agreement_gate",
            "routes": {"agreement_gate": {"limit": 1, "operator": "bad"}},
        },
        {"routes": {"agreement_gate": {"limit": 1}}},
        {
            "method": "input_gate",
            "problem": {"family": "advection_1d"},
            "routes": {"input_gate": {"limit": 1}},
        },
        {"seeds": [2, 3], "sample": 0},
        {"seeds": [2, 2]},
        {"seeds": [1]},
        {"samples": [1, 2]},
        {"benchmark": {"reference": "analytic"}},
        {"benchmark": {"limit": -1}},
        {"benchmark": {"reference": "none", "limit": 1}},
        {"benchmark": {"metric": "unknown"}},
        {"benchmark": {"component": "bad"}},
        {"workspace": "schemes", "samples": [0, 1]},
        {"seeds": [1, 2], "samples": [1, 2]},
    ],
)
def test_scope_and_protocol_mistakes(changes: Record) -> None:
    with pytest.raises(ValueError):
        configure(setup(**changes))


def test_analytic_benchmark_and_failure_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = setup(
        workspace="benchmarks",
        problem={"family": "advection_1d", "end": 0.25},
        methods=["cg", "dg"],
        benchmark={"reference": "analytic", "limit": 0.02},
    )
    original = solve

    def partial(*args: Any, **kwargs: Any) -> Solution:
        if kwargs.get("method") == "dg":
            raise ArithmeticError("failed participant")
        return original(*args, **kwargs)

    monkeypatch.setattr(worker, "solve", partial)
    path = tmp_path / "partial.zip"
    state = run_study(raw, path)
    assert state["status"] == "failed" and state["validation"] == "unverified"
    assert state["totals"]["dg"]["failed"] == 1
    assert state["totals"]["dg"]["mean"] is None
    assert state["totals"]["cg"]["scored"] == 1
    assert state["totals"]["cg"]["matched"]["count"] == 0
    assert state["totals"]["cg"]["matched"]["mean"] is None
    (row,) = state["results"]
    with ZipFile(path) as z:
        assert z.namelist().count("scores.csv") == 1
        scores = list(csv.DictReader(StringIO(z.read("scores.csv").decode())))
        assert [s["status"] for s in scores] == ["completed", "failed"]
        assert scores[1]["score"] == ""
        assert all(s["matched"] == "False" for s in scores)
        z.extract("case-01-cg.npz", tmp_path)
    result = Solution.load(tmp_path / "case-01-cg.npz")
    errors = compare_analytic(result)
    assert errors
    assert row["score"]["fields"] == errors
    assert state["totals"]["cg"]["mean"] == errors[result.fields[0]]["relative_l2"]


def test_matched_benchmark_cases_and_pin(net: FieldNetwork, tmp_path: Path) -> None:
    net.save(model_path(tmp_path, net.problem))
    raw = setup(
        workspace="benchmarks",
        methods=["cg", "input_gate", "agreement_gate", "noem"],
        elements=[0, 3, 8],
        seeds=[9, 2],
        routes={
            "input_gate": {"limit": 0},
            "agreement_gate": {"limit": 5, "operator": net.fingerprint},
        },
        benchmark={"metric": "l2", "reference": "cg", "limit": 0},
    )
    plan = configure(raw)
    assert [p.seed for p in plan.cases] == [9, 2]
    assert canonical(canonical(raw, plan), plan) == canonical(raw, plan)
    state = run_study(raw, tmp_path / "scores.zip", models=tmp_path)
    assert state["status"] == "success" and state["workspace"] == "benchmarks"
    assert len(state["baselines"]) == 2 and len(state["results"]) == 8
    assert state["totals"]["input_gate"]["routing"] == {
        "scheme": 2,
        "operator": 0,
        "prediction_failures": 0,
        "undefined": 0,
    }
    assert "routing" not in state["totals"]["noem"]
    with ZipFile(tmp_path / "scores.zip") as z:
        rows = list(csv.DictReader(StringIO(z.read("scores.csv").decode())))
        gates = [item for item in rows if item["participant"] == "input_gate"]
        assert len(gates) == 2
        for item in gates:
            assert item["route_action"] == "scheme" and item["route_scheme"] == "cg"
            assert float(item["route_predict_seconds"]) == 0
            assert float(item["shared_control_seconds"]) >= 0
            assert (
                item["decision"] == "above_limit"
                and item["operator_sha256"] == net.fingerprint
            )
    assert all(record["error"] is None for record in state["baselines"].values())
    for row in state["results"]:
        assert row["score"]["value"] >= 0 and row["kind"] == "generated"
        if row["method"] in ("cg", "input_gate"):
            assert row["score"]["value"] == 0 and row["score"]["within"]
        if row["method"] == "agreement_gate":
            assert row["diagnostics"]["route_operator"] == net.fingerprint
    missing = tmp_path / "missing.zip"
    with pytest.raises(ValueError, match="matching"):
        run_study(raw, missing, models=tmp_path / "other")
    assert not missing.exists()


def test_protocol_independence_and_case_identity(tmp_path: Path) -> None:
    raw = setup(workspace="benchmarks", benchmark={"reference": "none"})
    state = run_study(raw, tmp_path / "unscored.zip")
    assert (
        state["results"][0]["score"]["value"] is None
        and state["totals"]["cg"]["scored"] == 0
    )
    assert state["status"] == "success"
    from scientific_solvers import PRESETS

    for file in PRESETS:
        p = Problem.from_filename(file)
        assert case_kind(p, None) == "preset_generated"
        assert case_kind(p, 2) == "file"
        if p.end:
            assert case_kind(replace(p, end=p.end / 2), None) == "modified"
    profile = Protocol("cg")
    bad: dict[str, dict[str, float | None]] = {
        "x": {"reference_l2": 1.0, "l2": 1.0, "relative_l2": 1.0},
        "y": {"reference_l2": 0.0, "l2": 1.0, "relative_l2": None},
    }
    assert profile.summarize(bad)["value"] is None
    assert replace(profile, component="x").summarize(bad)["value"] == 1
    assert replace(profile, metric="l2").summarize(bad)["value"] == 1


def test_component_library(tmp_path: Path, net: FieldNetwork) -> None:
    net.save(model_path(tmp_path, net.problem))
    raw = setup(
        workspace="orchestrators",
        method="input_gate",
        routes={"input_gate": {"limit": 1.5}},
    )
    item = library.save(tmp_path, {"name": "Input gate", "setup": raw})
    assert library.save(tmp_path, {"name": "Input gate", "setup": raw}) == item
    assert item["route"]["operator"] == net.fingerprint
    reference = setup(workspace="benchmarks", method="dg")
    combined = library.apply(tmp_path, item["id"], reference)
    assert combined["methods"] == ["dg", "input_gate"]
    assert combined["routes"]["input_gate"] == item["route"]
    assert combined["problem"] == net.problem.to_dict()
    with pytest.raises(ValueError, match="different physics"):
        library.apply(
            tmp_path, item["id"], {**reference, "problem": {"family": "burgers"}}
        )
    dg2 = setup(workspace="schemes", method="dg", fem={"dg": {"degree": 2}})
    second = library.save(tmp_path, {"name": "DG 2", "setup": dg2})
    with_order = library.apply(tmp_path, second["id"], combined)
    assert with_order["methods"] == ["dg", "input_gate", "dg@2"]
    regional = setup(workspace="orchestrators", method="noem", elements=[1, 2])
    region = library.save(tmp_path, {"name": "Two cells", "setup": regional})
    assert library.apply(tmp_path, region["id"], reference)["elements"] == [1, 2]
    with pytest.raises(ValueError, match="coarse mesh"):
        library.apply(tmp_path, region["id"], {**reference, "mesh": {"resolution": 20}})
    assert len(library.library(tmp_path)["items"]) == 3
    assert library.remove(tmp_path, region["id"])["removed"] == region["id"]
    with pytest.raises(ValueError):
        library.remove(tmp_path, "../inputs")
    with pytest.raises(ValueError, match="one scheme"):
        library.save(tmp_path, {"name": "Bad", "setup": combined})
    with pytest.raises(ValueError, match="printable"):
        library.save(tmp_path, {"name": "Bad\nname", "setup": raw})
    (tmp_path / ".recipes" / (item["id"] + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        library.read(tmp_path, item["id"])
    assert library.library(tmp_path)["invalid"] == 1
    assert model_path(tmp_path, net.problem).is_file()


def test_recipe_requires_pinned_strategy_even_with_valid_digest(tmp_path: Path) -> None:
    raw = setup(
        workspace="orchestrators",
        method="input_gate",
        routes={"input_gate": {"limit": 1.0}},
    )
    data = encode({"format": library.FORMAT, "name": "Incomplete", "setup": raw})
    directory = tmp_path / ".recipes"
    directory.mkdir()
    (directory / (digest(data) + ".json")).write_bytes(data)
    assert library.library(tmp_path) == {"items": [], "invalid": 1}
    with pytest.raises(ValueError, match="pinned"):
        library.read(tmp_path, digest(data))


def test_recipe_symlink(tmp_path: Path) -> None:
    (tmp_path / ".recipes").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="regular"):
        library.save(tmp_path, {"name": "CG", "setup": setup()})


def test_multiple_versions_and_rules(tmp_path: Path, net: FieldNetwork) -> None:
    from scientific_solvers.neural.library import imported_path

    p = net.problem
    second = fit_operator(
        p, make_mesh(p.bounds, 16), frames=5, samples=8, iterations=4, width=8, seed=812
    )
    assert net.fingerprint != second.fingerprint
    net.save(model_path(tmp_path, p))
    alt = imported_path(tmp_path, second.fingerprint)
    alt.parent.mkdir(parents=True)
    second.save(alt)
    raw = setup(
        workspace="benchmarks",
        methods=["neural", "neural~2", "input_gate", "input_gate~2"],
        versions={"neural~2": second.fingerprint},
        routes={"input_gate": {"limit": 0}, "input_gate~2": {"limit": 20}},
    )
    study = configure(raw)
    assert study.pins["neural~2"] == second.fingerprint and study.pins["neural"] is None
    path = tmp_path / "two.zip"
    state = run_study(raw, path, models=tmp_path)
    assert state["status"] == "success"
    assert state["request"]["operator"] == net.fingerprint
    assert state["request"]["routes"]["input_gate"]["operator"] == net.fingerprint
    folder = tmp_path / "fields"
    with ZipFile(path) as z:
        for name in study.methods:
            z.extract(f"case-01-{name}.npz", folder)
        csv_text = z.read("scores.csv").decode()
    assert net.fingerprint in csv_text and second.fingerprint in csv_text
    out = [Solution.load(folder / f"case-01-{name}.npz") for name in study.methods]
    joint = MatchedFields(out)
    assert joint.names == study.methods
    assert out[1].diagnostics["operator"] == second.fingerprint
    assert out[0].method == out[1].method == out[3].method == "neural"
    assert out[2].method == "cg"
    _, delta = joint.metrics("u", -1)
    assert delta["neural"]["neural~2"] > 0
    assert delta["neural"]["input_gate~2"] == 0
    with pytest.raises(ValueError, match="distinct model versions"):
        run_study({**raw, "versions": {}}, tmp_path / "same.zip", models=tmp_path)
    changes: list[Record] = [
        {"versions": {"neural~2": "bad"}},
        {"versions": {"neural": net.fingerprint}},
        {"methods": ["neural", "neural~1"]},
        {"methods": ["neural~2", "cg"]},
        {"methods": ["cg", "cg~2"]},
        {"methods": ["neural", "neural~discard"]},
        {"workspace": "orchestrators"},
        {"sweep": {"parameter": "beta", "values": [1, 2]}},
    ]
    for change in changes:
        with pytest.raises(ValueError):
            configure({**raw, **change})


def test_two_recipes_same_policy(tmp_path: Path, net: FieldNetwork) -> None:
    net.save(model_path(tmp_path, net.problem))
    seed = setup(workspace="benchmarks", method="cg")
    for i in range(2):
        strategy = setup(
            workspace="orchestrators",
            method="agreement_gate",
            routes={"agreement_gate": {"limit": i}},
        )
        item = library.save(tmp_path, {"name": f"Rule {i}", "setup": strategy})
        seed = library.apply(tmp_path, item["id"], seed)
        assert library.apply(tmp_path, item["id"], seed) == seed
    assert seed["methods"] == ["cg", "agreement_gate", "agreement_gate~2"]
    assert seed["routes"]["agreement_gate~2"]["limit"] == 1


def test_same_coverage_different_cases() -> None:
    from scientific_solvers.studies.scores import totals

    # CG has a score on cases 0 and 1. DG has a score on cases 1 and 2.
    entries = [
        {
            "method": method,
            "case": index,
            "seconds": 1.5,
            "score": {"value": value, "within": value <= 2},
        }
        for method, index, value in (
            ("cg", 0, 4),
            ("cg", 1, 2),
            ("dg", 1, 3),
            ("dg", 2, 1),
        )
    ]
    state: Record = {
        "total": 3,
        "benchmark": {"limit": 2},
        "methods": ["cg", "dg"],
        "results": entries,
        "failures": [{"method": "dg", "case": 0}, {"method": "cg", "case": 2}],
    }
    summary = totals(state)
    assert summary["cg"]["scored"] == summary["dg"]["scored"] == 2
    assert summary["cg"]["mean"] == 3 and summary["dg"]["mean"] == 2
    assert summary["cg"]["matched"] == {
        "count": 1,
        "seconds": 1.5,
        "mean": 2,
        "worst": 2,
        "within": 1,
    }
    assert summary["dg"]["matched"] == {
        "count": 1,
        "seconds": 1.5,
        "mean": 3,
        "worst": 3,
        "within": 0,
    }
