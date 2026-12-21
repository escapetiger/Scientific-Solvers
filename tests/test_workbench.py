"""Loopback HTTP, process isolation, data selection and result recovery."""

import csv
import io
import json
import time
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest

from scientific_solvers import PRESETS, Solution, fit_operator, make_mesh
from scientific_solvers.studies import (
    Record,
    catalog,
    configure,
    model_path,
)
from scientific_solvers.workbench import save_view
from scientific_solvers.workbench.server import Workbench


@pytest.fixture
def app(tmp_path: Path) -> Iterator[Workbench]:
    with Workbench(0, models=tmp_path / "models", directory=tmp_path) as server:
        thread = Thread(target=server.serve_forever, args=(0.025,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def request(
    app: Workbench,
    path: str,
    payload: dict[str, object] | bytes | None = None,
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> bytes:
    conn = HTTPConnection("127.0.0.1", app.server_port, timeout=10)
    data = (
        payload
        if isinstance(payload, bytes) or payload is None
        else json.dumps(payload).encode()
    )
    try:
        conn.request(
            "GET" if data is None else "POST",
            path,
            body=data,
            headers={
                "Content-Type": "application/json",
                "X-Workbench": "1",
                **(headers or {}),
            },
        )
        response = conn.getresponse()
        body = response.read()
        assert response.status == status, body[:240]
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert len(body) == int(str(response.getheader("Content-Length")))
        return body
    finally:
        conn.close()


def done(app: Workbench, key: str, expected: str = "success") -> Record:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state: Record = json.loads(request(app, f"/api/jobs/{key}"))
        assert 0 <= state["fraction"] <= 1 and state["validation"] == "unverified"
        if state["status"] not in ("running", "stopping"):
            assert state["status"] == expected, state
            return state
        time.sleep(0.02)
    raise AssertionError("Worker timeout.")


def test_closed_http_contract(app: Workbench) -> None:
    page = request(app, "/").decode("utf-8")
    assert "Scientific Solvers" in page
    assert page.count("data-language=") == 2
    assert all(f'data-language="{mode}"' in page for mode in ("zh", "en"))
    catalog_copy = request(app, "/zh-Hans.js").decode("utf-8")
    assert any(0x4E00 <= ord(char) <= 0x9FFF for char in catalog_copy)
    for path in [
        "style.css",
        "language.css",
        "language.js",
        "messages.js",
        "zh-formats.js",
        "app.js",
        "methods.js",
        "convergence.js",
        "viewer.js",
        "zoom.js",
        "compare.js",
        "controls.js",
        "plot.js",
        "icons.svg",
        "mark.svg",
    ]:
        assert len(request(app, "/" + path)) > 32
    summary = json.loads(request(app, "/api/catalog"))
    assert len(summary["equations"]) == 11 and len(summary["presets"]) == 375
    assert summary["methods"] == ["cg", "dg", "neural", "noem"]
    request(app, "/../jobs.py", status=404)
    request(app, "/api/jobs", status=403, headers={"Host": "remote.example"})
    request(app, "/api/jobs", status=403, headers={"Origin": "http://remote.example"})
    request(app, "/api/jobs", {}, status=415, headers={"X-Workbench": "0"})
    request(app, "/api/preview", b'{"problem":{},"problem":{}}', status=422)
    request(app, "/api/preview", b'{"dt": NaN}', status=422)
    request(app, "/api/preview", {}, status=422)
    request(app, "/api/jobs/" + "0" * 32 + "/cancel", {}, status=404)
    request(app, "/api/compare", {"problem": {"family": "swe"}}, status=422)
    request(app, "/api/train", {"problem": {"family": "swe"}}, status=422)


def test_nested_official_directory_and_sample(app: Workbench, tmp_path: Path) -> None:
    h5 = pytest.importorskip("h5py")
    name = "1D_Advection_Sols_beta0.1.hdf5"
    full = tmp_path / PRESETS[name].relative_path
    full.parent.mkdir(parents=True)
    with h5.File(full, "w") as data:
        data["x-coordinate"] = np.linspace(0, 1, 7)
        data["t-coordinate"] = [0.0, 1.0]
        data["tensor"] = np.broadcast_to([[[1.0], [2.0]], [[3.0], [4.0]]], (2, 2, 7))
    presets = catalog(tmp_path)["presets"]
    assert [v["name"] for v in presets if v["available"]] == [name]
    plan: Record = {"problem": {"family": "advection", "preset": name}, "sample": 1}
    nodal = {**plan, "mesh": {"resolution": 4}}
    projected = {**nodal, "project_input": True}
    check = json.loads(request(app, "/api/preview", projected))
    np.testing.assert_allclose(check["values"], 3.0)
    assert json.loads(request(app, "/api/setup", projected))["project_input"]
    fidelity = json.loads(request(app, "/api/transfer", projected))
    assert fidelity["input_transfer"] == "lumped_p1"
    assert fidelity["archive_grid"] == [7] and fidelity["input_sample"] == 1
    assert fidelity["errors"]["u"]["relative_l2"] < 1e-14
    assert not json.loads(request(app, "/api/jobs"))
    request(app, "/api/transfer", {"problem": {"family": "advection"}}, status=422)
    request(app, "/api/transfer", {**projected, "frame": 1}, status=422)
    for invalid in (
        {**projected, "sample": None},
        {**projected, "project_input": 1},
        {**plan, "project_input": True},
    ):
        request(app, "/api/preview", invalid, status=422)
    check = json.loads(request(app, "/api/preview", plan))
    np.testing.assert_allclose(check["values"], 3.0)
    request(app, "/api/preview", {**plan, "sample": 2}, status=422)
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    saved = done(app, key)
    assert saved["request"] == json.loads(request(app, "/api/setup", plan))
    route = f"/api/jobs/{key}/results/0/observation"
    observed = json.loads(request(app, route, {}))
    assert observed["frame"] == 1 and observed["sample"] == 1
    assert observed["solution_frames"] == [5]
    assert observed["archive_grid"] == [7]
    assert observed["errors"]["u"]["relative_l2"] == pytest.approx(0.25)
    assert observed["archive_errors"]["u"] == pytest.approx(
        {"rmse": 1.0, "reference_rms": 4.0, "relative_l2": 0.25}
    )
    assert json.loads(request(app, route, {"frame": 0}))["time"] == 0
    request(app, route, {"path": name}, status=422)
    request(app, route, {"frame": 2}, status=422)
    grouped = {**projected, "methods": ["noem", "dg", "cg"], "elements": [1, 3]}
    multi = json.loads(request(app, "/api/jobs", grouped, status=202))["id"]
    job = done(app, multi)
    records = job["results"]
    assert {r["diagnostics"]["input_sample"] for r in records} == {1}
    assert {r["diagnostics"]["input_transfer"] for r in records} == {"lumped_p1"}
    assert len({r["diagnostics"]["input_sha256"] for r in records}) == 1
    assert all(r["comparison"] is None for r in records)
    for r in records:
        assert r["observation_input"] == r["diagnostics"]["input_sha256"]
    chart = f"/api/jobs/{multi}/cases/0/comparison"
    assert json.loads(request(app, chart))["methods"] == grouped["methods"]
    traces = json.loads(request(app, chart + "/0/0"))
    for v in traces["values"].values():
        np.testing.assert_allclose(v, 3.0)
    observation = f"/api/jobs/{multi}/results/1/observation"
    assert json.loads(request(app, observation, {}))["sample"] == 1
    with h5.File(full, "r+") as data:
        data["tensor"][1, 0, :] = 2.0
    assert b"changed" in request(app, route, {}, status=422)
    assert b"changed" in request(app, observation, {}, status=422)
    assert json.loads(request(app, chart + "/0/0")) == traces
    with h5.File(full, "r+") as data:
        data["tensor"][1, 0, :] = 3.0
    full.rename(tmp_path / name)
    np.testing.assert_allclose(
        json.loads(request(app, "/api/preview", plan))["values"], 3.0
    )
    (tmp_path / name).rename(tmp_path / "renamed.h5")
    (tmp_path / name).symlink_to(tmp_path / "renamed.h5")
    request(app, "/api/preview", plan, status=422)


def test_sweep_preview_and_all_exports(app: Workbench, tmp_path: Path) -> None:
    plan: Record = {
        "problem": {"family": "darcy"},
        "mesh": {"kind": "unstructured", "resolution": [5, 7], "seed": 45},
        "method": "noem",
        "sweep": {"parameter": "beta", "values": [0.25, 1.5, 4.0]},
        "elements": [3, 6, 9, 10],
    }
    preview = json.loads(request(app, "/api/preview", plan))
    assert preview["cases"] == 3 and preview["elements"] == 4
    assert preview["sampling"] == "cell" and len(preview["values"]) == 70
    job = json.loads(request(app, "/api/compare", plan, status=202))
    key = job["id"]
    state = done(app, key)
    resolved = json.loads(request(app, "/api/setup", plan))
    assert state["request"] == resolved and state["fraction"] == 1.0
    assert resolved["format"] and resolved["frames"] == 1
    assert resolved["elements"] == plan["elements"]
    assert resolved["problem"]["parameters"]["beta"] == 1.0
    assert len(state["results"]) == 3
    assert all(
        r["comparison"]["pressure"]["relative_l2"] < 1e-7 for r in state["results"]
    )
    request(app, f"/api/jobs/{key}/results/1/observation", {}, status=422)
    path = f"/api/jobs/{key}/results/1."
    field = json.loads(request(app, path + "json"))
    assert field["problem"]["parameters"]["beta"] == 1.5
    archive = tmp_path / "field.npz"
    archive.write_bytes(request(app, path + "npz"))
    restored = Solution.load(archive)
    assert restored.method == "noem" and len(restored.mesh.points) == 56
    np.testing.assert_array_equal(field["values"], restored.values)
    rows = list(csv.reader(io.StringIO(request(app, path + "csv").decode())))
    assert len(rows) == len(restored.mesh.points) + 1
    assert rows[0][-1] == "pressure"
    assert b"UnstructuredGrid" in request(app, path + "vtu")
    request(app, path[:-2] + "3.npz", status=404)
    assert json.loads(request(app, "/api/jobs"))[0]["id"] == key
    with ZipFile(io.BytesIO(request(app, f"/api/jobs/{key}/results.zip"))) as bundle:
        assert set(bundle.namelist()) == {
            "setup.json",
            "summary.json",
            "case-01.npz",
            "case-02.npz",
            "case-03.npz",
        }
        assert bundle.read("case-02.npz") == archive.read_bytes()
        assert json.loads(bundle.read("setup.json")) == resolved
        assert json.loads(bundle.read("summary.json"))["results"] == state["results"]


def test_reject_ambiguous_studies() -> None:
    base: Record = {"problem": {"family": "swe"}}
    invalid: list[Record] = [
        {"method": "unknown"},
        {"elements": [0]},
        {"method": "noem", "elements": [0, 0]},
        {"method": "noem", "elements": []},
        {"method": "neural", "dt": 0.2},
        {"mesh": {"resolution": [900, 900]}},
        {"frames": 400},
        {"sample": 0},
        {"sweep": {"parameter": "gravity", "values": [2, 2]}},
        {"sweep": {"parameter": "gravity", "values": [1, 0]}},
        {"problem": {"family": "swe", "reference": "anything"}},
        {"path": "/path/to/an/arbitrary/file"},
        {"format": "old"},
    ]
    for overrides in invalid:
        with pytest.raises(ValueError):
            configure({**base, **overrides})


def test_stop_and_recover(app: Workbench) -> None:
    plan: Record = {
        "problem": {"family": "burgers", "end": 1.0},
        "mesh": {"resolution": 160},
        "method": "dg",
        "dt": 0.000025,
    }
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    request(app, "/api/jobs", plan, status=409)
    request(app, f"/api/jobs/{key}/cancel", {})
    done(app, key, "cancelled")
    plan.update(dt=1e-12)
    failed = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    assert "budget" in done(app, failed, "failed")["error"]
    plan.update(dt=None, mesh={"resolution": 8}, frames=2)
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    done(app, key)
    result = f"/api/jobs/{key}/results/0."
    assert json.loads(request(app, result + "json"))["sampling"] == "dg"
    rows = list(csv.reader(io.StringIO(request(app, result + "csv").decode())))
    assert len(rows) == 33 and rows[1][3:5] == ["0", "0"] and rows[3][3:5] == ["1", "0"]


def test_neural_needs_matching_artifact(app: Workbench) -> None:
    pytest.importorskip("torch")
    plan: Record = {"problem": {"family": "burgers", "end": 0.025}, "method": "neural"}
    request(app, "/api/jobs", plan, status=422)
    p = configure(plan).cases[0]
    net = fit_operator(p, make_mesh(p.bounds, 12), iterations=2, samples=2)
    app.models.mkdir()
    path = model_path(app.models, p)
    path.write_bytes(b"partial output")
    for route in ("/api/preview", "/api/train", "/api/jobs"):
        assert b"Invalid or mismatched operator" in request(
            app, route, plan, status=422
        )
    assert path.read_bytes() == b"partial output"
    # A broken local neural file cannot block a classical simulation.
    request(app, "/api/preview", {**plan, "method": "cg"})
    net.save(path)
    preview = json.loads(request(app, "/api/preview", plan))
    assert preview["models"] == [True] and preview["training_samples"] == [2]
    other = {**plan, "problem": {"family": "burgers", "end": 0.1}}
    net.save(model_path(app.models, configure(other).cases[0]))
    request(app, "/api/preview", other, status=422)
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    result = done(app, key)["results"][0]
    assert result["diagnostics"]["operator"] == net.fingerprint
    key = json.loads(request(app, "/api/train", plan, status=202))["id"]
    assert done(app, key)["models"][0]["fingerprint"] == net.fingerprint


@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def test_blast_mesh_support_can_be_repaired_in_setup(app: Workbench, kind: str) -> None:
    mesh = {"kind": kind, "seed": 4501}
    plan: Record = {
        "workspace": "benchmarks",
        "problem": {"family": "3d_cfd", "preset": "BlastWave.hdf5", "seed": 910501},
        "mesh": {**mesh, "resolution": 3},
        "frames": 5,
        "methods": ["cg", "dg"],
    }
    error = json.loads(request(app, "/api/preview", plan, status=422))
    assert error["edit"] == "solver" and "four intervals" in error["error"]
    opened = json.loads(request(app, "/api/setup", plan, status=422))
    assert opened["draft"]["mesh"] == plan["mesh"]
    assert opened["draft"]["workspace"] == "benchmarks"
    request(app, "/api/preview", opened["draft"], status=422)
    repaired = json.loads(request(app, "/api/preview", {**plan, "mesh": mesh}))
    pressure = np.asarray(repaired["values"])[:, -1]
    assert set(pressure) == {0.1, 100.0}
    assert not json.loads(request(app, "/api/jobs"))


def test_import_setup_and_estimated_steps(app: Workbench) -> None:
    plan: Record = {
        "problem": {"family": "2d_cfd", "preset": "KH_M01_dk10_Re1e3.hdf5"},
        "method": "dg",
    }
    setup = json.loads(request(app, "/api/setup", plan))
    assert setup["problem"]["parameters"]["ratio"] == 10
    assert setup["mesh"]["resolution"] == 6 and setup["frames"] == 11
    trial = json.loads(request(app, "/api/preview", setup))
    assert 0 < trial["estimated_steps"] <= 50_000
    plan = {"problem": {"family": "advection"}, "dt": 1.0e-6}
    trial = json.loads(request(app, "/api/preview", plan))
    assert trial["estimated_steps"] >= 2_000_000
    plan.update(dt=0.005, method="noem", elements=[0, 5])
    trial = json.loads(request(app, "/api/preview", plan))
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    assert done(app, key)["steps"] == trial["estimated_steps"]


def test_save_before_control_failure_or_cancellation(app: Workbench) -> None:
    pytest.importorskip("torch")
    plan: Record = {
        "problem": {"family": "advection", "parameters": {"beta": 1.0}},
        "method": "neural",
        "mesh": {"resolution": 7000},
    }
    p = configure(plan).cases[0]
    net = fit_operator(p, make_mesh(p.bounds, 8), iterations=2, samples=2)
    app.models.mkdir()
    net.save(model_path(app.models, p))
    key = json.loads(request(app, "/api/compare", plan, status=202))["id"]
    saved = done(app, key)
    assert saved["results"][0]["comparison"] is None
    assert "budget" in saved["results"][0]["comparison_error"]
    assert request(app, f"/api/jobs/{key}/results/0.npz").startswith(b"PK")
    plan["mesh"]["resolution"] = 3000
    key = json.loads(request(app, "/api/compare", plan, status=202))["id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = json.loads(request(app, f"/api/jobs/{key}"))
        if state["phase"] == "Solving CG control" and state["steps"] > 0:
            assert 0.68 <= state["fraction"] <= 0.99
            assert len(state["results"]) == 1
            request(app, f"/api/jobs/{key}/cancel", {})
            break
        assert state["status"] == "running", state
        time.sleep(0.02)
    else:
        raise AssertionError("Missing CG control progress.")
    cancelled = done(app, key, "cancelled")
    assert cancelled["results"][0]["comparison"] is None
    result = json.loads(request(app, f"/api/jobs/{key}/results/0.json"))
    assert result["diagnostics"]["operator"] == net.fingerprint


@pytest.mark.parametrize(
    "change",
    [
        {"methods": []},
        {"methods": ["dg"]},
        {"methods": ["dg", "dg"]},
        {"methods": ["cg", "bad"]},
        {"methods": ["dg", ["cg"]]},
        {"methods": "cg,dg"},
        {"methods": ["neural", "cg"], "method": "cg"},
        {"methods": ["neural", "dg"], "elements": [0]},
        {"methods": ["cg", "noem"], "elements": []},
        {"methods": ["cg", "dg"], "mesh": {"resolution": 21000}},
    ],
)
def test_invalid_multi_method_setup(change: Record) -> None:
    with pytest.raises(ValueError):
        configure({"problem": {"family": "advection"}, **change})


def test_comparison_sweep_and_native_exports(app: Workbench, tmp_path: Path) -> None:
    from scientific_solvers import fit_element, solve

    methods = ["dg", "noem", "cg"]
    base: Record = {
        "problem": {"family": "burgers", "end": 0.04, "seed": 13},
        "mesh": {"kind": "unstructured", "resolution": 15, "seed": 45},
        "methods": methods,
        "frames": 4,
        "dt": 0.0007,
        "elements": [13, 0, 3],
        "sweep": {"parameter": "nu", "values": [0.02, 0.12]},
    }
    preview = json.loads(request(app, "/api/preview", base))
    assert preview["cases"] == 2 and preview["total_runs"] == 6
    assert preview["estimated_steps"] is None
    assert all(preview["steps_by_method"][m] >= 57 for m in methods)
    setup = json.loads(request(app, "/api/setup", base))
    assert setup["methods"] == methods and "method" not in setup
    request(app, "/api/compare", base, status=422)
    request(app, "/api/train", base, status=422)
    start = json.loads(request(app, "/api/jobs", base, status=202))
    key = start["id"]
    end = done(app, key)
    assert end["request"] == setup
    assert end["methods"] == methods and end["total_runs"] == 6
    assert [r["completed"] for r in end["results"]] == list(range(6))
    assert not end["failures"] and end["fraction"] == 1.0
    assert all(v["phase"] == "Complete" for v in end["method_progress"].values())
    assert json.loads(request(app, "/api/jobs"))[0]["methods"] == methods
    folder = f"/api/jobs/{key}"
    study = configure(setup)
    with ZipFile(io.BytesIO(request(app, folder + "/results.zip"))) as archive:
        assert json.loads(archive.read("setup.json")) == setup
        assert json.loads(archive.read("summary.json"))["results"] == end["results"]
        assert len(archive.namelist()) == 8
        for i, p in enumerate(study.cases):
            route = folder + f"/cases/{i}/comparison"
            meta = json.loads(request(app, route))
            assert meta["methods"] == methods and len(meta["times"]) == 4
            assert len(meta["mesh"]["cells"]) == 21
            traces = json.loads(request(app, route + "/3/0"))
            assert "reference" not in json.loads(request(app, route + "?reference=1"))
            assert json.loads(request(app, route + "/3/0?reference=1")) == traces
            assert traces["time"] == p.end and traces["field"] == "u"
            assert set(traces["values"]) == set(methods)
            assert all(len(traces["values"][m]) == 42 for m in methods)
            assert traces["distances"]["dg"]["cg"] > 0
            assert (
                traces["distances"]["noem"]["dg"] == traces["distances"]["dg"]["noem"]
            )
            assert traces["distances"]["cg"]["cg"] == 0.0
            initial = json.loads(request(app, route + "/0/0"))
            assert initial["distances"]["dg"]["noem"] < 1.0e-14
            for j, method in enumerate(methods):
                idx = i * len(methods) + j
                record = end["results"][idx]
                assert record["case"] == i and record["method"] == method
                data = request(app, folder + f"/results/{idx}.npz")
                path = tmp_path / "case.npz"
                assert archive.read(f"case-{i + 1:02d}-{method}.npz") == data
                path.write_bytes(data)
                sol = Solution.load(path)
                assert sol.method == method and sol.problem == p
                control = solve(
                    p,
                    study.mesh,
                    method=method,
                    frames=4,
                    dt=study.dt,
                    operator=fit_element() if method == "noem" else None,
                    elements=study.elements if method == "noem" else None,
                )
                np.testing.assert_array_equal(sol.values, control.values)
    for suffix in (
        "/cases/1/comparison/4/0",
        "/cases/0/comparison/0/1",
        "/cases/2/comparison",
        "/results/6.json",
    ):
        request(app, folder + suffix, status=404)


def _hold_dg_in_worker(*worker_args: Any) -> None:
    """Run both solvers but keep the DG result unpublished until cancellation."""
    from threading import Barrier, Event

    from scientific_solvers import solve
    from scientific_solvers.studies import worker

    solved = Barrier(2, timeout=15)

    def before_save(*args: Any, **kwargs: Any) -> Solution:
        result = solve(*args, **kwargs)
        solved.wait()
        if kwargs["method"] == "dg":
            Event().wait(timeout=30)
            raise TimeoutError("Expected cancellation before publishing DG.")
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker, "solve", before_save)
        worker.execute(*worker_args)


def test_combined_neural_and_fem_settings(
    app: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scientific_solvers.studies import jobs

    pytest.importorskip("torch")
    plan: Record = {
        "problem": {"family": "advection", "end": 0.01},
        "methods": ["dg", "neural", "cg", "noem"],
        "frames": 3,
        "mesh": {"resolution": 12},
        "elements": [1, 4, 8],
        "dt": 0.0001,
    }
    request(app, "/api/jobs", plan, status=422)
    p = configure(plan).cases[0]
    op = fit_operator(p, make_mesh(p.bounds, 12), iterations=2, samples=2)
    app.models.mkdir()
    op.save(model_path(app.models, p))
    preview = json.loads(request(app, "/api/preview", plan))
    assert preview["steps_by_method"]["neural"] is None
    assert preview["models"] == [True]
    train = json.loads(request(app, "/api/train", plan, status=202))
    assert train["total_runs"] == 1
    assert done(app, train["id"])["models"][0]["fingerprint"] == op.fingerprint
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    job = done(app, key)
    assert len(job["results"]) == 4
    for res in job["results"]:
        diag = res["diagnostics"]
        if res["method"] == "neural":
            assert diag["operator"] == op.fingerprint and diag["steps"] == 0
        else:
            assert diag["steps"] >= 100
    assert (
        len(
            json.loads(request(app, f"/api/jobs/{key}/cases/0/comparison/2/0"))[
                "values"
            ]
        )
        == 4
    )
    # Deliberately exceed the FEM budget. The neural result keeps its original slot.
    broken = {**plan, "dt": 1e-12}
    key = json.loads(request(app, "/api/jobs", broken, status=202))["id"]
    job = done(app, key, "failed")
    assert len(job["results"]) == 1 and job["results"][0]["completed"] == 1
    assert {v["method"] for v in job["failures"]} == {"cg", "dg", "noem"}
    request(app, f"/api/jobs/{key}/results/0.json", status=404)
    request(app, f"/api/jobs/{key}/cases/0/comparison", status=404)
    assert (
        json.loads(request(app, f"/api/jobs/{key}/results/1.json"))["method"]
        == "neural"
    )
    with ZipFile(io.BytesIO(request(app, f"/api/jobs/{key}/results.zip"))) as archive:
        assert set(archive.namelist()) == {
            "setup.json",
            "summary.json",
            "case-01-neural.npz",
        }

    # A large step count cannot guarantee that polling sees only one result.
    monkeypatch.setattr(jobs, "execute", _hold_dg_in_worker)
    partial = {**plan, "methods": ["dg", "neural"]}
    del partial["elements"]
    key = json.loads(request(app, "/api/jobs", partial, status=202))["id"]
    route = f"/api/jobs/{key}"
    deadline = time.monotonic() + 15
    fraction = 0.0
    while True:
        job = json.loads(request(app, route))
        assert job["fraction"] >= fraction and job["status"] == "running"
        fraction = job["fraction"]
        if job["results"]:
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert [r["method"] for r in job["results"]] == ["neural"]
    request(app, route + "/cancel", {})
    stopped = done(app, key, "cancelled")
    assert [r["completed"] for r in stopped["results"]] == [1]
    request(app, route + "/results/0.npz", status=404)
    with ZipFile(io.BytesIO(request(app, route + "/results.zip"))) as archive:
        assert archive.read("case-01-neural.npz") == request(
            app, route + "/results/1.npz"
        )
        assert json.loads(archive.read("summary.json"))["status"] == "cancelled"


def test_group_cancel_and_recover(app: Workbench) -> None:
    plan: Record = {
        "problem": {"family": "advection", "end": 0.1},
        "mesh": {"resolution": 48},
        "frames": 3,
        "dt": 0.1 / 40000,
        "methods": ["dg", "cg"],
    }
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    route = f"/api/jobs/{key}"
    request(app, route + "/cases/0/comparison", status=409)
    request(app, "/api/jobs", plan, status=409)
    request(app, route + "/cancel", {})
    stopped = done(app, key, "cancelled")
    assert stopped["status"] == "cancelled"
    retry = {**plan, "dt": 0.005}
    key = json.loads(request(app, "/api/jobs", retry, status=202))["id"]
    assert len(done(app, key)["results"]) == 2


def test_method_threads_share_one_query(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A barrier excludes serial dispatch even with a very fast solver."""
    from multiprocessing import Pipe
    from threading import Barrier, get_ident

    from scientific_solvers import solve
    from scientific_solvers.studies import worker

    gate = Barrier(3, timeout=5)
    calls: list[tuple[int, int, int]] = []

    def joined(*args: Any, **kwargs: Any) -> Solution:
        calls.append((get_ident(), id(args[1]), id(kwargs["inputs"])))
        gate.wait()
        if kwargs["method"] == "dg":
            raise ValueError("Isolated test failure.")
        return solve(*args, **kwargs)

    monkeypatch.setattr(worker, "solve", joined)
    plan: Record = {
        "problem": {"family": "advection", "end": 0.001},
        "mesh": {"resolution": 8},
        "methods": ["noem", "dg", "cg"],
        "frames": 2,
        "elements": [3, 1],
    }
    reader, writer = Pipe(duplex=False)
    task = Thread(
        target=worker.execute,
        args=(writer, plan, "solve", tmp_path, tmp_path, None),
        daemon=True,
    )
    task.start()
    events = []
    with reader:
        while reader.poll(10):
            try:
                events.append(reader.recv())
            except EOFError:
                break
    task.join(10)
    assert not task.is_alive()
    assert len({c[0] for c in calls}) == 3
    assert len({c[1:] for c in calls}) == 1
    assert events[-1]["status"] == "failed"
    assert [r["failure"]["method"] for r in events if "failure" in r] == ["dg"]
    assert {r["completed"] for r in events if "completed" in r} == {0, 2}
    assert [Solution.load(tmp_path / f"{i}.npz").method for i in [0, 2]] == [
        "noem",
        "cg",
    ]
    assert not (tmp_path / "1.npz").exists()


def test_full_sweep_method_slots(app: Workbench) -> None:
    pytest.importorskip("torch")
    plan: Record = {
        "problem": {"family": "advection", "end": 0.01},
        "mesh": {"resolution": 10},
        "methods": ["noem", "dg", "neural", "cg"],
        "frames": 2,
        "sweep": {"parameter": "beta", "values": [i / 20 for i in range(1, 25)]},
    }
    study = configure(plan)
    app.models.mkdir()
    # Very small training fixtures exercise signature selection and slot bounds.
    for p in study.cases:
        op = fit_operator(p, study.mesh, frames=2, samples=2, iterations=2)
        op.save(model_path(app.models, p))
    key = json.loads(request(app, "/api/jobs", plan, status=202))["id"]
    job = done(app, key)
    assert job["total"] == 24 and job["total_runs"] == 96
    assert [r["completed"] for r in job["results"]] == list(range(96))
    path = f"/api/jobs/{key}"
    assert (
        json.loads(request(app, path + "/cases/23/comparison"))["methods"]
        == plan["methods"]
    )
    last = json.loads(request(app, path + "/results/95.json"))
    assert last["method"] == "cg" and last["problem"]["parameters"]["beta"] == 1.2
    request(app, path + "/results/96.json", status=404)
    with ZipFile(io.BytesIO(request(app, path + "/results.zip"))) as archive:
        assert len(archive.namelist()) == 98
        assert archive.read("case-24-cg.npz") == request(app, path + "/results/95.npz")
        assert archive.read("case-01-noem.npz") == request(app, path + "/results/0.npz")


def test_library_http_and_native_downloads(app: Workbench, tmp_path: Path) -> None:
    from scientific_solvers import BASIC_EQUATIONS, FEM_METHODS
    from scientific_solvers.comparison import MatchedFields

    meshio = pytest.importorskip("meshio")
    catalog = json.loads(request(app, "/api/catalog"))
    assert {q["id"] for q in catalog["basics"]} == set(BASIC_EQUATIONS)
    assert set(catalog["fem_methods"]) == set(FEM_METHODS)
    methods = ["h1", "dpg", "q_mixed", "hybrid"]
    query: Record = {
        "problem": {"family": "poisson_2d"},
        "methods": methods,
        "mesh": {"resolution": [3, 2]},
        "fem": {"h1": {"degree": 3}, "q_mixed": {"degree": 2}, "hybrid": {"degree": 2}},
    }
    study = configure(query)
    setup = json.loads(request(app, "/api/setup", query))
    assert setup["fem"] == study.fem
    preview = json.loads(request(app, "/api/preview", setup))
    assert preview["fields"] == ["source"] and preview["total_runs"] == 4
    request(app, "/api/jobs", {**query, "mesh": {"kind": "unstructured"}}, status=422)
    request(
        app, "/api/jobs", {**query, "fem": {"q_mixed": {"solver": "cg"}}}, status=422
    )
    request(
        app, "/api/compare", {"problem": query["problem"], "method": "h1"}, status=422
    )
    key = json.loads(request(app, "/api/jobs", query, status=202))["id"]
    job = done(app, key)
    assert job["request"] == setup
    assert job["validation"] == "unverified"
    for record in job["results"]:
        error = record["analytic"]["u"]
        assert error["l2"] > 0
        np.testing.assert_allclose(
            error["reference_l2"], 1 / (4 * np.pi**2), rtol=1.0e-9
        )
    folder = f"/api/jobs/{key}"
    group = []
    for i, method in enumerate(methods):
        route = folder + f"/results/{i}."
        blob = json.loads(request(app, route + "json"))
        assert (
            blob["format"] == "scientific-solvers/field/2" and blob["method"] == method
        )
        path = tmp_path / f"{method}.npz"
        path.write_bytes(request(app, route + "npz"))
        sol = Solution.load(path)
        assert sol.native
        group.append(sol)
        display, vals, factor = sol.visualization()
        np.testing.assert_equal(blob["values"], vals)
        assert blob["subdivisions"] == factor
        if factor > 1:
            assert len(blob["mesh"]["facets"]) == len(display.cells)
        vtu = tmp_path / f"{method}.vtu"
        vtu.write_bytes(request(app, route + "vtu"))
        obj = meshio.read(vtu)
        csvdata = list(csv.reader(io.StringIO(request(app, route + "csv").decode())))
        if method == "q_mixed":
            # 6 quadrilaterals, 4 edges per element. Internal plotting
            # diagonals and child edges stay hidden even when zoomed.
            assert len(set(blob["mesh"]["elements"])) == 6
            assert sum(i.bit_count() for i in blob["mesh"]["facets"]) == 24 * factor
        if method in ("q_mixed", "hybrid"):
            extra = blob["auxiliary"]
            assert extra["fields"] == ["qx", "qy"] and extra["sampling"] == "dg"
            assert csvdata[0][-2:] == extra["fields"]
            for j, name in enumerate(extra["fields"]):
                np.testing.assert_allclose(
                    obj.point_data[name], np.asarray(extra["values"])[0, :, j]
                )
            assert sol.native.flux
            np.testing.assert_allclose(float(csvdata[-1][-1]), obj.point_data["qy"][-1])
        elif method == "dpg":
            assert sol.native.indicators is not None
            expected = np.repeat(sol.native.indicators, factor**2)
            np.testing.assert_allclose(obj.cell_data["indicator"][0], expected)
            assert csvdata[0][-1] == "indicator"
            np.testing.assert_allclose(
                np.asarray(blob["auxiliary"]["values"])[0, :, 0], expected
            )
        else:
            assert "auxiliary" not in blob
    matched = MatchedFields(group)
    path_common = folder + "/cases/0/comparison"
    meta = json.loads(request(app, path_common))
    assert meta["native"]
    overlay = meta["mesh"]["boxes"]
    assert overlay["methods"] == ["q_mixed"]
    assert sum(i.bit_count() for i in overlay["facets"]) == 24 * meta["subdivisions"]
    samples = json.loads(request(app, path_common + "/0/0"))
    assert set(samples["ranges"]) == {"fields", *methods}
    assert samples["ranges"]["h1"][0] == -samples["ranges"]["h1"][1] < 0
    norms, gaps = matched.metrics("u")
    for key in methods:
        np.testing.assert_allclose(norms[key], samples["l2"][key], atol=1e-14)
        np.testing.assert_allclose(
            gaps[key]["h1"], samples["distances"][key]["h1"], atol=1e-14
        )


def test_pdebench_mixed_group_and_preview(app: Workbench) -> None:
    setup: Record = {
        "problem": {"family": "darcy"},
        "mesh": {"kind": "unstructured", "resolution": 4},
        "methods": ["cg", "noem", "sipg", "mixed"],
        "elements": [1, 3, 7],
        "fem": {"mixed": {"degree": 2}},
    }
    key = json.loads(request(app, "/api/jobs", setup, status=202))["id"]
    assert len(done(app, key)["results"]) == 4
    folder = f"/api/jobs/{key}/cases/0/comparison"
    meta = json.loads(request(app, folder))
    data = json.loads(request(app, folder + "/0/0"))
    assert meta["methods"] == setup["methods"] and meta["native"]
    assert len(meta["probes"]["sipg"]["parents"]) == 32 + 3 * 4
    assert data["distances"]["noem"]["mixed"] > 0
    wave: Record = {
        "problem": {"family": "wave_2d", "end": 0.25},
        "frames": 5,
        "mesh": {"resolution": 3},
        "methods": ["h1", "q_dg"],
        "dt": 0.01,
    }
    p = json.loads(request(app, "/api/preview", wave))
    assert p["fields"] == ["u"] and min(p["steps_by_method"].values()) >= 25
    key = json.loads(request(app, "/api/jobs", wave, status=202))["id"]
    job = done(app, key)
    assert [r["diagnostics"]["steps"] for r in job["results"]] == [
        p["steps_by_method"][k] for k in wave["methods"]
    ]
    state = json.loads(request(app, f"/api/jobs/{key}/cases/0/comparison/2/1"))
    assert state["field"] == "velocity" and state["time"] == 0.125


def test_adaptive_pipeline(app: Workbench, tmp_path: Path) -> None:
    query: Record = {
        "problem": {"family": "poisson_2d", "profile": "gaussian"},
        "mesh": {"resolution": [4, 4]},
        "methods": ["h1", "dpg"],
        "sweep": {"parameter": "conductivity", "values": [2.0, 4.0]},
        "adapt": {"levels": 2, "fraction": 0.5},
    }
    for change in (
        {"levels": 0},
        {"levels": 4},
        {"levels": True},
        {"fraction": 0.0},
        {"fraction": 1.1},
    ):
        request(app, "/api/setup", {**query, "adapt": change}, status=422)
    request(app, "/api/preview", {**query, "methods": ["iga", "h1"]}, status=422)
    request(app, "/api/preview", {**query, "methods": ["q_h1", "h1"]}, status=422)
    request(
        app,
        "/api/preview",
        {**query, "problem": {"family": "heat_2d"}, "methods": ["h1", "sipg"]},
        status=422,
    )
    setup = json.loads(request(app, "/api/setup", query))
    assert setup["mesh"]["resolution"] == [4, 4]
    preview = json.loads(request(app, "/api/preview", setup))
    sizes = preview["refinements"]
    assert sizes[0] == 32 and sizes[0] < sizes[1] < sizes[2]
    assert preview["mesh"]["kind"] == "unstructured"
    key = json.loads(request(app, "/api/jobs", setup, status=202))["id"]
    job = done(app, key)
    assert job["request"] == setup
    assert len(job["results"]) == 4
    for result in job["results"]:
        path = tmp_path / "adapt.npz"
        path.write_bytes(
            request(app, f"/api/jobs/{key}/results/{result['completed']}.npz")
        )
        s = Solution.load(path)
        assert s.diagnostics["cells"] == sizes[-1] and result["refinements"] == sizes
        np.testing.assert_array_equal(s.mesh.points, preview["mesh"]["points"])
        np.testing.assert_array_equal(s.mesh.cells, preview["mesh"]["cells"])
        assert "analytic" not in result


def test_mesh_convergence_comparisons_and_exports(
    app: Workbench, tmp_path: Path
) -> None:
    methods = ["dg@1", "dg@3", "cg"]
    setup: Record = {
        "problem": {"family": "advection_1d"},
        "methods": methods,
        "mesh": {"resolution": 6, "kind": "structured"},
        "convergence": 3,
        "frames": 3,
    }
    preview = json.loads(request(app, "/api/preview", setup))
    assert preview["total_runs"] == 9 and preview["cases"] == 3
    assert [level["cells"] for level in preview["levels"]] == [6, 12, 24]
    key = json.loads(request(app, "/api/jobs", setup, status=202))["id"]
    job = done(app, key)
    results = job["results"]
    assert len(results) == 9
    path = f"/api/jobs/{key}"
    for level in range(3):
        case = path + f"/cases/{level}/comparison"
        meta = json.loads(request(app, case))
        assert meta["methods"] == methods
        data = json.loads(request(app, case + "/2/0"))
        assert set(data["samples"]) == {"cg", "dg@3"}
        assert "reference" not in meta and "errors" not in data
        overlay = json.loads(request(app, case + "?reference=1"))
        assert len(overlay["reference"]) == 3
        assert overlay["reference"][0][0]["shape"] == "sine"
        assert overlay["reference"][2][0]["phase"] == pytest.approx([-np.pi / 4])
        blob = path + f"/results/{level * 3}.json"
        view_path = tmp_path / f"field-{level}.json"
        save_view(app.jobs.result(key, level * 3)[0], view_path)
        assert view_path.read_bytes() == request(app, blob + "?reference=1")
        assert "reference" not in json.loads(request(app, blob))
        assert (
            json.loads(request(app, blob + "?reference=1"))["reference"]
            == overlay["reference"]
        )
        metrics = json.loads(request(app, case + "/2/0?reference=1"))
        assert metrics["reference_l2"] == pytest.approx(1 / np.sqrt(2))
        assert metrics["ranges"]["analytic"][1] == -metrics["ranges"]["analytic"][0] > 0
        assert metrics["l2"] == pytest.approx(data["l2"], abs=1.0e-12)
        mid = json.loads(request(app, case + "/1/0?reference=1"))
        assert mid["time"] == 0.125 and mid["errors"] != metrics["errors"]
        for j, k in enumerate(methods):
            row = results[level * 3 + j]
            assert row["method"] == k and row["case"] == level
            assert metrics["errors"][k] == pytest.approx(
                row["analytic"]["u"]["l2"], abs=1.0e-12
            )
            assert row["h"] == pytest.approx(1 / (6 * 2**level))
            if not level:
                assert row["orders"] == {}
            else:
                prev = results[(level - 1) * 3 + j]
                a = prev["analytic"]["u"]["l2"]
                b = row["analytic"]["u"]["l2"]
                assert row["orders"]["u"] == pytest.approx(np.log2(a / b))
            if level == 2:
                assert preview["steps_by_method"][k] == row["diagnostics"]["steps"]
        assert data["distances"]["dg@3"]["dg@1"] > 0
    assert 3.8 < results[7]["orders"]["u"] < 4.2
    with ZipFile(io.BytesIO(request(app, path + "/results.zip"))) as bundle:
        rows = list(
            csv.DictReader(io.StringIO(bundle.read("convergence.csv").decode()))
        )
        assert len(rows) == len(results)
        assert not rows[0]["observed_order"] and rows[7]["degree"] == "3"
        assert float(rows[7]["l2_error"]) == results[7]["analytic"]["u"]["l2"]
        assert float(rows[7]["observed_order"]) == results[7]["orders"]["u"]
        assert json.loads(bundle.read("setup.json"))["convergence"] == 3
        target = tmp_path / "received.npz"
        target.write_bytes(bundle.read("case-03-dg@3.npz"))
        result = Solution.load(target)
        assert result.method == "dg" and result.diagnostics["degree"] == 3
        assert len(result.mesh.cells) == 24


def test_mesh_convergence_zero_error_and_unsupported_cases(app: Workbench) -> None:
    setup: Record = {
        "problem": {"family": "advection_1d", "profile": "uniform"},
        "mesh": {"resolution": 6},
        "convergence": 2,
        "method": "cg",
        "frames": 2,
    }
    key = json.loads(request(app, "/api/jobs", setup, status=202))["id"]
    rows = done(app, key)["results"]
    assert len(rows) == 2 and rows[-1]["orders"]["u"] is None
    invalid: list[Record] = [
        {"problem": {"family": "advection"}},
        {"convergence": 1},
        {"problem": {"family": "heat_2d", "profile": "gaussian"}},
    ]
    for extra in invalid:
        request(app, "/api/preview", {**setup, **extra}, status=422)
        request(app, "/api/jobs", {**setup, **extra}, status=422)


def test_pair_requires_no_benchmark_data_or_models(app: Workbench) -> None:
    name = next(f for f, p in PRESETS.items() if p.family == "advection")
    plan: Record = {
        "problem": {"family": "advection", "preset": name},
        "methods": ["dg@0", "dg@3"],
        "sample": 11,
        "project_input": True,
    }
    paired = json.loads(request(app, "/api/paired", plan))
    assert paired["methods"] == plan["methods"]
    assert paired["problem"]["family"] == "advection_1d"
    assert paired["fem"]["dg@0"]["degree"] == 0 and paired["fem"]["dg@3"]["degree"] == 3
    assert "sample" not in paired and "project_input" not in paired
    request(app, "/api/paired", {**plan, "methods": ["cg", "neural"]}, status=422)
    request(app, "/api/paired", status=404)


def test_degree_convergence_on_one_mesh_and_reusable_archive(app: Workbench) -> None:
    methods = ["cg", "dg"]
    degrees = [1, 2, 4, 8]
    setup: Record = {
        "problem": {"family": "advection_1d"},
        "mesh": {"resolution": 6, "kind": "unstructured", "seed": 3},
        "methods": methods,
        "convergence": {"degrees": degrees},
        "frames": 3,
    }
    view = json.loads(request(app, "/api/preview", setup))
    assert view["degrees"] == degrees and "levels" not in view
    assert view["total_runs"] == 8 and view["cases"] == 4
    key = json.loads(request(app, "/api/jobs", setup, status=202))["id"]
    path = "/api/jobs/" + key
    job = done(app, key)
    assert job["status"] == "success" and len(job["results"]) == 8
    for index, degree in enumerate(degrees):
        case = path + f"/cases/{index}/comparison"
        meta = json.loads(request(app, case))
        assert meta["methods"] == methods
        for offset, method in enumerate(methods):
            slot = index * len(methods) + offset
            row = job["results"][slot]
            result, _ = app.jobs.result(key, slot)
            assert result.mesh.fingerprint == view["mesh"]["fingerprint"]
            assert row["h"] == result.mesh.diameter
            assert row["method"] == method and row["diagnostics"]["degree"] == degree
            assert row["orders"] == {}
            if index == 3:
                assert row["analytic"]["u"]["l2"] < 1e-8
                assert view["steps_by_method"][method] == row["diagnostics"]["steps"]
    with ZipFile(io.BytesIO(request(app, path + "/results.zip"))) as bundle:
        rows = list(
            csv.DictReader(io.StringIO(bundle.read("convergence.csv").decode()))
        )
        assert [int(r["degree"]) for r in rows] == [p for p in degrees for _ in methods]
        assert all(not r["observed_order"] for r in rows)
        assert all(int(r["cells"]) == 6 for r in rows)
        assert [int(r["dofs"]) for r in rows[1::2]] == [12, 18, 30, 54]
        saved = json.loads(bundle.read("setup.json"))
        assert saved == job["request"] and saved["convergence"] == setup["convergence"]
        assert configure(saved).at_level(-1).fem["dg"]["degree"] == 8


def test_degree_study_zero_degree_and_input_preview(app: Workbench) -> None:
    setup: Record = {
        "problem": {"family": "advection_1d"},
        "method": "dg",
        "convergence": {"degrees": [0, 1, 3]},
    }
    plan = json.loads(request(app, "/api/setup", setup))
    assert plan["fem"]["dg"]["degree"] == 0
    application = json.loads(request(app, "/api/paired", plan))
    assert application["problem"]["family"] == "advection"
    assert application["fem"]["dg"]["degree"] == 3


# Operator experiments are persistent. These fixtures still use isolated storage.
_OPERATORS = "/api/operators"
_RUNS = _OPERATORS + "/runs"


def _experiment(
    app: Workbench,
    key: str,
    expected: str = "success",
    *,
    pause: bool = False,
) -> Record:
    deadline = time.monotonic() + 60
    path = f"{_RUNS}/{key}"
    while time.monotonic() < deadline:
        state: Record = json.loads(request(app, path))
        assert 0 <= state["fraction"] <= 1
        if state["status"] not in ("queued", "running"):
            assert state["status"] == expected, state.get("error", state["phase"])
            return state
        if pause and state.get("epoch", 0) >= 1:
            request(app, path + "/pause", {})
            pause = False
        time.sleep(0.02)
    raise AssertionError("Operator worker timeout.")


def test_operator_routes(app: Workbench) -> None:
    assert json.loads(request(app, _OPERATORS))["models"] == []
    assert json.loads(request(app, _RUNS)) == []
    config: Record = {"data": {"source": "translation"}}
    preview = json.loads(request(app, _OPERATORS + "/preview", config))
    assert preview["summary"]["parameters"] > 0
    request(app, _RUNS, {}, status=415, headers={"X-Workbench": "0"})
    request(app, _OPERATORS + "/import", b"invalid", status=415)
    request(
        app,
        _OPERATORS + "/import",
        b"invalid",
        headers={"Content-Type": "application/octet-stream"},
        status=422,
    )
    request(
        app,
        _OPERATORS + "/import",
        b"invalid",
        headers={"Content-Type": "application/octet-stream", "X-Workbench": "0"},
        status=415,
    )
    request(app, _OPERATORS, status=403, headers={"Origin": "http://untrusted.example"})
    request(
        app, _RUNS, {"target": {"trial": "../foo", "checkpoint": "best"}}, status=422
    )
    request(app, _RUNS, {"target": {"model": "../foo", "physics": "x"}}, status=422)
    request(app, _RUNS, {"architecture": {"blocks": [{"kind": "unknown"}]}}, status=422)
    request(app, _RUNS, {"data": {"grid": {"frames": 9999}}}, status=422)
    request(app, _RUNS, {"operation": "finalize"}, status=422)
    request(app, _RUNS + "/" + "a" * 32, status=404)
    assert not app.models.exists()


def test_operator_web_lifecycle(app: Workbench, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    config: Record = {
        "name": "Web training",
        "data": {"source": "translation", "grid": {"resolution": 16, "frames": 4}},
        "samples": 8,
        "validation": 3,
        "training": {"epochs": 25, "batch": 2, "patience": 0},
        "architecture": {
            "blocks": [{"kind": "fourier"}, {"kind": "graph"}],
            "width": 8,
        },
    }
    task = json.loads(request(app, _RUNS, config, status=202))
    key = task["id"]
    base = f"{_RUNS}/{key}"
    request(app, "/api/jobs", {"problem": {"family": "advection"}}, status=409)
    request(app, _RUNS, config, status=409)
    request(app, base + "/cleanup", {"apply": True}, status=409)
    paused = _experiment(app, key, "paused", pause=True)
    assert 1 <= paused["epoch"] < 25
    request(app, base + "/resume", {})
    trained = _experiment(app, key)
    assert trained["epoch"] == 25 and trained["attempts"] == 2
    assert len(trained["history"]) == 26
    assert len(request(app, base + "/metrics.csv").splitlines()) == 27
    assert request(app, base + "/best.npz").startswith(b"PK")
    assert request(app, base + "/latest.npz").startswith(b"PK")
    incoming = request(app, base + "/best.npz")
    headers = {"Content-Type": "application/octet-stream"}
    imported = json.loads(
        request(app, _OPERATORS + "/import", incoming, headers=headers)
    )
    assert (
        imported["imported"] and imported["target"]["model"] == trained["fingerprint"]
    )
    assert imported == json.loads(
        request(app, _OPERATORS + "/import", incoming, headers=headers)
    )
    assert json.loads(request(app, _OPERATORS))["models"] == [imported]
    request(app, base + "/resume", {}, status=422)
    target = {"trial": key, "checkpoint": "best"}
    validate: Record = {
        "operation": "validate",
        "target": target,
        "data": config["data"],
        "samples": 2,
    }
    val = json.loads(request(app, _RUNS, validate, status=202))["id"]
    result = _experiment(app, val)
    assert result["report"]["distributions"]["ood"]["offset"] == 2
    field = f"{_RUNS}/{val}/fields/3"
    data = json.loads(request(app, field + ".json"))
    assert len(data["truth"]) == len(data["values"]) == 4
    assert len(request(app, field + ".csv").splitlines()) == 4 * 17 + 1
    npz = tmp_path / "field.npz"
    npz.write_bytes(request(app, field + ".npz"))
    assert Solution.load(npz).diagnostics["operator"] == trained["fingerprint"]
    request(app, f"{_RUNS}/{val}/fields/4.json", status=404)
    with ZipFile(io.BytesIO(request(app, f"{_RUNS}/{val}/results.zip"))) as bundle:
        assert {"predictions/3.npz", "references/3.npy", "metrics.csv"} <= set(
            bundle.namelist()
        )
    save = {**validate, "operation": "finalize", "name": "Portable version"}
    final = json.loads(request(app, _RUNS, save, status=202))["id"]
    saved = _experiment(app, final)
    assert saved["saved"] and saved["fingerprint"] == trained["fingerprint"]
    request(app, _RUNS, save, status=422)
    request(app, f"{_RUNS}/{final}/fields/0.json", status=404)
    with ZipFile(io.BytesIO(request(app, f"{_RUNS}/{final}/results.zip"))) as bundle:
        assert set(bundle.namelist()) == {
            "model.npz",
            "model.json",
            "metrics.csv",
            "record.json",
            "plan.json",
            "training.json",
            "learning.csv",
        }
        assert not any("references" in k for k in bundle.namelist())
    fp = saved["fingerprint"]
    path = f"{_OPERATORS}/models/{fp}"
    assert json.loads(request(app, path + ".json"))["fingerprint"] == fp
    assert request(app, path + ".npz").startswith(b"PK")
    usage = json.loads(request(app, base + "/cleanup", {"apply": False}))
    assert usage["files"] >= 2 and usage["bytes"] > 0
    request(app, base + "/cleanup", {"apply": True})
    assert json.loads(request(app, base))["cleaned"]
    request(app, base + "/best.npz", status=422)
    request(app, _RUNS, validate, status=422)
    versions = json.loads(request(app, _OPERATORS))["models"]
    assert len(versions) == 1 and versions[0]["saved"]
    model = versions[0]
    study: Record = {
        "problem": model["problem"],
        "method": "neural",
        "operator": fp,
        "mesh": {"resolution": 16},
        "frames": 4,
    }
    assert json.loads(request(app, "/api/preview", study))["models"] == [True]
    request(app, "/api/train", study, status=422)
    job = json.loads(request(app, "/api/jobs", study, status=202))
    complete = done(app, job["id"])
    assert complete["results"][0]["diagnostics"]["operator"] == fp
    canonical = json.loads(request(app, "/api/setup", study))
    assert canonical["operator"] == fp
    predicted = json.loads(request(app, f"/api/jobs/{job['id']}/results/0.json"))
    infer: Record = {
        "operation": "infer",
        "target": model["target"],
        "data": {"grid": config["data"]["grid"], "seed": model["problem"]["seed"]},
    }
    template = json.loads(
        request(app, _OPERATORS + "/template", {**infer, "query": {"kind": "problem"}})
    )
    assert len(template["mesh"]["points"]) == 17
    assert len(template["mesh"]["cells"]) == 16
    assert template["inputs"]["state"] == predicted["values"][0]
    assert template["mesh"]["grid"] == model["grid"]
    request(app, _OPERATORS + "/template", validate, status=422)
    example = json.loads(request(app, _RUNS, infer, status=202))["id"]
    _experiment(app, example)
    single = json.loads(request(app, f"{_RUNS}/{example}/fields/0.json"))
    assert single["truth"] is None
    assert single["values"] == predicted["values"]
    assert len(json.loads(request(app, _RUNS))) == 4


def test_operator_cancel(app: Workbench) -> None:
    pytest.importorskip("torch")
    config = {
        "data": {"source": "translation"},
        "training": {"epochs": 80, "patience": 0},
    }
    state = json.loads(request(app, _RUNS, config, status=202))
    path = f"{_RUNS}/{state['id']}"
    request(app, path + "/cancel", {})
    _experiment(app, state["id"], "cancelled")
    request(app, path + "/cancel", {}, status=422)
    assert not app.jobs.history()


def test_four_workspaces_http(app: Workbench) -> None:
    pytest.importorskip("torch")
    p = {"family": "advection", "end": 0.25}
    raw: Record = {
        "workspace": "schemes",
        "problem": p,
        "mesh": {"resolution": 16},
        "method": "dg",
        "fem": {"dg": {"degree": 2}},
        "frames": 4,
    }
    assert json.loads(request(app, "/api/library"))["items"] == []
    request(app, "/api/setup", {**raw, "method": "neural", "fem": {}}, status=422)
    scheme = json.loads(request(app, "/api/library", {"name": "Teacher", "setup": raw}))
    route = "/api/library/" + scheme["id"]
    assert json.loads(request(app, route))["setup"]["fem"]["dg"]["degree"] == 2
    generate: Record = {
        "operation": "generate",
        "problem": p,
        "samples": 8,
        "validation": 2,
        "development": 2,
        "dataset": "waves",
        "data": {
            "source": "scheme",
            "scheme": scheme["scheme"],
            "grid": {"resolution": 16, "frames": 4},
        },
    }
    case = json.loads(request(app, _RUNS, generate, status=202))
    report = _experiment(app, case["id"])["report"]
    groups = json.loads(request(app, _OPERATORS))
    assert (
        groups["generated"][0]["digest"] == report["digest"] and not groups["datasets"]
    )
    with ZipFile(io.BytesIO(request(app, f"{_RUNS}/{case['id']}/results.zip"))) as z:
        assert "operator-data/waves/manifest.json" in z.namelist()
    train: Record = {
        "operation": "train",
        "samples": 8,
        "validation": 2,
        "problem": p,
        "training": {"epochs": 2, "batch": 4},
        "data": {"source": "library", "dataset": "waves", "digest": report["digest"]},
    }
    run = json.loads(request(app, _RUNS, train, status=202))
    trial = _experiment(app, run["id"])
    target = {
        "trial": run["id"],
        "checkpoint": "best",
        "fingerprint": trial["fingerprint"],
    }
    request(
        app,
        _OPERATORS + "/reuse",
        {"target": {**target, "fingerprint": "0" * 64}},
        status=422,
    )
    model = json.loads(request(app, _OPERATORS + "/reuse", {"target": target}))
    assert model["target"]["model"] == target["fingerprint"] and not model["saved"]
    composed = {
        **raw,
        "workspace": "orchestrators",
        "method": "input_gate",
        "fem": {},
        "routes": {
            "input_gate": {
                "limit": 0,
                "scheme": scheme["scheme"],
                "operator": target["fingerprint"],
            }
        },
    }
    gate = json.loads(
        request(app, "/api/library", {"name": "Fallback", "setup": composed})
    )
    reference = {
        **raw,
        "workspace": "benchmarks",
        "seeds": [4, 9],
        "benchmark": {"reference": "cg"},
    }
    combined = json.loads(
        request(app, "/api/library/" + gate["id"] + "/apply", reference)
    )
    assert combined["methods"] == ["dg", "input_gate"]
    preview = json.loads(request(app, "/api/preview", combined))
    assert preview["operators"]["input_gate"][0]["fingerprint"] == target["fingerprint"]
    key = json.loads(request(app, "/api/jobs", combined, status=202))["id"]
    result = done(app, key)
    assert result["workspace"] == "benchmarks" and len(result["results"]) == 4
    path = "/api/jobs/" + key
    chart = json.loads(request(app, path + "/cases/0/comparison/3/0"))
    assert chart["distances"]["dg"]["input_gate"] == 0
    scores = request(app, path + "/scores.csv")
    assert len(list(csv.DictReader(io.StringIO(scores.decode())))) == 4
    with ZipFile(io.BytesIO(request(app, path + "/results.zip"))) as z:
        assert z.read("scores.csv") == scores
    request(app, route + "/remove", {"force": True}, status=422)
    assert json.loads(request(app, route + "/remove", {}))["removed"] == scheme["id"]
    assert len(json.loads(request(app, "/api/library"))["items"]) == 1
    assert scores == request(app, path + "/scores.csv")


def test_benchmark_samples_and_post_run_only(
    app: Workbench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from scientific_solvers import comparison
    from scientific_solvers.pdebench import read_frame

    read = Mock(wraps=read_frame)
    monkeypatch.setattr(comparison, "read_frame", read)
    h5 = pytest.importorskip("h5py")
    name = "1D_Advection_Sols_beta0.1.hdf5"
    source = tmp_path / name
    with h5.File(source, "w") as data:
        data["x-coordinate"] = np.linspace(0, 1, 7)
        data["t-coordinate"] = [0.0, 1.0]
        data["tensor"] = np.broadcast_to([[[1.0], [2.0]], [[3.0], [4.0]]], (2, 2, 7))
    raw: Record = {
        "workspace": "benchmarks",
        "problem": {"family": "advection", "preset": name},
        "samples": [1, 0],
        "methods": ["cg", "noem"],
        "mesh": {"resolution": 8},
        "frames": 3,
        "benchmark": {"reference": "none"},
    }
    p = json.loads(request(app, "/api/preview", raw))
    np.testing.assert_allclose(p["values"], 3.0)
    key = json.loads(request(app, "/api/jobs", raw, status=202))["id"]
    state = done(app, key)
    path = f"/api/jobs/{key}"
    assert all(r["score"]["reason"] == "no_reference" for r in state["results"])
    before = request(app, path)
    scores = request(app, path + "/scores.csv")
    rows = list(csv.DictReader(io.StringIO(scores.decode())))
    with ZipFile(io.BytesIO(request(app, path + "/results.zip"))) as z:
        assert z.read("scores.csv") == scores
    read.assert_not_called()
    route = f"{path}/cases/0/observations"
    request(app, route, {"sample": 0}, status=422)
    request(app, f"{path}/cases/2/observations", {}, status=422)
    group = json.loads(request(app, route, {}))
    read.assert_called_once()
    assert group["case"] == 0 and group["sample"] == 1
    assert group["input_sha256"] == rows[0]["input_sha256"]
    assert [entry["participant"] for entry in group["observations"]] == raw["methods"]
    for i, r in enumerate(state["results"]):
        assert rows[i]["preset"] == raw["problem"]["preset"]
        assert rows[i]["input_sha256"] == r["diagnostics"]["input_sha256"]
        sample = 1 if i < 2 else 0
        assert r["sample"] == r["diagnostics"]["input_sample"] == sample
        obs = json.loads(request(app, f"{path}/results/{i}/observation", {}))
        assert obs["sample"] == sample
        if i < 2:
            assert group["observations"][i] == {"participant": r["method"], **obs}
        assert obs["errors"]["u"]["relative_l2"] == pytest.approx(
            0.25 if sample else 0.5
        )
    assert request(app, path) == before
    assert scores == request(app, path + "/scores.csv")
    raw["samples"] = [0, 2, 1]
    failed = done(
        app, json.loads(request(app, "/api/jobs", raw, status=202))["id"], "failed"
    )
    assert len(failed["failures"]) == 2 and [r["case"] for r in failed["results"]] == [
        0,
        0,
        2,
        2,
    ]
    failed_path = f"/api/jobs/{failed['id']}"
    request(app, failed_path + "/cases/1/observations", {}, status=422)
    last = json.loads(request(app, failed_path + "/cases/2/observations", {"frame": 0}))
    assert last["sample"] == 1
    assert all(r["errors"]["u"]["l2"] < 1e-12 for r in last["observations"])
    read.reset_mock()
    with h5.File(source, "r+") as data:
        data["tensor"][1, 0, :] = 7
    message = json.loads(request(app, route, {}, status=422))
    assert "inputs have changed" in message["error"]
    read.assert_not_called()
    other = json.loads(request(app, path + "/cases/1/observations", {}))
    assert other["sample"] == 0 and len(other["observations"]) == 2
    read.assert_called_once()
    assert request(app, path) == before
