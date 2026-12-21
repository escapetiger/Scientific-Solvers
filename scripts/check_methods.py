"""Verify concurrent comparisons against single-method solves on matched inputs.

Use a private loopback workbench with generated data and existing frozen models.
Emit one JSON line per comparison. Use --serial with a previous installation
for independent values and time-grid digests.
"""

import argparse
import json
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from time import sleep
from typing import Any

import numpy as np

from scientific_solvers import (
    MESHES,
    METHODS,
    PRESETS,
    FieldNetwork,
    Problem,
    Solution,
    fit_element,
    initial_fields,
    make_mesh,
    solve,
)
from scientific_solvers.neural.simplex import ElementOperator
from scientific_solvers.studies import DEFAULT_MODELS, model_path
from scientific_solvers.workbench.server import Workbench

type Row = dict[str, Any]


def _fetch(server: Workbench, path: str, payload: Row | None = None) -> Row:
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    try:
        conn.request(
            "GET" if payload is None else "POST",
            "/api/" + path,
            body=None if payload is None else json.dumps(payload),
            headers={"X-Workbench": "1", "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        record: Row = json.loads(response.read())
        if response.status not in (200, 202):
            raise RuntimeError(record)
        return record
    finally:
        conn.close()


def _identity(r: Solution) -> Row:
    return dict(
        mesh=r.mesh.fingerprint,
        values=sha256(r.values.tobytes()).hexdigest(),
        frames=sha256(r.times.tobytes()).hexdigest(),
        steps=r.diagnostics["steps"],
        range=[float(r.values.min()), float(r.values.max())],
    )


def check(
    server: Workbench | None, models: Path, filename: str, seed: int, kind: str
) -> Row:
    p = Problem.from_filename(filename, seed=seed)
    n = (24, 6, 4)[len(p.bounds) - 1]
    m = make_mesh(p.bounds, n, kind=kind)
    cells = np.arange(0, len(m.cells), 3, dtype=np.int64)
    results: dict[str, Row] = {}
    if server is None:
        data = initial_fields(p, m)
        for method in METHODS:
            op: FieldNetwork | ElementOperator | None = None
            if method == "neural":
                op = FieldNetwork.load(model_path(models, p))
            elif method == "noem":
                op = fit_element()
            result = solve(
                p,
                m,
                operator=op,
                method=method,
                frames=5,
                elements=cells if method == "noem" else None,
                inputs=data,
            )
            results[method] = _identity(result)
    else:
        request = dict(
            problem=p.to_dict(),
            mesh=dict(kind=kind, resolution=n),
            methods=list(METHODS),
            elements=cells.tolist(),
            frames=5 if p.end else 1,
        )
        state = _fetch(server, "jobs", request)
        job = "jobs/" + state["id"]
        previous = 0.0
        while state["status"] in ("running", "stopping"):
            assert previous <= state["fraction"] <= 1.0
            previous = state["fraction"]
            sleep(0.1)
            state = _fetch(server, job)
        assert state["status"] == "success" and state["validation"] == "unverified", (
            state
        )
        assert state["fraction"] == 1.0 and state["total_runs"] == 4
        assert [row["method"] for row in state["results"]] == list(METHODS)
        path = job + "/cases/0/comparison"
        chart = _fetch(server, path)
        assert chart["methods"] == list(METHODS)
        assert (
            chart["fields"] == list(p.equation.fields) and chart["times"][-1] == p.end
        )
        plot = _fetch(server, path + f"/{len(chart['times']) - 1}/0")
        assert plot["time"] == p.end and plot["field"] == p.equation.fields[0]
        solutions = []
        for i, method in enumerate(METHODS):
            assert state["results"][i]["completed"] == i
            sol, _ = server.jobs.result(state["id"], i)
            assert sol.method == method and sol.problem == p
            assert np.array_equal(sol.times, chart["times"])
            solutions.append(sol)
            results[method] = _identity(sol)
        _check_figure(solutions, chart, plot)
    return dict(preset=filename, mesh=kind, results=results)


def _check_figure(solutions: list[Solution], chart: Row, plot: Row) -> None:
    """Check P1 integrals by an independent degree-two simplex quadrature."""
    mesh = next(s.mesh for s in solutions if s.method == "noem")
    assert chart["mesh"]["fingerprint"] == mesh.fingerprint
    q = mesh.dimension + 1
    alpha = 1 / np.sqrt(q + 1)
    bary = alpha * np.eye(q) + (1 - alpha) / q
    traces = {k: np.asarray(v).reshape(-1, q) @ bary for k, v in plot["values"].items()}
    assert set(traces) == set(METHODS)
    for sol in solutions:
        k = sol.method
        native = sol.local(plot["field"]) @ bary
        norm = np.sqrt(sol.mesh.volumes @ np.mean(native**2, axis=1))
        np.testing.assert_allclose(norm, plot["l2"][k], atol=1.0e-12, rtol=1.0e-12)
        for j in traces:
            gap = np.sqrt(mesh.volumes @ np.mean((traces[j] - traces[k]) ** 2, axis=1))
            np.testing.assert_allclose(
                gap, plot["distances"][j][k], atol=1.0e-12, rtol=1.0e-12
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--mesh", nargs="+", choices=MESHES, default=MESHES)
    parser.add_argument("--files", nargs="+")
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    if args.files and not set(args.files) <= set(PRESETS):
        parser.error("Use published filenames.")

    def emit(server: Workbench | None) -> None:
        for i, f in enumerate(PRESETS):
            if args.files and f not in args.files:
                continue
            for kind in args.mesh:
                row = check(server, args.models, f, i + 10001, kind)
                print(json.dumps(row, allow_nan=False), flush=True)

    if args.serial:
        emit(None)
        return
    with Workbench(0, models=args.models) as app:
        handler = Thread(target=app.serve_forever, args=(0.05,), daemon=True)
        handler.start()
        try:
            emit(app)
        finally:
            app.shutdown()
            handler.join()


if __name__ == "__main__":
    main()
