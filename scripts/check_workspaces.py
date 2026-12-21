"""Reproduce the local, query-only composition audit. No file labels or model updates."""

import argparse
import csv
import json
import sys
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

import numpy as np

from scientific_solvers import (
    MESHES,
    PDEBENCH_EQUATIONS,
    PRESETS,
    Problem,
    Protocol,
    Route,
    Scheme,
    Solution,
    initial_fields,
    make_mesh,
    nodal_observations,
    solve,
)
from scientific_solvers.comparison import compare
from scientific_solvers.lab import Grid, Source
from scientific_solvers.neural.field import signature
from scientific_solvers.studies import configure, local_model, run_study

type Record = dict[str, Any]


def check(a: Solution, b: Solution) -> str:
    assert a.method == b.method and a.mesh.fingerprint == b.mesh.fingerprint
    np.testing.assert_array_equal(a.times, b.times)
    assert np.isfinite(a.values).all()
    np.testing.assert_allclose(a.values, b.values, rtol=1e-12, atol=1e-12)
    if b.native is not None:
        assert a.native is not None
        np.testing.assert_allclose(
            a.native.coefficients, b.native.coefficients, rtol=1e-12, atol=1e-12
        )
    return a.method


def query(models: Path, family: str, kind: str) -> Record:
    p = Problem(family, seed=910501)
    model = local_model(models, p)
    if not model:
        raise ValueError(f"Supply the prepared default operator for {family}.")
    n = (16, 8, 3)[len(p.bounds) - 1]
    frames = 5 if p.end else 1
    m = make_mesh(p.bounds, n, kind=kind, seed=4501)
    data = initial_fields(p, m)
    source = Scheme("cg", {"degree": 1})
    control = source.solve(p, m, inputs=data, frames=frames)
    prediction = solve(
        p, m, method="neural", operator=model, inputs=data, frames=frames
    )
    rms = model.input_rms(m, data)
    assert rms > 0 and np.isfinite(rms)
    gap = compare(prediction, control)
    branches: Record = {}
    for strategy in ("input_gate", "agreement_gate"):
        scores = []
        for limit in (0.0, 1e12):
            route = Route(strategy, limit, source, model.fingerprint)
            result = route.solve(p, m, model=model, inputs=data, frames=frames)
            d = result.diagnostics
            expected: float | None = rms
            if strategy == "agreement_gate":
                expected = (
                    None
                    if any((row["reference_l2"] or 0) <= 1e-12 for row in gap.values())
                    else max(float(row["relative_l2"] or 0) for row in gap.values())
                )
            assert d.get("route_score") == expected
            pick = expected is not None and expected <= limit
            scores.append(check(result, prediction if pick else control))
            assert d["route_action"] == ("predict" if pick else "scheme")
            metrics = Protocol("cg", "l2").evaluate(result, control=control)
            assert metrics["value"] is not None and np.isfinite(metrics["value"])
            if not pick:
                assert metrics["value"] < 1e-10
        branches[strategy] = scores
    grid = Grid(n, frames, kind, 4501)
    teacher = Scheme("dg", {"degree": 1})
    inputs, observed = next(
        Source(grid, "scheme", seed=811, scheme=teacher).pairs(p, m, "train", 1)
    )
    direct = solve(p, m, method="dg", degree=1, inputs=inputs, frames=frames)
    start = int(bool(p.end))
    np.testing.assert_array_equal(nodal_observations(direct)[start:], observed[start:])
    if inputs.state is not None:
        np.testing.assert_array_equal(
            observed[0, :, : inputs.state.shape[-1]], inputs.state
        )
    assert np.isfinite(observed).all()
    return {
        "family": family,
        "kind": kind,
        "n": n,
        "frames": frames,
        "fingerprint": model.fingerprint,
        "rms": rms,
        "branches": branches,
        "max_abs_label": float(np.max(np.abs(observed))),
        "agreement": gap,
    }


def benchmark(models: Path, p: Problem, kind: str) -> Record:
    """Exercise actual worker dispatch, scoring, pinning and the exported files."""
    # BlastWave's prescribed central ball needs at least one interior vertex.
    resolution = 4 if p.profile == "blast" else (16, 8, 3)[len(p.bounds) - 1]
    base: Record = {
        "workspace": "benchmarks",
        "problem": p.to_dict(),
        "mesh": {
            "kind": kind,
            "resolution": resolution,
            "seed": 4501,
        },
        "frames": 5 if p.end else 1,
        "benchmark": {"reference": "cg", "metric": "l2"},
    }
    source = Scheme("dg", {"degree": 1})
    strategies = [
        Route("input_gate", 2.0, source),
        Route("agreement_gate", 0.1, source),
    ]
    runs: list[Record] = [
        {
            "methods": ["cg", "dg", "neural", "noem"],
            "fem": {"dg": {"degree": 1}, "cg": {"degree": 1}},
        },
        {
            "methods": [route.strategy for route in strategies],
            "routes": {route.strategy: route.to_dict() for route in strategies},
        },
    ]
    fields: dict[str, Solution] = {}
    scores: Record = {}
    decisions: Record = {}
    diagnostics: Record = {}
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        for index, participants in enumerate(runs):
            output = root / f"group-{index}.zip"
            state = run_study({**base, **participants}, output, models=models)
            if state["status"] != "success":
                raise ValueError((state.get("error"), state["failures"]))
            methods = participants["methods"]
            assert [row["method"] for row in state["results"]] == methods
            assert all(
                total["matched"]["count"] == 1
                and total["mean"] == total["matched"]["mean"]
                for total in state["totals"].values()
            )
            assert (
                len(state["baselines"]) == 1
                and state["baselines"]["0"]["error"] is None
            )
            with ZipFile(output) as archive:
                setup = json.loads(archive.read("setup.json"))
                assert setup == state["request"]
                csv_rows = list(
                    csv.DictReader(StringIO(archive.read("scores.csv").decode()))
                )
                assert len(csv_rows) == len(p.equation.fields) * len(methods)
                assert all(
                    row["preset"] == p.preset
                    and row["kind"] == "preset_generated"
                    and row["status"] == "completed"
                    and row["matched"] == "True"
                    for row in csv_rows
                )
                for row in state["results"]:
                    key = row["method"]
                    path = root / f"{key}.npz"
                    path.write_bytes(archive.read(f"case-01-{key}.npz"))
                    fields[key] = Solution.load(path)
                    assert np.isfinite(fields[key].values).all()
                    assert row["score"]["value"] is not None
                    scores[key] = row["score"]["value"]
                    assert np.isfinite(scores[key])
            if index == 0:
                assert scores["cg"] < 1e-10
                assert setup["operator"] == fields["neural"].diagnostics["operator"]
                continue
            for key in methods:
                result = fields[key]
                trace = result.diagnostics
                fp = trace["route_operator"]
                assert (
                    fp
                    == fields["neural"].diagnostics["operator"]
                    == setup["routes"][key]["operator"]
                )
                choice = "neural" if trace["route_action"] == "predict" else "dg"
                decisions[key] = check(result, fields[choice])
                diagnostics[key] = {
                    "value": trace.get("route_score"),
                    "reason": trace["route_reason"],
                    "limit": trace["route_limit"],
                }
                np.testing.assert_allclose(
                    scores[key], scores[choice], rtol=1e-12, atol=1e-12
                )
    return {
        "family": p.family,
        "preset": p.preset,
        "kind": kind,
        "resolution": resolution,
        "frames": base["frames"],
        "fingerprint": fields["neural"].diagnostics["operator"],
        "diagnostics": diagnostics,
        "actions": decisions,
        "scores": scores,
    }


def sweep(models: Path, groups: dict[str, Problem]) -> list[Record]:
    results = []
    for i, p in enumerate(groups.values(), 1):
        print(
            f"Checking set {i}/{len(groups)} · {p.preset}", file=sys.stderr, flush=True
        )
        for kind in MESHES:
            try:
                record = benchmark(models, p, kind)
            except (
                ValueError,
                ArithmeticError,
                RuntimeError,
                AssertionError,
                OSError,
            ) as exc:
                record = {
                    "family": p.family,
                    "preset": p.preset,
                    "kind": kind,
                    "error": repr(exc),
                }
                print(record, file=sys.stderr, flush=True)
            results.append(record)
    return results


def write_table(rows: list[Record], path: Path) -> None:
    """One row per run pair, including failed inputs in the denominator."""
    columns = ["family", "preset", "kind", "resolution", "frames", "fingerprint"]
    gates = ("input_gate", "agreement_gate")
    methods = ("cg", "dg", "neural", "noem", *gates)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                *columns,
                *(
                    f"{key}_{col}"
                    for key in gates
                    for col in ("limit", "value", "reason", "method")
                ),
                *(f"{key}_l2" for key in methods),
                "error",
            ]
        )
        for row in rows:
            values = [row.get(col) for col in columns]
            for key in gates:
                trace = row.get("diagnostics", {}).get(key, {})
                values.extend(trace.get(col) for col in ("limit", "value", "reason"))
                values.append(row.get("actions", {}).get(key))
            writer.writerow(
                [
                    *values,
                    *(row.get("scores", {}).get(key) for key in methods),
                    row.get("error"),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Benchmark all distinct preset physics on both mesh types.",
    )
    parser.add_argument(
        "--table", type=Path, help="Write a new CSV file with the --sweep results."
    )
    args = parser.parse_args()
    if args.table and not args.sweep:
        parser.error("--table requires --sweep")
    if args.table and args.table.exists():
        parser.error("Choose a new CSV file for --table.")
    rows = []
    for family in PDEBENCH_EQUATIONS:
        for kind in MESHES:
            row = query(args.models, family, kind)
            rows.append(row)
    groups: dict[str, Problem] = {}
    for filename in PRESETS:
        p = Problem.from_filename(filename, seed=910501)
        groups.setdefault(signature(p), p)
        plan = configure(
            {
                "workspace": "benchmarks",
                "problem": p.to_dict(),
                "methods": ["cg", "dg", "neural", "input_gate"],
                "routes": {"input_gate": {"limit": 2}},
            }
        )
        assert plan.cases[0] == p and plan.benchmark == Protocol("cg")
        assert local_model(args.models, p) is not None
    assert len(groups) == 85 and len(PRESETS) == 375
    data: Record = {
        "presets": len(PRESETS),
        "queries": rows,
        "configurations": len(groups),
    }
    if args.sweep:
        data["benchmarks"] = sweep(args.models, groups)
        if args.table:
            write_table(data["benchmarks"], args.table)
    print(json.dumps(data, sort_keys=True, allow_nan=False))
    if any("error" in r for r in data.get("benchmarks", [])):
        raise SystemExit("Some benchmark checks failed.")


if __name__ == "__main__":
    main()
