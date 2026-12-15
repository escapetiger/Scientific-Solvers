"""Bind three CPU operators, execute only the integration roster, or score offline."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import (
    binding,
    load_operator,
    run_case,
    verify_binding,
)
from scientific_solvers.development import ABLATIONS, PROFILES, assignments, draft
from scientific_solvers.stage1 import read_fields
from scientific_solvers.strategy import METHODS

ROOT = Path("research/contracts")


def write(path, value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, indent=2)
    with path.open("x") as stream:
        print(raw, file=stream)


def matrix():
    return draft(
        verify_binding(ROOT),
        ds.digest((ROOT / "test-definition-draft.json").read_bytes()),
    )


def order():
    yield from assignments("integration")
    yield from assignments("integration", stress=True)


def denied():
    count = 0
    for family in ds.BENCHMARKS:
        for profile in PROFILES:
            try:
                next(
                    read_fields(
                        Path("/unmounted"),
                        family,
                        "final_" + profile,
                        complete_sha256="0" * 64,
                    )
                )
            except PermissionError:
                count += 1
            else:
                raise RuntimeError("Held-out access should be denied")
    return count


def query(models, output):
    if Path("/data").exists() or Path(".local").exists():
        raise PermissionError("Use the documented isolated query environment")
    started = perf_counter()
    operators = {}
    costs = {}
    for family in ds.BENCHMARKS:
        before = perf_counter()
        operators[family] = load_operator(
            family, models / (family + ".pt"), contracts=ROOT
        )
        costs[family] = perf_counter() - before
    denial_count = denied()
    records = []
    for group, method, fault in order():
        family = group["benchmark"]
        record = run_case(
            family, ds.parameters(group), method, operators[family], intervention=fault
        )
        records.append({"group": group["group_id"], "query": record})
    for module in ("assessment", "validation", "physical_metrics", "outcomes"):
        if f"scientific_solvers.{module}" in sys.modules:
            raise RuntimeError("Unexpected offline import")
    ds.write_json(
        output,
        {
            "policy": verify_binding(ROOT),
            "denied": denial_count,
            "records": records,
            "load_seconds": costs,
            "elapsed_before_write": perf_counter() - started,
        },
    )
    print("Private queries", len(records), "denied test reads", denial_count)


def assess(source):
    from scientific_solvers.outcomes import observe, table

    data = ds.decode(source.read_bytes())
    if data["policy"] != verify_binding(ROOT) or data["denied"] != 12:
        raise ValueError("Missing runtime binding or denied access check")
    bundle = ds.decode((ROOT / "stage1-models.json").read_bytes())
    rows = []
    for (group, method, fault), record in zip(order(), data["records"], strict=True):
        raw = record["query"]
        if (group["group_id"], method, fault) != (
            record["group"],
            raw["method"],
            raw["intervention"],
        ):
            raise ValueError("Unpaired query")
        if (
            method != "classical"
            and raw["model_sha256"]
            != bundle["trials"][group["benchmark"]]["model_sha256"]
        ):
            raise ValueError("Artifact mismatch")
        row = observe(group, method, raw)
        if fault:
            expected = {
                "reject": "SUCCESS",
                "recover": "FAILED" if method == "no_fallback" else "SUCCESS",
                "exhaust": "FAILED",
                "timeout": "TIMED_OUT",
                "cancel": "CANCELLED",
            }[fault]
            if row["execution"] != expected or (
                fault in ("recover", "exhaust")
                and method == "hybrid"
                and not row["fallback"]
            ):
                raise ValueError("Incorrect fault handling")
            if expected != "SUCCESS" and (
                row["validation"] != "UNVERIFIED" or row["error"] is not None
            ):
                raise ValueError("Failed trial counted as measured")
        rows.append(row)
    summary = {}
    stress = {}
    for family in ds.BENCHMARKS:
        block = [r for r in rows if r["family"] == family]
        summary[family] = {}
        for method in METHODS + ABLATIONS:
            nominal = [
                r for r in block if r["method"] == method and r["intervention"] is None
            ]
            summary[family][method] = {
                profile: table(
                    [r for r in nominal if r["profile"] == profile], scheduled=2
                )
                for profile in PROFILES
            }
        subset = [r for r in block if r["intervention"]]
        stress[family] = table(subset, scheduled=12)
        if stress[family]["execution_failures"] != 8 or stress[family]["measured"] != 4:
            raise ValueError("Lost failed, cancelled or timed-out stress trials")
    signature = ds.digest(
        ds.encode(
            [
                {
                    k: r[k]
                    for k in (
                        "group",
                        "method",
                        "intervention",
                        "actions",
                        "field_sha256",
                        "execution",
                        "validation",
                        "error",
                        "subsolves",
                        "sweeps",
                    )
                }
                for r in rows
            ]
        )
    )
    return {
        "scope": "Development integration only, two new groups per family and profile",
        "matrix_sha256": ds.digest(ds.encode(matrix())),
        "policy": data["policy"],
        "denied": data["denied"],
        "records": len(rows),
        "record_sha256": ds.digest(source.read_bytes()),
        "signature_sha256": signature,
        "load_seconds": data["load_seconds"],
        "nominal": summary,
        "stress_dry_run": stress,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("bind")
    for mode in ("query", "score"):
        stage = sub.add_parser(mode)
        stage.add_argument("source", type=Path)
        stage.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "bind":
        write(ROOT / "hybrid-policy.json", binding(ROOT))
        write(ROOT / "matrix-draft.json", matrix())
    elif args.action == "query":
        query(args.source, args.output)
    else:
        report = assess(args.source)
        write(args.output, report)
        print(report["signature_sha256"], report["records"], report["denied"])
