"""Rebuild cell results from a full numerical replay and reconcile the frozen tables."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from scientific_solvers import dataset as ds
from study.evaluate import observations
from study.protocol import private_root, sha, verify
from study.replay import _unavailable
from study.sandbox import read

type Key = tuple[str, str, str]
type Records = list[ds.Record]
TOLERANCE = 1e-8


def _key(item: ds.Record) -> Key:
    return ds.text(item["family"]), ds.text(item["profile"]), ds.text(item["method"])


def _distance(prior: object, current: object, tol: float) -> float | None:
    if prior is None or current is None:
        if prior is current:
            return None
        raise ValueError("Measured coverage changed")
    delta = abs(ds.number(prior) - ds.number(current))
    if delta > tol:
        raise ValueError("Reported error changed beyond tolerance")
    return delta


def _quantities(rows: Records) -> ds.Record:
    errors = sorted(ds.number(r["error"]) for r in rows if r["error"] is not None)
    if not errors:
        return {
            name: None for name in ("error_mean", "error_median", "error_p95", "worst")
        }
    fraction, whole = math.modf(0.95 * (len(errors) - 1))
    i = int(whole)
    p95 = (1 - fraction) * errors[i] + fraction * errors[min(i + 1, len(errors) - 1)]
    return {
        "error_mean": fmean(errors),
        "error_median": median(errors),
        "error_p95": p95,
        "worst": errors[-1],
    }


def _outcome(before: ds.Record, after: ds.Record, gap: ds.Record | None) -> ds.Record:
    """Only the failure preserved in the original chain can fill a skipped row."""
    if gap is not None:
        if after != gap:
            raise ValueError("Skipped primary changed or replaced")
        return {
            "execution": before["execution"],
            "validation": "UNVERIFIED",
            "error": None,
        }
    if (
        "comparison" in after
        or after["issues"]
        or any(
            before[key] != after[key]
            for key in (
                "unit",
                "group",
                "method",
                "family",
                "profile",
                "intervention",
                "execution",
                "actions",
                "validation",
            )
        )
    ):
        raise ValueError("Replay assignment, action or status mismatch")
    delta = _distance(before["error"], after["error"], TOLERANCE)
    if (
        delta != after["scalar_max_abs"]
        or (after["field_sha256"] is None) != (before["field_sha256"] is None)
        or after["identical"] is not (before["field_sha256"] == after["field_sha256"])
        or (after["field_sha256"] is None) != (after["field_max_abs"] is None)
        or (
            after["field_sha256"] is not None
            and after["identical"]
            and after["field_max_abs"] != 0.0
        )
    ):
        raise ValueError("Invalid replay discrepancy")
    if after["field_sha256"] is not None:
        ds._hash(after["field_sha256"])
        if ds.number(after["field_max_abs"]) < 0:
            raise ValueError("Negative field discrepancy")
    return after


def verify_cell(committed: ds.Record, rows: Records, skipped: int) -> ds.Record:
    """Recompute all four primary error summaries with the original failure denominator."""
    n = len(rows)
    status = Counter(ds.text(row["execution"]) for row in rows)
    validated = Counter(ds.text(row["validation"]) for row in rows)
    measured = sum(r["error"] is not None for r in rows)
    quality = ds.obj(committed["pass"])
    if (
        not n
        or n != committed["n"]
        or n != quality["denominator"]
        or quality["count"] != validated["PASS"]
        or quality["fraction"] != validated["PASS"] / n
        or committed["unverified"] != validated["UNVERIFIED"]
        or committed["misses"] != validated["FAIL"]
        or committed["failed"] != n - status["SUCCESS"]
        or committed["execution"] != dict(status)
        or validated["PASS"] + validated["FAIL"] + validated["UNVERIFIED"] != n
        or not 0 <= skipped <= validated["UNVERIFIED"]
        or any(r["validation"] == "PASS" and r["execution"] != "SUCCESS" for r in rows)
    ):
        raise ValueError("Replayed execution or attainment totals changed")
    differences = {}
    for key, current in _quantities(rows).items():
        if key == "worst":
            prior = committed[key]
        else:
            measurement = ds.obj(committed[key])
            if measurement["n"] != measured:
                raise ValueError("Inconsistent error denominator")
            prior = measurement["value"]
        differences[key] = _distance(prior, current, TOLERANCE)
    return {
        "scheduled": n,
        "replayed": n - skipped,
        "skipped": skipped,
        "passed": validated["PASS"],
        "missed": validated["FAIL"],
        "unverified": validated["UNVERIFIED"],
        "measured": measured,
        "absolute_differences": differences,
    }


def reconcile(source: Path, replay: Path, digest: str) -> ds.Record:
    head, _, plan = verify(source, digest, host_required=False)
    assessed = source / ("assessed" if head["scope"] == "pilot" else "assessment")
    prior = observations(source, digest, assessed)
    report = read(assessed / "summary.json")
    record = read(replay / "replay.json")
    matrix = ds.obj(record["matrix"])
    results = replay / "differences.jsonl"
    if (
        record["freeze_sha256"] != digest
        or record["scope"] != head["scope"]
        or record["full"] is not True
        or record["section"] != "all"
        or record["unresolved"]
        or record["official_labels"] is not False
        or record["approval"] is not None
        or record["client_witness"] is not None
        or matrix["mode"] != "all"
        or matrix["issues"]
        or matrix["summary_sha256"] != sha(assessed / "summary.json")
        or matrix["differences_sha256"] != sha(results)
        or matrix["source_sha256"] != head["source_sha256"]
        or head["units"] != matrix["accounted"]
        or report["observations_sha256"] != sha(assessed / "observations.jsonl")
        or report["freeze_sha256"] != digest
        or any(
            (replay / (k + ".json")).read_bytes() != ds.encode(record[k])
            for k in ("tests", "examples", "demo", "references", "matrix")
        )
    ):
        raise ValueError("Incomplete or unrelated numerical replay")
    grouped: dict[Key, Records] = defaultdict(list)
    skipped: Counter[Key] = Counter()
    gaps = []
    actual = []
    nominal: Counter[str] = Counter()
    injected: Counter[str] = Counter()
    with results.open("rb") as stream:
        for entry, before, line in zip(plan, prior, stream, strict=True):
            after = ds.obj(ds.decode(line))
            gap = _unavailable(source, before, entry)
            outcome = _outcome(before, after, gap)
            cell = _key(before)
            stress = entry["intervention"] is not None
            if gap is not None:
                gaps.append(gap)
                if not stress:
                    skipped[cell] += 1
            else:
                actual.append(after)
                if stress:
                    injected[ds.text(after["execution"])] += 1
                else:
                    nominal[ds.text(after["validation"])] += 1
            if not stress:
                grouped[cell].append(outcome)
    fields = [r for r in actual if r["field_sha256"] is not None]
    if (
        matrix["skipped"] != gaps
        or matrix["fields"] != len(fields)
        or matrix["byte_identical_fields"]
        != sum(r["identical"] is True for r in fields)
        or matrix["nominal_validation"] != dict(nominal)
        or matrix["nominal"] != nominal.total()
        or matrix["stress_execution"] != dict(injected)
        or matrix["interventions"] != injected.total()
        or matrix["max_field_difference"]
        != max((ds.number(r["field_max_abs"]) for r in fields), default=None)
        or matrix["max_scalar_difference"]
        != max(
            (
                ds.number(r["scalar_max_abs"])
                for r in actual
                if r["scalar_max_abs"] is not None
            ),
            default=None,
        )
    ):
        raise ValueError("Replayed matrix totals changed")
    cells = ds.rows(report["cells"])
    if len(cells) != len(grouped) or set(map(_key, cells)) != set(grouped):
        raise ValueError("Missing or repeated replay cell")
    verified = {
        "/".join(k): verify_cell(c, grouped[k], skipped[k])
        for c in cells
        for k in [_key(c)]
    }
    return {
        "scope": head["scope"],
        "freeze_sha256": digest,
        "script_sha256": sha(Path(__file__)),
        "replay_sha256": sha(replay / "replay.json"),
        "summary_sha256": matrix["summary_sha256"],
        "differences_sha256": matrix["differences_sha256"],
        "scheduled_units": matrix["accounted"],
        "replayed_units": len(actual),
        "skipped_units": [r["unit"] for r in gaps],
        "stress_replayed": dict(injected),
        "cells": verified,
        "maximum_aggregate_difference": max(
            (
                ds.number(d)
                for item in verified.values()
                for d in ds.obj(item["absolute_differences"]).values()
                if d is not None
            ),
            default=None,
        ),
        "criterion": "Exact recorded actions, execution, validation and coverage. Primary error and each error statistic within 1e-8. Missing original outcomes stay unverified. Shared-worker replay timings excluded.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("replay")
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    base = private_root(args.replay)
    evidence = reconcile(private_root(args.source), base, args.digest)
    output = base / "reconciliation.json"
    ds.write_json(output, evidence)
    print(
        sha(output),
        len(ds.obj(evidence["cells"])),
        "cells,",
        evidence["replayed_units"],
        "replayed,",
        evidence["skipped_units"],
        "skipped, max difference",
        evidence["maximum_aggregate_difference"],
    )
