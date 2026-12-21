"""Verify every expected call, then measure detached fields outside the solver."""

import argparse
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from matrix import POLICY, binding, groups, key, schedule
from scientific_solvers.outcomes import table
from scientific_solvers.physical_metrics import grade, measure_physical

from scientific_solvers import dataset as ds


def checked_calls(root, directory):
    meta = ds.decode((directory / "plan.json").read_bytes())
    finish = ds.decode((directory / "done.json").read_bytes())
    raw = (directory / "calls.jsonl").read_bytes()
    if meta["source"] != binding() or ds.digest(raw) != finish["records"]:
        raise ValueError("Source or observation record changed")
    policy_bytes = (root / "gate/policy.json").read_bytes()
    if ds.digest(policy_bytes) != POLICY or meta["policy"] != POLICY:
        raise ValueError("Wrong calibration")
    policy = ds.decode(policy_bytes)
    plan = groups(root / "groups", meta["split"])
    if ds.digest(ds.encode(plan)) != meta["roster"]:
        raise ValueError("Unexpected group identity")
    rows = [json.loads(s) for s in raw.splitlines()]
    if meta["scheduled"] != len(rows) or finish["count"] != len(rows):
        raise ValueError("Wrong scheduled denominator")
    expected = [(g, *entry) for g in plan for entry in schedule(g, meta["experiment"])]
    for (g, route, repeat, fault), r in zip(expected, rows, strict=True):
        if key(g, route, repeat, fault) != (
            r["group"],
            r["route"],
            r["repeat"],
            r["intervention"],
        ) or any(g[k] != r[k] for k in ("family", "profile", "index")):
            raise ValueError("Missing, changed or repeated query")
        f = r["family"]
        model = (
            None
            if route == "classical"
            else meta["old"][f]
            if route == "prior"
            else policy[f]["model"]
        )
        if model != r["model"] or (r["execution"] == "SUCCESS") != (
            r["field"] is not None
        ):
            raise ValueError("Mismatched model or field")
        if (
            route == "hybrid"
            and r["execution"] == "SUCCESS"
            and (
                not r["accepted"]
                or r["cutoff"] != policy[f]["cutoff"]
                or (r["direct"] and r["profile"] != "id")
            )
        ):
            raise ValueError("Wrong policy decision")
        if not isclose(
            sum(r["stages"].values()) + r["other_seconds"] + r["adapter_seconds"],
            r["seconds"],
            rel_tol=0,
            abs_tol=1e-10,
        ):
            raise ValueError("Exclusive stage times do not reconcile")
        yield g, r


def measurement(family, p, field):
    result = measure_physical(family, p, field)
    expected = [] if family == "poisson" else [0.0, 0.0625, 0.125, 0.25]
    if result["times"] != expected:
        raise ValueError("Required time missing")
    for e, n, r in zip(
        result["absolute"], result["norm"], result["relative"], strict=True
    ):
        if not (isfinite(e) and isfinite(n) and e >= 0 and n >= 0) or r != (
            e / n if n > 1e-12 else None
        ):
            raise ValueError("Wrong physical normalization")
    return result


def assess(r, metrics):
    family = r["family"]
    limit = 0.05 if r["profile"] == "id" else 0.10
    success = r["execution"] == "SUCCESS"
    if not success and metrics is not None:
        raise ValueError("Failed query cannot return a measured field")
    disposition = grade(family, metrics, limit)
    error = None
    if metrics is not None:
        relative = metrics["relative"]
        if None in relative and disposition != "FAIL":
            disposition = "UNVERIFIED"
        scored = relative if family == "poisson" else relative[1:]
        error = None if None in scored else max(scored)
        if error != metrics["primary"]:
            raise ValueError("Misreported worst checkpoint")
    return dict(
        r,
        limit=limit,
        metrics=metrics,
        error=error,
        validation=disposition,
        passed=success and disposition == "PASS",
    )


def evaluate(root, directory, dest):
    start = perf_counter()
    seen = {}
    groups_by_cell = defaultdict(list)
    repeat_mismatches = 0
    worst_quad = 0.0
    n = 0
    with dest.open("xb") as file:
        for g, r in checked_calls(root, directory):
            family = g["family"]
            pair = (r["group"], r["route"], r["intervention"])
            signature = [r[k] for k in ("execution", "runtime", "actions", "field")]
            previous = seen.get(pair)
            if previous is not None and signature == previous[0]:
                metrics = previous[1]
            else:
                if previous is not None:
                    repeat_mismatches += 1
                metrics = None
                if r["field"] is not None:
                    data = (directory / "fields" / ds._hash(r["field"])).read_bytes()
                    if ds.digest(data) != r["field"]:
                        raise ValueError("Changed field")
                    metrics = measurement(family, g["parameters"], json.loads(data))
                    worst_quad = max(worst_quad, metrics["quadrature_difference"])
                if previous is None:
                    seen[pair] = (signature, metrics)
            record = assess(r, metrics)
            file.write(ds.encode(record))
            groups_by_cell[
                family, r["profile"], r["route"], r["repeat"], r["intervention"]
            ].append(record)
            n += 1
    print(
        "Scores",
        n,
        "repeat changes",
        repeat_mismatches,
        "max quadrature gap",
        worst_quad,
        "seconds",
        perf_counter() - start,
    )
    print(
        "Execution",
        dict(Counter(r["execution"] for rows in groups_by_cell.values() for r in rows)),
    )
    for index, rows in groups_by_cell.items():
        stats = table(rows, scheduled=len(rows))
        if index[3] == 0:
            timing = round(median(r["seconds"] for r in rows) * 1000, 3)
            print(
                *index[:3],
                index[4] or "",
                stats["pass"],
                "of",
                len(rows),
                "peak",
                stats["max_relative_error"],
                "ms",
                timing,
                "direct",
                stats["direct"],
                "correct",
                stats["corrections"],
                "fallback",
                stats["fallbacks"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("calls", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.calls, args.output)
