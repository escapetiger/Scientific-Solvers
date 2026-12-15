"""Independently audit published intervals, pairing and retained-process projections."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np

from scientific_solvers import dataset as ds
from scientific_solvers.development import ABLATIONS, PROFILES
from scientific_solvers.strategy import METHODS
from study.evaluate import observations
from study.protocol import private_root, sha
from study.sandbox import read

type Key = tuple[str, ...]
type Table = dict[Key, dict[str, str]]
type Values = list[float | None]
type Vectors = dict[str, Values]
CHARGES = Path("research/rehearsal/lifecycle-inputs.json")
Q = (1, 10, 100, 1000, 10000, 100000, 1000000)
ROUTES = METHODS + ABLATIONS
METRICS = {
    "error_mean": ("error", None),
    "error_median": ("error", 0.5),
    "error_p95": ("error", 0.95),
    "warm_median_ms": ("warm_median_ms", 0.5),
    "warm_p95_ms": ("warm_median_ms", 0.95),
    "cold_median_ms": ("cold", 0.5),
    "cold_p95_ms": ("cold", 0.95),
    "first_use_median_ms": ("first", 0.5),
    "warm_mean_seconds": ("warm_mean_seconds", None),
}
DIFFERENCES = (
    "pass",
    "error",
    "warm_median_ms",
    "warm_mean_seconds",
    "direct",
    "corrected",
    "fallback",
    "subsolves",
    "sweeps",
    "correction_steps",
    "fallback_steps",
    "partition_steps",
)
COMPARISONS = (
    ("neural", "classical"),
    ("hybrid", "classical"),
    ("corrected", "classical"),
    ("hybrid", "neural"),
    ("hybrid", "corrected"),
    *((m, "hybrid") for m in ABLATIONS),
)


def _csv(path: Path, keys: Key) -> Table:
    with path.open(encoding="utf-8", newline="") as stream:
        values = list(csv.DictReader(stream))
    data = {tuple(r[k] for k in keys): r for r in values}
    if not values or len(data) != len(values):
        raise ValueError(f"Missing or duplicate identifiers in {path.name}")
    return data


def _check(actual: str, expected: float | None, context: str) -> float:
    """Compare reported values before formatting and preserve absence."""
    if expected is None:
        if actual != "":
            raise ValueError(f"Unexpected numeric entry in {context}")
        return 0
    if (
        not math.isfinite(expected)
        or not actual
        or not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError(
            f"Mismatch in {context}, expected {expected} and observed {actual}"
        )
    return abs(float(actual) - expected)


def indices(strata: list[str], seed: int) -> Any:
    """Uniform integer offsets within each stratum, retaining physical group identity."""
    random = np.random.default_rng(seed)
    selected = []
    for label in sorted(set(strata)):
        members = np.flatnonzero(np.asarray(strata) == label)
        positions = random.integers(len(members), size=(2000, len(members)))
        selected.append(members[positions])
    return np.column_stack(selected)


def _percentile(samples: Any, p: float) -> float:
    values = sorted(float(v) for v in samples)
    where = p * (len(values) - 1)
    i, j = int(where), math.ceil(where)
    return values[i] + (where - i) * (values[j] - values[i])


def check_interval(
    row: dict[str, str], values: Values, ix: Any, probability: float | None
) -> float:
    """Reconstruct each percentile with sorting and linear interpolation."""
    finite = [v for v in values if v is not None]
    if len(finite) != int(row["n"]):
        raise ValueError("Measured count changed")
    samples = np.array(values, dtype=float)[ix]
    counts = np.isfinite(samples).sum(axis=1)
    samples = samples[counts > 0]
    counts = counts[counts > 0]
    if int(row["valid_draws"]) != len(samples):
        raise ValueError("Changed bootstrap coverage")
    estimate = None
    low = high = None
    if finite:
        estimate = (
            fmean(finite) if probability is None else _percentile(finite, probability)
        )
    if len(finite) >= 2 and len(samples):
        if probability is None:
            curve = np.where(np.isfinite(samples), samples, 0.0).sum(axis=1) / counts
        else:
            samples.sort(axis=1)
            position = (counts - 1) * probability
            index = np.arange(len(samples))
            left = samples[index, position.astype(int)]
            right = samples[index, np.ceil(position).astype(int)]
            curve = left + (position - np.floor(position)) * (right - left)
        low, high = (_percentile(curve, q) for q in (0.025, 0.975))
    if "direction" in row:
        expected = (
            "insufficient"
            if low is None or high is None
            else "lower"
            if high < 0
            else "higher"
            if low > 0
            else "inconclusive"
        )
        if row["direction"] != expected:
            raise ValueError("Interval conclusion changed for " + str(row))
    return max(
        _check(row[k], x, row["metric"] + " " + k)
        for k, x in (
            ("value", estimate),
            ("interval_low", low),
            ("interval_high", high),
        )
    )


def _times(row: ds.Record) -> dict[str, float | None]:
    records = ds.obj(row["repeats"])
    warm = [
        ds.number(ds.obj(v)["seconds"])
        for k, v in records.items()
        if k.startswith("warm-") and ds.obj(v)["returned"]
    ]
    cold = ds.obj(records["cold"])["seconds"]
    init = None
    if cold is not None and all(
        row[name] is not None
        for name in ("binding_seconds", "startup_seconds", "load_seconds")
    ):
        init = 1000 * math.fsum(
            [
                ds.number(cold),
                *(
                    ds.number(row[k])
                    for k in ("binding_seconds", "startup_seconds", "load_seconds")
                ),
            ]
        )
    return {
        "warm_median_ms": 1000 * median(warm) if warm else None,
        "warm_mean_seconds": fmean(warm) if warm else None,
        "cold": None if init is None else 1000 * ds.number(cold),
        "first": init,
    }


def _values(rows: list[ds.Record]) -> Vectors:
    values: Vectors = {k: [] for k in (*DIFFERENCES, "cold", "first")}
    for row in rows:
        times = _times(row)
        for k, vector in values.items():
            if k in times:
                value = times[k]
            elif k == "pass":
                value = float(
                    row["validation"] == "PASS" and row["execution"] == "SUCCESS"
                )
            elif k in ("corrected", "fallback", "direct"):
                label = {
                    "corrected": "CORRECT",
                    "fallback": "FALLBACK",
                    "direct": "ACCEPT",
                }[k]
                value = float(
                    row["actions"] == [label]
                    if k == "direct"
                    else label in ds.items(row["actions"])
                )
            else:
                value = None if row[k] is None else ds.number(row[k])
            vector.append(value)
    return values


def _paired(a: Values, b: Values) -> Values:
    return [
        None if x is None or y is None else x - y for x, y in zip(a, b, strict=True)
    ]


def _cost(
    method: str,
    record: dict[str, str],
    times: Vectors,
    baseline: Vectors,
    fees: ds.Record,
    flagged: bool,
) -> str:
    costs = {
        "data": ds.number(fees["dataset_seconds"]) if method != "classical" else 0.0,
        "training": ds.number(fees["training_seconds"])
        if method != "classical"
        else 0.0,
        "calibration": ds.number(fees["calibration_seconds"])
        if method in ("hybrid", *ABLATIONS)
        else 0.0,
    }
    for k, v in costs.items():
        _check(record["charges_" + k], v, "one-time fee")
    complete = not flagged and all(
        None not in x[k]
        for x in (times, baseline)
        for k in ("first", "warm_mean_seconds")
    )
    if not complete:
        if (
            any(record["total_seconds_q" + str(n)] for n in Q)
            or any(
                record.get(k, "")
                for k in (
                    "crossing",
                    "warm_seconds",
                    "first_total_seconds",
                    "savings_per_query",
                    "both_meet_all",
                )
            )
            or record["reason"] != "Incomplete or discrepant worker data"
        ):
            raise ValueError("Suppressed projection was reintroduced")
        return "suppressed"

    def average(data: Vectors, k: str) -> float:
        return fmean(v for v in data[k] if v is not None)

    first = average(times, "first") / 1000 + math.fsum(costs.values())
    start = first - average(baseline, "first") / 1000
    warm = average(times, "warm_mean_seconds")
    saving = average(baseline, "warm_mean_seconds") - warm
    _check(record["warm_seconds"], warm, "warm unit cost")
    _check(record["first_total_seconds"], first, "first total")
    _check(record["savings_per_query"], saving, "per query saving")
    for n in Q:
        _check(record["total_seconds_q" + str(n)], first + (n - 1) * warm, f"Q={n}")
    quality = all(v == 1.0 for x in (times, baseline) for v in x["pass"])
    if str(quality) != record["both_meet_all"]:
        raise ValueError("Incompatible quality condition")
    expected_reason = (
        "arithmetic cost only"
        if not quality
        else "estimated crossover"
        if saving > 0
        else "no sustained online saving"
    )
    if record["reason"] != expected_reason:
        raise ValueError(
            "Cost interpretation differs from the quality and saving conditions"
        )
    if saving <= 0:
        if record["crossing"]:
            raise ValueError("Unsupported finite crossover")
        return "no saving"
    n = int(record["crossing"])
    if (
        n < 1
        or start - (n - 1) * saving > 1e-10
        or (n > 1 and start - (n - 2) * saving <= 0)
    ):
        raise ValueError("Crossover is not the first integer with sustained savings")
    return "qualified" if quality else "arithmetic"


def crosscheck(root: Path, digest: str, export: Path) -> ds.Record:
    pilot = read(root / "freeze.json")["scope"] == "pilot"
    folder = root / ("assessed" if pilot else "assessment")
    rows = observations(root, digest, folder)
    index = read(export / "index.json")
    files = ds.obj(index["files"])
    if (
        index["freeze_sha256"] != digest
        or index["observations_sha256"] != sha(folder / "observations.jsonl")
        or index["summary_sha256"] != sha(folder / "summary.json")
        or any(
            sha(export / key) != files[key]
            for key in ("cost.csv", "estimates.csv", "effects.csv", "timing.csv")
        )
    ):
        raise ValueError("Invalid input to independent cost and interval audit")
    fees = ds.obj(read(CHARGES)["families"])
    keys = ("family", "profile", "method")
    cost = _csv(export / "cost.csv", keys)
    timing = _csv(export / "timing.csv", keys)
    estimates = _csv(export / "estimates.csv", (*keys, "metric"))
    effects = _csv(
        export / "effects.csv", ("family", "profile", "left", "right", "metric")
    )
    coverage: dict[str, Counter[str]] = {m: Counter() for m in ROUTES}
    suppressed = []
    largest = 0.0
    stage_delta = 0.0
    counts: Counter[str] = Counter()
    profiles = list(PROFILES[:2] if pilot else PROFILES)
    cells = len(ds.BENCHMARKS) * len(profiles) * len(ROUTES)
    if (
        len(cost) != cells
        or len(timing) != cells
        or len(estimates) != cells * len(METRICS)
        or len(effects)
        != len(ds.BENCHMARKS) * len(profiles) * len(COMPARISONS) * len(DIFFERENCES)
    ):
        raise ValueError("Missing or unexpected exported rows")
    for fi, f in enumerate(ds.BENCHMARKS):
        for pi, p in enumerate(profiles):
            group = [
                r
                for r in rows
                if r["intervention"] is None and r["family"] == f and r["profile"] == p
            ]
            blocks = {m: [r for r in group if r["method"] == m] for m in ROUTES}
            sequence = [(x["group"], x["stratum"]) for x in blocks["classical"]]
            if (
                len(sequence) != (1 if pilot else 64)
                or len({identity for identity, _ in sequence}) != len(sequence)
                or any(
                    [(x["group"], x["stratum"]) for x in block] != sequence
                    for block in blocks.values()
                )
            ):
                raise ValueError("Group pairing changed")
            ix = indices(
                [ds.text(pair[1]) for pair in sequence], 20261218 + 4 * fi + pi
            )
            vectors = {m: _values(block) for m, block in blocks.items()}
            for m, trace in vectors.items():
                for label, (field, q) in METRICS.items():
                    delta = check_interval(
                        estimates[f, p, m, label], trace[field], ix, q
                    )
                    largest = max(largest, delta)
                flagged = any(r["flags"] for r in blocks[m] + blocks["classical"])
                result = _cost(
                    m,
                    cost[f, p, m],
                    trace,
                    vectors["classical"],
                    ds.obj(fees[f]),
                    flagged,
                )
                coverage[m][result] += 1
                if result == "suppressed":
                    suppressed.append("/".join((f, p, m)))
                stage_sum = math.fsum(
                    float(v)
                    for k, v in timing[f, p, m].items()
                    if k.startswith("stage_mean_seconds_") and v
                )
                observed = [v for v in trace["warm_mean_seconds"] if v is not None]
                if observed:
                    if not math.isfinite(stage_sum):
                        raise ValueError("Non-finite exclusive stage time")
                    stage_delta = max(stage_delta, abs(stage_sum - fmean(observed)))
                    if stage_delta > 1e-10:
                        raise ValueError(
                            "Exclusive stages do not reproduce the warm mean"
                        )
            for left, right in COMPARISONS:
                for metric in DIFFERENCES:
                    a = vectors[left][metric]
                    b = vectors[right][metric]
                    effect = effects[f, p, left, right, metric]
                    delta = check_interval(
                        effect,
                        _paired(a, b),
                        ix,
                        0.5 if metric == "warm_median_ms" else None,
                    )
                    counts[effect["direction"]] += 1
                    largest = max(largest, delta)
    if counts != index["effect_directions"]:
        raise ValueError("Exposure of inconclusive results changed")
    return {
        "freeze_sha256": digest,
        "scope": index["scope"],
        "export_sha256": sha(export / "index.json"),
        "script_sha256": sha(Path(__file__)),
        "charges_sha256": sha(CHARGES),
        "reduction": "Independent integer sampling within strata and sorted order statistics. All scheduled pairs enter pass contrasts.",
        "draws_per_cell": 2000,
        "estimates": len(estimates),
        "paired_metrics": len(effects),
        "largest_absolute_difference_across_metrics": largest,
        "maximum_stage_balance_difference_seconds": stage_delta,
        "directions": dict(counts),
        "cost_cells": len(cost),
        "query_counts": list(Q),
        "lifecycle": {m: dict(v) for m, v in coverage.items()},
        "suppressed": suppressed,
        "note": "Qualified requires a finite crossover with full observed attainment on both routes. It conveys no population guarantee.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--preview")
    parser.add_argument("--output", default="crosscheck")
    args = parser.parse_args()
    base = private_root(args.study)
    if not args.output.isidentifier() or (
        args.preview is not None
        and (
            Path(args.preview).name != args.preview
            or not args.preview.startswith("preview-")
        )
    ):
        parser.error("Use a study child name or preview-*")
    data = base / args.preview if args.preview else Path("research/rehearsal/results")
    review = crosscheck(base, args.digest, data)
    result = base / (args.output + ".json")
    ds.write_json(result, review)
    print(
        sha(result),
        review["estimates"],
        "estimates,",
        review["paired_metrics"],
        "paired metrics,",
        review["suppressed"],
        "suppressed",
    )
