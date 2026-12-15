"""Predeclared descriptive statistics and paired group bootstrap for the rehearsal."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from scientific_solvers import dataset as ds
from scientific_solvers.development import ABLATIONS, PROFILES
from scientific_solvers.strategy import METHODS
from scientific_solvers.validation import wilson
from study.charges import cost_inputs
from study.driver import _publish
from study.evaluate import observations
from study.protocol import private_root, sha
from study.sandbox import read

SEED = 20261218
DRAWS = 2000
METHOD_ORDER = METHODS + ABLATIONS
CONTRASTS = (
    ("neural", "classical"),
    ("corrected", "classical"),
    ("hybrid", "classical"),
    ("hybrid", "neural"),
    ("hybrid", "corrected"),
    *((m, "hybrid") for m in ABLATIONS),
)
COUNTS = (1, 10, 100, 1000, 10000, 100000, 1000000)


def resample(strata: list[str], seed: int, draws: int = DRAWS) -> Any:
    """Hold stratum counts fixed and resample physical groups with replacement."""
    if not strata or type(draws) is not int or draws < 1:
        raise ValueError("Nonempty strata and positive repetitions required")
    rng = np.random.default_rng(seed)
    blocks = []
    for name in sorted(set(strata)):
        idx = [i for i, k in enumerate(strata) if k == name]
        blocks.append(rng.choice(idx, (draws, len(idx)), replace=True))
    return np.concatenate(blocks, axis=1)


def _mean(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _values(rows: list[ds.Record], key: str) -> list[float]:
    return [ds.number(r[key]) for r in rows if r.get(key) is not None]


def _aggregate(values: Any, q: float | None) -> Any:
    if np.isfinite(values).all():
        if q is None:
            return np.mean(values, axis=-1)
        return np.quantile(values, q, axis=-1, method="linear")
    valid = np.isfinite(values).any(axis=-1)
    result = np.full(values.shape[:-1], np.nan)
    if np.any(valid):
        result[valid] = (
            np.nanmean(values[valid], axis=-1)
            if q is None
            else np.nanquantile(values[valid], q, axis=-1, method="linear")
        )
    return result


def estimate(
    series: list[float | None], indices: Any, q: float | None = None
) -> ds.Record:
    """Percentile interval on measured groups. Expose missing and empty draws."""
    values = np.asarray(series, dtype=np.float64)
    if (
        values.ndim != 1
        or not len(values)
        or indices.shape[1] != len(values)
        or np.isinf(values).any()
    ):
        raise ValueError("Invalid group series")
    measured = values[np.isfinite(values)]
    item: ds.Record = {
        "n": int(len(measured)),
        "value": None,
        "interval": None,
        "valid_draws": 0,
    }
    if not measured.size:
        return item
    point = float(_aggregate(measured, q))
    draws = _aggregate(values[indices], q)
    draws = draws[np.isfinite(draws)]
    item.update(value=point, valid_draws=int(len(draws)))
    if len(measured) >= 2 and len(draws) > 0:
        item["interval"] = np.quantile(draws, [0.025, 0.975], method="linear").tolist()
    return item


def _numeric(row: ds.Record, key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool):
        return float(value)
    return None if value is None else ds.number(value)


def _column(rows: list[ds.Record], key: str, scale: float = 1.0) -> list[float | None]:
    return [v * scale if (v := _numeric(r, key)) is not None else None for r in rows]


def _rate(count: int, total: int) -> ds.Record:
    return {
        "count": count,
        "denominator": total,
        "fraction": count / total if total else None,
        "wilson": wilson(count, total) if total else None,
    }


def _cold(r: ds.Record, full: bool) -> float | None:
    repeat = ds.obj(ds.obj(r["repeats"])["cold"])
    cold = _numeric(repeat, "seconds")
    if cold is None or any(
        r[k] is None for k in ("startup_seconds", "binding_seconds", "load_seconds")
    ):
        return None
    return cold + (
        sum(
            ds.number(r[k])
            for k in ("startup_seconds", "binding_seconds", "load_seconds")
        )
        if full
        else 0.0
    )


def _stages(rows: list[ds.Record]) -> ds.Record:
    groups = []
    for r in rows:
        times = []
        for repeat, item in ds.obj(r["repeats"]).items():
            detail = ds.obj(item)
            if not repeat.startswith("warm-") or not detail["returned"]:
                continue
            stages = {k: ds.number(v) for k, v in ds.obj(detail["stages"]).items()}
            stages["adapter"] = ds.number(detail["adapter_seconds"])
            stages["other"] = ds.number(detail["other_seconds"])
            if abs(math.fsum(stages.values()) - ds.number(detail["seconds"])) > 1e-10:
                raise ValueError("Wrong exclusive stage balance")
            times.append(stages)
        if times:
            groups.append(
                {
                    k: sum(s.get(k, 0.0) for s in times) / len(times)
                    for k in set().union(*(s.keys() for s in times))
                }
            )
    return {
        k: math.fsum(t.get(k, 0.0) for t in groups) / len(groups)
        for k in sorted(set().union(*(s.keys() for s in groups)))
    }


def _checkpoints(rows: list[ds.Record]) -> list[ds.Record]:
    frames = [ds.obj(r["metrics"]) for r in rows if r["metrics"] is not None]
    if not frames:
        return []
    times = ds.items(frames[0]["times"]) or [None]
    summaries = []
    for i, t in enumerate(times):
        out: ds.Record = {"time": t}
        for key in ("absolute", "norm", "relative", "fluctuation_relative"):
            values = [
                ds.number(ds.items(m[key])[i])
                for m in frames
                if ds.items(m[key])[i] is not None
            ]
            out[key] = {
                "measured": len(values),
                "mean": _mean(values),
                "max": max(values, default=None),
            }
        summaries.append(out)
    return summaries


def cell(rows: list[ds.Record], indices: Any) -> ds.Record:
    size = len(rows)
    if (
        not rows
        or len({r["group"] for r in rows}) != size
        or any(r["intervention"] for r in rows)
    ):
        raise ValueError("One nominal observation per independent group required")
    passed = sum(
        r["execution"] == "SUCCESS" and r["validation"] == "PASS" for r in rows
    )
    accepted = sum(bool(r["accepted"]) for r in rows)
    direct = sum(bool(r["direct"]) for r in rows)
    false = sum(r["validation"] == "FAIL" and bool(r["accepted"]) for r in rows)
    direct_false = sum(r["validation"] == "FAIL" and bool(r["direct"]) for r in rows)
    miss = sum(r["validation"] == "FAIL" for r in rows)
    unknown = sum(r["validation"] == "UNVERIFIED" for r in rows)
    executions = Counter(ds.text(r["execution"]) for r in rows)
    if passed + miss + unknown != size:
        raise ValueError("Inconsistent status accounting")
    errors = _column(rows, "error")
    warm = _column(rows, "warm_median", 1000.0)
    cold = [None if (c := _cold(r, False)) is None else 1000 * c for r in rows]
    startup = [None if (c := _cold(r, True)) is None else 1000 * c for r in rows]
    repeated = [ds.obj(trial) for r in rows for trial in ds.obj(r["repeats"]).values()]
    work = [ds.obj(r["work"]) for r in rows]
    labels = (
        "sweeps",
        "subsolves",
        "correction_steps",
        "fallback_steps",
        "partition_steps",
        "shared_flux_weight",
    )
    keys = (
        "cg_iterations",
        "discarded",
        "max_mass_drift",
        "cell_balance",
        "max_block_imbalance",
        "max_energy_growth",
        "max_face_jump",
        "max_balance",
        "cfl",
        "steps",
        "proposal_jump",
        "final_energy_ratio",
        "interface_seconds",
        "provider_seconds",
    )
    diagnostics = {
        k: {"mean": _mean(_values(work, k)), "max": max(_values(work, k), default=None)}
        for k in keys
        if _values(work, k)
    }
    ratios = [
        ds.number(m["weighted_ratio"])
        for r in rows
        if r["metrics"] is not None
        and (m := ds.obj(r["metrics"]))["weighted_ratio"] is not None
    ]
    return {
        "n": size,
        "pass": _rate(passed, size),
        "misses": miss,
        "unverified": unknown,
        "execution": dict(executions),
        "repeated_execution": dict(Counter(ds.text(r["execution"]) for r in repeated)),
        "failed": size - executions["SUCCESS"],
        "discrepancies": sum(bool(r["flags"]) for r in rows),
        "worst": max(_values(rows, "error"), default=None),
        "error_mean": estimate(errors, indices),
        "error_median": estimate(errors, indices, 0.5),
        "error_p95": estimate(errors, indices, 0.95),
        "max_weighted_ratio": max(ratios, default=None),
        "checkpoints": _checkpoints(rows),
        "direct": _rate(direct, size),
        "accepted": accepted,
        "false_per_query": _rate(false, size),
        "false_per_accepted": _rate(false, accepted),
        "false_per_direct": _rate(direct_false, direct),
        "accepted_missing": sum(
            bool(r["accepted"]) and r["validation"] == "UNVERIFIED" for r in rows
        ),
        "corrections": sum(bool(r["corrected"]) for r in rows),
        "fallbacks": sum(bool(r["fallback"]) for r in rows),
        "warm_median_ms": estimate(warm, indices, 0.5),
        "warm_p95_ms": estimate(warm, indices, 0.95),
        "warm_mean_seconds": estimate(_column(rows, "warm_mean"), indices),
        "cold_median_ms": estimate(cold, indices, 0.5),
        "cold_p95_ms": estimate(cold, indices, 0.95),
        "first_use_median_ms": estimate(startup, indices, 0.5),
        "first_use_seconds_mean": _mean([t / 1000 for t in startup if t is not None]),
        "setup_seconds": {
            k: _mean(_values(rows, k))
            for k in (
                "startup_seconds",
                "binding_seconds",
                "load_seconds",
                "process_seconds",
            )
        },
        "serialization_mean_seconds": _mean(_values(repeated, "serialization_seconds")),
        "stage_mean_seconds": _stages(rows),
        "peak_bytes": max(_values(rows, "peak_bytes")),
        "work": {k: _mean(_values(rows, k)) for k in labels},
        "diagnostics": diagnostics,
    }


def _direction(interval: ds.Record) -> str:
    if interval["interval"] is None:
        return "insufficient"
    low, high = map(ds.number, ds.items(interval["interval"]))
    if high < 0:
        return "lower"
    if low > 0:
        return "higher"
    return "inconclusive"


def paired(left: list[ds.Record], right: list[ds.Record], indices: Any) -> ds.Record:
    """Left minus right. Keep all groups in pass contrasts regardless of coverage."""
    if [r["group"] for r in left] != [r["group"] for r in right] or not left:
        raise ValueError("Unpaired cases")

    def difference(key: str, scale: float = 1.0, q: float | None = None) -> ds.Record:
        a, b = _column(left, key, scale), _column(right, key, scale)
        return estimate(
            [
                x - y if x is not None and y is not None else None
                for x, y in zip(a, b, strict=True)
            ],
            indices,
            q,
        )

    output: ds.Record = {}
    for k in (
        "error",
        "direct",
        "corrected",
        "fallback",
        "subsolves",
        "sweeps",
        "correction_steps",
        "fallback_steps",
        "partition_steps",
    ):
        output[k] = difference(k)
    output["warm_median_ms"] = difference("warm_median", 1000.0, 0.5)
    output["warm_mean_seconds"] = difference("warm_mean")
    output["pass"] = estimate(
        [
            float(a["validation"] == "PASS") - float(b["validation"] == "PASS")
            for a, b in zip(left, right, strict=True)
        ],
        indices,
    )
    output["directions"] = {k: _direction(ds.obj(item)) for k, item in output.items()}
    return output


def crossing(first_difference: float, mean_difference: float) -> int | None:
    """First integer count with lower or equal total cost under sustained savings."""
    if not math.isfinite(mean_difference) or not math.isfinite(first_difference):
        raise ValueError("Non-finite cost")
    if mean_difference >= 0:
        return None
    return 1 + max(0, math.ceil(first_difference / (-mean_difference)))


def lifecycle(
    data: ds.Record, method: str, summary: ds.Record, baseline: ds.Record
) -> ds.Record:
    fees = {"data": 0.0, "training": 0.0, "calibration": 0.0}
    if method != "classical":
        fees["data"] = ds.number(data["dataset_seconds"])
        fees["training"] = ds.number(data["training_seconds"])
        if method not in ("neural", "corrected"):
            fees["calibration"] = ds.number(data["calibration_seconds"])
    online = ds.obj(summary["warm_mean_seconds"])
    ref = ds.obj(baseline["warm_mean_seconds"])
    complete = (
        online["n"] == summary["n"]
        and ref["n"] == baseline["n"]
        and all(s["first_use_seconds_mean"] is not None for s in (summary, baseline))
    )
    if not complete or summary["discrepancies"] or baseline["discrepancies"]:
        return {
            "charges": fees,
            "costs": None,
            "crossing": None,
            "reason": "Incomplete or discrepant worker data",
        }
    first = math.fsum(fees.values()) + ds.number(summary["first_use_seconds_mean"])
    start = first - ds.number(baseline["first_use_seconds_mean"])
    mean = ds.number(online["value"])
    saving = ds.number(ref["value"]) - mean
    n = crossing(start, -saving)
    qualified = (
        ds.obj(summary["pass"])["fraction"] == 1.0
        and ds.obj(baseline["pass"])["fraction"] == 1.0
    )
    return {
        "charges": fees,
        "first_total_seconds": first,
        "warm_seconds": mean,
        "savings_per_query": saving,
        "costs": [first + (k - 1) * mean for k in COUNTS],
        "crossing": n,
        "both_meet_all": qualified,
        "reason": "arithmetic cost only"
        if not qualified
        else "no sustained online saving"
        if n is None
        else "estimated crossover",
    }


def _stress(rows: list[ds.Record]) -> list[ds.Record]:
    results = []
    for r in rows:
        intervention = r["intervention"]
        f = r["family"]
        status = {
            "reject": "SUCCESS",
            "recover": "FAILED" if r["method"] == "no_fallback" else "SUCCESS",
            "exhaust": "FAILED",
            "timeout": "TIMED_OUT",
            "cancel": "CANCELLED",
        }[ds.text(intervention)]
        errors = []
        if r["execution"] != status:
            errors.append("execution")
        if status != "SUCCESS" and (
            r["error"] is not None or r["validation"] != "UNVERIFIED" or r["accepted"]
        ):
            errors.append("failed field")
        if status == "SUCCESS" and (r["validation"] != "PASS" or not r["accepted"]):
            errors.append("recovery accuracy")
        if bool(r["fallback"]) != (
            intervention in ("recover", "exhaust") and r["method"] == "hybrid"
        ):
            errors.append("fallback control")
        results.append(
            {
                "family": f,
                "unit": r["unit"],
                "method": r["method"],
                "intervention": intervention,
                "expected": status,
                "execution": r["execution"],
                "actions": r["actions"],
                "seconds": r["seconds"],
                "error": r["error"],
                "validation": r["validation"],
                "issues": errors,
            }
        )
    return results


def summarize(rows: list[ds.Record], *, pilot: bool = False) -> ds.Record:
    """Use a common resample matrix for every method within the same cell."""
    costs = cost_inputs()
    profiles = ("id", "ood_parameter") if pilot else PROFILES
    n = 1 if pilot else 64
    stress = [r for r in rows if r["intervention"] is not None]
    nominal = [r for r in rows if r["intervention"] is None]
    if len(nominal) != n * len(profiles) * len(ds.BENCHMARKS) * len(
        METHOD_ORDER
    ) or len(stress) != (18 if pilot else 36):
        raise ValueError("Observation count mismatch")
    cells = []
    contrasts = []
    subgroups = []
    for fi, family in enumerate(ds.BENCHMARKS):
        for pi, profile in enumerate(profiles):
            subset = [
                r for r in nominal if r["family"] == family and r["profile"] == profile
            ]
            grouped = {m: [r for r in subset if r["method"] == m] for m in METHOD_ORDER}
            identities = [r["group"] for r in grouped["classical"]]
            strata = [ds.text(r["stratum"]) for r in grouped["classical"]]
            if (
                len(identities) != n
                or len(set(identities)) != n
                or any(
                    [r["group"] for r in block] != identities
                    or [r["stratum"] for r in block] != strata
                    for block in grouped.values()
                )
            ):
                raise ValueError("Missing or repeated paired observation")
            stratified = family == "transport" or (
                family == "poisson" and profile == "ood_parameter"
            )
            if (
                not pilot
                and stratified
                and sorted(Counter(strata).values()) != [32, 32]
            ):
                raise ValueError("Unbalanced signs or conductivity levels")
            index = resample(strata, SEED + fi * 4 + pi)
            table = {name: cell(block, index) for name, block in grouped.items()}
            for method, summary in table.items():
                cells.append(
                    {
                        "family": family,
                        "profile": profile,
                        "method": method,
                        **summary,
                        "lifecycle": lifecycle(
                            ds.obj(costs[family]), method, summary, table["classical"]
                        ),
                    }
                )
            for left, right in CONTRASTS:
                contrasts.append(
                    {
                        "family": family,
                        "profile": profile,
                        "left": left,
                        "right": right,
                        **paired(grouped[left], grouped[right], index),
                    }
                )
            if stratified:
                for s in sorted(set(strata)):
                    for method, block in grouped.items():
                        part = [r for r in block if r["stratum"] == s]
                        error = _values(part, "error")
                        times = _values(part, "warm_median")
                        subgroups.append(
                            {
                                "family": family,
                                "profile": profile,
                                "method": method,
                                "stratum": s,
                                "n": len(part),
                                "pass": _rate(
                                    sum(x["validation"] == "PASS" for x in part),
                                    len(part),
                                ),
                                "worst": max(error, default=None),
                                "mean_error": _mean(error),
                                "corrections": sum(bool(x["corrected"]) for x in part),
                                "fallbacks": sum(bool(x["fallback"]) for x in part),
                                "median_seconds": median(times) if times else None,
                            }
                        )
    return {
        "scope": "pilot" if pilot else "independent development rehearsal",
        "bootstrap": {"draws": DRAWS, "seed": SEED, "levels": [0.025, 0.975]},
        "query_counts": list(COUNTS),
        "cells": cells,
        "contrasts": contrasts,
        "subgroups": subgroups,
        "interventions": _stress(stress),
        "flagged": [r["unit"] for r in rows if r["flags"]],
    }


def analyze(root: Path, digest: str, directory: Path) -> ds.Record:
    rows = observations(root, digest, directory)
    report = summarize(rows, pilot=read(root / "freeze.json")["scope"] == "pilot")
    report.update(
        freeze_sha256=digest,
        assessment_sha256=sha(directory / "assessment.json"),
        observations_sha256=sha(directory / "observations.jsonl"),
    )
    _publish(directory / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input", default="assessment")
    args = parser.parse_args()
    root = private_root(args.name)
    if Path(args.input).name != args.input or args.input.startswith("."):
        parser.error("Use a child assessment directory")
    result = analyze(root, args.digest, root / args.input)
    print(
        "Cells",
        len(ds.rows(result["cells"])),
        "contrasts",
        len(ds.rows(result["contrasts"])),
        "flags",
        result["flagged"],
        "stress issues",
        sum(bool(i["issues"]) for i in ds.rows(result["interventions"])),
    )
