"""Generate compact cell tables and a machine-readable report from reviewed runs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import NormalDist, mean, median

import numpy as np
from review import (
    FAMILIES,
    ORIGINAL,
    PRIMARY,
    PROFILES,
    ROUTES,
    TOTALS,
    audit,
    digest,
    lines,
    read,
    require,
    selected,
)


def wilson(passed, n):
    if n == 0:
        return None, None
    z = NormalDist().inv_cdf(0.975)
    p = passed / n
    center = p + z**2 / (2 * n)
    half = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return (
        0.0 if passed == 0 else (center - half) / (1 + z**2 / n),
        1.0 if n == passed else (center + half) / (1 + z**2 / n),
    )


def stats(rows):
    n = len(rows)
    require(n and len({r["group"] for r in rows}) == n, "Count a case once per route")
    passed = sum(r["passed"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    false = sum(r["accepted"] and not r["passed"] for r in rows)
    errors = [r["error"] for r in rows]
    low, high = wilson(passed, n)
    return dict(
        n=n,
        passed=passed,
        wilson_low=low,
        wilson_high=high,
        median=median(errors),
        p95=float(np.quantile(errors, 0.95)),
        peak=max(errors),
        initial_peak=max(
            (r["metrics"]["relative"][0] for r in rows if r["family"] != "poisson"),
            default=None,
        ),
        weighted_peak=max(r["metrics"]["weighted_ratio"] for r in rows),
        strict_reference_count=sum(
            r["error"] <= (0.005 if r["profile"] == "id" else 0.01) for r in rows
        ),
        direct=sum(r["direct"] for r in rows),
        corrections=sum(r["corrected"] for r in rows),
        fallbacks=sum(r["fallback"] for r in rows),
        accepted=accepted,
        false_accepts=false,
        false_per_accepted=false / accepted if accepted else None,
        false_per_scheduled=false / n,
    )


def timing(rows):
    """Use one case median over warm calls. Resample query IDs as paired blocks."""
    cases = defaultdict(dict)
    for r in rows:
        if r["route"] in PRIMARY:
            cases[r["group"]][r["route"], r["repeat"]] = 1000 * r["seconds"]
    require(len(cases) == 64, "Wrong number of timing cases")
    a = np.array(
        [[[r[m, j] for j in range(4)] for m in PRIMARY] for r in cases.values()]
    )
    warm = np.median(a[:, :, 1:], axis=2)
    rng = np.random.default_rng(20261221)
    idx = rng.integers(0, len(warm), size=(1999, len(warm)))
    quantiles = np.quantile(warm, (0.5, 0.95), axis=0)
    boot = np.quantile(warm[idx], (0.5, 0.95), axis=1)
    lo, hi = np.quantile(boot - boot[:, :, 0:1], (0.025, 0.975), axis=1)
    for j, method in enumerate(PRIMARY):
        row = dict(route=method, n=len(cases), first_ms=median(a[:, j, 0]))
        for i, quantile in enumerate(("median", "p95")):
            row[quantile + "_ms"] = quantiles[i, j]
            row[quantile + "_delta_ms"] = quantiles[i, j] - quantiles[i, 0]
            row[quantile + "_low"] = lo[i, j]
            row[quantile + "_high"] = hi[i, j]
        yield row


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        out = csv.DictWriter(file, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def spectra(root):
    records = []
    inputs = {}
    for seed, prefix, levels in (
        (20261221, "spectra-", (0, 1, 2, 4, 8)),
        (20261222, "spec-replica-", (0, 4)),
    ):
        for level in levels:
            data = list(lines(root / f"{prefix}{level}.jsonl"))
            require(len(data) == 256, "Incomplete P1 cohort")
            for band in ("1-3", "4-8", "9-15", "16-24"):
                rows = [r for r in data if r["band"] == band]
                require(
                    [r["index"] for r in rows] == list(range(64)), "Unpaired profiles"
                )
                limit = 0.05 if band == "1-3" else 0.10
                for r in rows:
                    key = (seed, band, r["index"])
                    require(
                        r["seed"] == seed
                        and r["input"] == inputs.setdefault(key, r["input"])
                        and r["intervals"] == 64 * max(level, 1)
                        and len(r["relative"]) == len(r["best"]) == 5,
                        "Incorrect spectrum, time grid or size",
                    )
                records.append(
                    dict(
                        seed=seed,
                        band=band,
                        route="retained" if not level else "response",
                        intervals=rows[0]["intervals"],
                        limit=limit,
                        n=len(rows),
                        passed=sum(max(r["relative"]) <= limit for r in rows),
                        peak=max(max(r["relative"]) for r in rows),
                        optimal_peak=max(max(r["best"]) for r in rows),
                        median_ms=1000 * median(r["seconds"] for r in rows),
                    )
                )
    adaptive = {}
    data = list(lines(root / "adaptive.jsonl"))
    require(len(data) == 1540, "Incomplete resolution studies")
    for goal, n in (("bands", 512), ("uniform", 768), ("rough", 260)):
        rows = [r for r in data if r["goal"] == goal]
        keys = {
            (r["seed"], r["band"], r["index"], r["speed"], r["length"]) for r in rows
        }
        require(len(keys) == len(rows) == n, "Repeated or missing resolution case")
        for r in rows:
            key = (r["seed"], r["band"], r["index"])
            require(
                r["limit"] == (0.1 if goal == "bands" and r["band"] != "1-3" else 0.05)
                and r["input"] == inputs.setdefault(key, r["input"])
                and r["peak"] <= r["bound"] <= r["limit"],
                "Resolution failed",
            )
        adaptive[goal] = dict(
            n=n,
            passed=n,
            peak=max(r["peak"] for r in rows),
            mean_intervals=64 * mean(r["refinement"] for r in rows),
            refinement=Counter(r["refinement"] for r in rows),
            median_ms=1000 * median(r["seconds"] for r in rows),
            plan_ms=1000 * median(r["plan_seconds"] for r in rows),
        )
    return records, adaptive


def compare(rows):
    result = {}
    for route in sorted({r["route"] for r in rows}):
        rr = [r for r in rows if r["route"] == route]
        result[route] = stats(rr)
        for pop in ("id", "ood"):
            data = [r for r in rr if (r["profile"] == "id") == (pop == "id")]
            result[route][pop] = dict(
                n=len(data),
                passed=sum(r["passed"] for r in data),
                peak=max(r["error"] for r in data),
            )
    return result


def references(root):
    tables = []
    for split, expected in (
        ("pilot", 96),
        ("confirm-1", 768),
        ("replicate-1", 768),
        ("corners", 1836),
        ("reference-1", 384),
    ):
        d = root / "reference" / split
        checks = list(lines(d / "checks.jsonl"))
        raw = list(lines(d / "metrics.jsonl"))
        require(len(checks) == expected, "Missing reference groups")
        for group, row, r in zip(
            read(root / "groups" / f"{split}.json"), raw, checks, strict=True
        ):
            require(
                group["group"] == r["group"] == row["group"]
                and all(
                    row[k]["primary"] == r[k] <= r["limit"] for k in ("neural", "fem")
                )
                and r["limit"] == (0.005 if group["profile"] == "id" else 0.01)
                and r["passed"]
                and max(r["gap"], r["delta"], r["drift"]) <= 1e-10,
                "Unverified reference",
            )
            r["ms"] = 1000 * row["seconds"]
            r["neural_ms"] = 1000 * row["neural_seconds"]
        for family in FAMILIES:
            for profile in sorted({r["profile"] for r in checks}):
                rr = [
                    r
                    for r in checks
                    if r["family"] == family and r["profile"] == profile
                ]
                tables.append(
                    dict(
                        split=split,
                        family=family,
                        profile=profile,
                        n=len(rr),
                        passed=sum(r["passed"] for r in rr),
                        limit=rr[0]["limit"],
                        median_fem_ms=median(r["ms"] for r in rr),
                        median_neural_ms=median(r["neural_ms"] for r in rr),
                        **{
                            k: max(r[k] for r in rr)
                            for k in ("fem", "neural", "steps", "gap", "delta", "drift")
                        },
                    )
                )
    return tables


def costs(root, rows, output):
    """Report disjoint CPU wall intervals. Retain the joint fitting overhead once."""
    stages = sorted({k for r in rows for k in r["stages"]})
    table, averages = [], []
    for family, profile, route in product(FAMILIES, PROFILES, PRIMARY):
        rr = [
            r
            for r in rows
            if r["family"] == family
            and r["profile"] == profile
            and r["route"] == route
            and r["repeat"] > 0
        ]
        require(len(rr) == 192, "Missing warm timing")
        seconds = sum(r["seconds"] for r in rr)
        values = {k: sum(r["stages"].get(k, 0) for r in rr) for k in stages}
        values.update(
            {k: sum(r[k] for r in rr) for k in ("other_seconds", "adapter_seconds")}
        )
        require(abs(seconds - sum(values.values())) < 1e-8, "Nonexclusive stage costs")
        table.append(
            dict(
                family=family,
                profile=profile,
                route=route,
                calls=len(rr),
                mean_ms=1000 * seconds / len(rr),
                **{
                    k.removesuffix("_seconds") + "_ms": 1000 * v / len(rr)
                    for k, v in values.items()
                },
            )
        )
    write_csv(output / "stages.csv", table)

    def elapsed(s):
        text = (root / f"{s}-time.log").read_text()
        (line,) = [
            entry
            for entry in text.splitlines()
            if entry.lstrip().startswith("Elapsed ")
        ]
        value = 0.0
        for part in line.split()[-1].split(":"):
            value = 60 * value + float(part)
        return value

    observed = {s: elapsed(s) for s in ("roster", "fit", "calibrate", "envelope")}
    fit = read(root / "fit/fit.json")
    loads = read(root / "confirm-1/plan.json")["loads"]
    phases = {}
    for family, info in fit.items():
        phases[family] = dict(
            samples=info["data_seconds"] + info["validation_data_seconds"],
            fits=sum(r["fit_seconds"] for r in info["trials"]),
            validation=sum(r["validation_seconds"] for r in info["trials"]),
            **loads[family],
        )
    for route in PRIMARY:
        per_query = mean(r["mean_ms"] for r in table if r["route"] == route)
        setup = 0.0
        if route != "classical":
            setup = (
                observed["roster"]
                + observed["fit"]
                + sum(r["new_seconds"] for r in phases.values())
            )
            if route == "hybrid":
                setup += observed["calibrate"]
        averages.append(
            dict(
                route=route,
                setup_s=setup,
                warm_mean_ms=per_query,
                **{
                    f"amortized_ms_{n}": per_query + 1000 * setup / n
                    for n in (100, 1000, 10000)
                },
            )
        )
    return dict(process_seconds=observed, components_seconds=phases, modelled=averages)


def summarize(root, output, *, original=False):
    output.mkdir()
    cells, times, combined = [], [], []
    report = dict(calls=TOTALS, audit={}, assessment={}, crosscheck={})
    sources = set()
    for name in TOTALS:
        slug = ORIGINAL.get(name, name) if original else name
        rows = list(audit(root, name, original=original))
        chosen = [r for r in rows if selected(r, name)]
        meta = read(root / slug / "plan.json")
        sources.add(meta["source"])
        report["audit"][name] = dict(
            sha256=digest(root / f"{slug}-scores.jsonl"),
            roster=meta["roster"],
            max_seconds=max(r["seconds"] for r in rows),
            execution=Counter(r["execution"] for r in rows),
            max_quadrature_difference=max(
                r["metrics"]["quadrature_difference"]
                for r in rows
                if r["metrics"] is not None
            ),
        )
        if name == "confirm-1" and not original:
            report["costs"] = costs(root, rows, output)
        if name == "interventions":
            continue
        report["assessment"][name] = compare(chosen)
        if name != "ablation":
            checks = list(lines(root / f"check-{slug}.jsonl"))
            require(
                {r["group"] for r in checks} == {r["group"] for r in chosen}
                and len(checks) == sum(r["route"] == "hybrid" for r in chosen),
                "Missing cross-check",
            )
            report["crosscheck"][name] = {
                k: max(r[k] for r in checks)
                for k in ("delta", "gap", "product_error", "hybrid_check")
            }
        if name in ("confirm-1", "replicate-1"):
            combined.extend(chosen)
        profiles = (
            PROFILES if name != "corners" else ("id", "shift_1", "shift_2", "shift_3")
        )
        for family, profile in product(FAMILIES, profiles):
            population = [
                r for r in chosen if r["family"] == family and r["profile"] == profile
            ]
            for route in sorted({r["route"] for r in population}):
                rr = [r for r in population if r["route"] == route]
                if name in ("confirm-1", "replicate-1"):
                    require(len(rr) == 64, "Wrong cell denominator")
                cells.append(
                    dict(
                        split=name,
                        family=family,
                        profile=profile,
                        route=route,
                        limit=rr[0]["limit"],
                        **stats(rr),
                    )
                )
            if name == "confirm-1":
                rr = [
                    r for r in rows if r["family"] == family and r["profile"] == profile
                ]
                times.extend(
                    dict(family=family, profile=profile, **r) for r in timing(rr)
                )
    require(len(sources) == 1, "Changed source")
    report["source"] = sources.pop()
    report["assessment"]["matched"] = compare(combined)
    report["weights"] = {
        f: dict(
            width=t["width"],
            selected=t["selected"],
            training_rows=t["rows"],
            peak=max(r["peak"] for r in t["trials"] if r["width"] == t["width"]),
        )
        for f, t in read(root / "fit/fit.json").items()
    }
    report["policy"] = read(root / "gate/policy.json")
    report["envelope"] = read(root / "envelope.json")
    write_csv(output / "cells.csv", cells)
    write_csv(output / "times.csv", times)
    grid, report["adaptive"] = spectra(root)
    write_csv(output / "spectra.csv", grid)
    if not original:
        write_csv(output / "references.csv", references(root))
    with (output / "results.json").open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    for route in ROUTES:
        row = report["assessment"]["matched"][route]
        print(route, row["passed"], row["n"], row["id"], row["ood"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--original",
        action="store_true",
        help="first attempt without the supplementary native check",
    )
    args = parser.parse_args()
    summarize(args.root, args.output, original=args.original)
