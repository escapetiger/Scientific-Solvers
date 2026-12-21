"""Audit denominators, raw actions and unrounded measurements without solver imports."""

import argparse
import hashlib
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

FAMILIES = ("poisson", "heat", "transport")
PROFILES = ("id", "ood_parameter", "ood_condition", "ood_geometry")
PRIMARY = ("classical", "neural", "corrected", "hybrid")
ABLATIONS = ("no_partition", "no_gate", "no_correction", "cold_correction")
ROUTES = (*PRIMARY, "prior")
TOTALS = {
    "pilot": 480,
    "ablation": 384,
    "interventions": 18,
    "confirm-1": 13056,
    "replicate-1": 3840,
    "corners": 3672,
}
FAULTS = {
    ("hybrid", "reject"): "SUCCESS",
    ("hybrid", "recover"): "SUCCESS",
    ("hybrid", "exhaust"): "FAILED",
    ("no_fallback", "recover"): "FAILED",
    ("hybrid", "cancel"): "CANCELLED",
    ("hybrid", "timeout"): "TIMED_OUT",
}
POLICY = "cd6fa500c00eff8d5473d05bcf570d55429e62c86ff5406cc9f7ac1bf389e188"
ORIGINAL = {
    "pilot": "pilot-2",
    "ablation": "ablation-1",
    "interventions": "interventions-1",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        yield from map(json.loads, f)


def score(row):
    """Reconstruct the verdict from absolute errors and reference norms."""
    cap = 0.05 if row["profile"] == "id" else 0.10
    require(row["limit"] == cap, "Changed criterion")
    success = row["execution"] == "SUCCESS"
    m = row["metrics"]
    error = None
    status = "UNVERIFIED"
    require(success == (row["field"] is not None), "Mismatched field")
    if m is not None:
        steady = row["family"] == "poisson"
        expected = [] if steady else [0.0, 0.0625, 0.125, 0.25]
        require(success and m["times"] == expected, "Unexpected observation times")
        require(
            m["degree"] == 12 and 0 <= m["quadrature_difference"] <= 1e-10,
            "Quadrature disagreement",
        )
        require(
            m["floor"] == 1e-12 and len(m["relative"]) == (1 if steady else 4),
            "Missing observations",
        )
        for a, b, ratio in zip(m["absolute"], m["norm"], m["relative"], strict=True):
            require(
                all(isfinite(v) and v >= 0 for v in (a, b)), "Invalid physical norm"
            )
            require((a / b if b > 1e-12 else None) == ratio, "Changed ratio")
        scored = m["relative"] if steady else m["relative"][1:]
        error = None if None in scored else max(scored)
        require(error == m["primary"], "Incorrect worst checkpoint")
        if any(v is not None and v > cap for v in scored):
            status = "FAIL"
        elif None not in m["relative"]:
            status = "PASS"
    require(
        (row["error"], row["validation"], row["passed"])
        == (error, status, success and status == "PASS"),
        "Wrong disposition",
    )


def expected(groups, experiment):
    for group in groups:
        uid = group["group"]
        if experiment == "interventions":
            if group["profile"] == "id" and group["index"] == 0:
                for route, fault in FAULTS:
                    yield uid, route, 0, fault
            continue
        routes = (
            ("hybrid", "neural")
            if experiment == "corners"
            else ABLATIONS
            if experiment == "ablation"
            else ROUTES
        )
        for route in routes:
            count = 4 if experiment == "confirm-1" and route in PRIMARY else 1
            for repeat in range(count):
                yield uid, route, repeat, None


def key(r):
    return tuple(r[k] for k in ("group", "route", "repeat", "intervention"))


def audit(root, name, *, original=False):
    slug = ORIGINAL.get(name, name) if original else name
    folder = root / slug
    meta, done = (read(folder / f"{s}.json") for s in ("plan", "done"))
    roster = root / "groups" / (meta["split"] + ".json")
    policy = root / "gate/policy.json"
    require(
        meta["experiment"] == name and digest(roster) == meta["roster"],
        "Unexpected experiment or population",
    )
    require(meta["policy"] == POLICY == digest(policy), "Changed thresholds")
    gate = read(policy)
    groups = {r["group"]: r for r in read(roster)}
    remaining = set(expected(groups.values(), name))
    require(
        len(remaining) == TOTALS[name] == meta["scheduled"] == done["count"],
        "Incorrect denominator",
    )
    calls = folder / "calls.jsonl"
    require(done["records"] == digest(calls), "Changed execution records")
    fields, first = set(), {}
    for raw, r in zip(lines(calls), lines(root / f"{slug}-scores.jsonl"), strict=True):
        require(all(r[k] == value for k, value in raw.items()), "Changed query")
        k = key(r)
        require(k in remaining, "Unscheduled or repeated attempt")
        remaining.remove(k)
        uid, route, repeat, fault = k
        g = groups[uid]
        family = g["family"]
        require(
            all(g[j] == r[j] for j in ("family", "profile", "index")),
            "Incorrect population or family",
        )
        required = (
            None
            if route == "classical"
            else meta["old"][family]
            if route == "prior"
            else gate[family]["model"]
        )
        require(required == r["model"], "Wrong predictor")
        score(r)
        require(
            0 <= r["seconds"] <= 30.0
            and isclose(
                sum(r["stages"].values()) + r["other_seconds"] + r["adapter_seconds"],
                r["seconds"],
                rel_tol=0,
                abs_tol=1e-10,
            ),
            "Inconsistent cost",
        )
        if fault is not None:
            require(
                r["execution"] == FAULTS[route, fault]
                and r["passed"] == (r["execution"] == "SUCCESS")
                and r["fallback"]
                == (route == "hybrid" and fault in ("recover", "exhaust")),
                "Wrong injected outcome",
            )
        else:
            require(
                r["execution"] == "SUCCESS" and (r["passed"] or route == "prior"),
                "Unsuccessful primary case",
            )
            if route == "hybrid":
                require(
                    r["accepted"]
                    and r["runtime"] == "PASS"
                    and r["cutoff"] == gate[family]["cutoff"]
                    and (not r["direct"] or g["profile"] == "id"),
                    "Unsupported acceptance",
                )
        if repeat == 0:
            first[uid, route, fault] = r
        else:
            base = first[uid, route, fault]
            require(
                all(
                    base[j] == r[j]
                    for j in (
                        "field",
                        "actions",
                        "execution",
                        "runtime",
                        "metrics",
                        "validation",
                        "passed",
                        "direct",
                        "corrected",
                        "fallback",
                    )
                ),
                "Warm repeat differs",
            )
        field = r["field"]
        if field and field not in fields:
            require(
                len(field) == 64
                and all(c in "0123456789abcdef" for c in field)
                and digest(folder / "fields" / field) == field,
                "Changed output",
            )
            fields.add(field)
        yield r
    require(not remaining, "Missing attempts")
    require(
        fields == {f.name for f in (folder / "fields").iterdir()}, "Unaccounted field"
    )


def selected(r, experiment):
    return r["repeat"] == (
        1 if experiment == "confirm-1" and r["route"] in PRIMARY else 0
    )


def replay(root, prior):
    total = 0
    sources = set()
    for name in TOTALS:
        data = audit(root, name)
        first = audit(prior, name, original=True)
        counts = Counter()
        for row, before in zip(data, first, strict=True):
            # Elapsed time is an observation. Never compare it for bitwise identity.
            for k, v in row.items():
                if not (k.endswith("seconds") or k == "stages"):
                    require(
                        v == before[k], f"Replay differs in {name}, {key(row)}, {k}"
                    )
            counts[row["execution"]] += 1
            total += 1
        sources.add(read(root / name / "plan.json")["source"])
        print(name, dict(counts))
    require(len(sources) == 1, "Mixed implementations")
    for f in ("gate/policy.json", "envelope.json"):
        require(digest(root / f) == digest(prior / f), "Changed policy or bound")
    for item in (prior / "fit").glob("*.json"):
        if item.name != "fit.json":
            require(digest(root / "fit" / item.name) == digest(item), "Refit differs")
    for item in prior.glob("*.jsonl"):
        if not item.name.startswith(
            ("spectra-", "spec-replica-", "adaptive", "check-")
        ):
            continue
        new_name = item.name.replace("pilot-2", "pilot")
        for old, new in zip(lines(item), lines(root / new_name), strict=True):
            common = set(old) | set(new)
            if item.name == "spectra-0.jsonl":
                common.discard("model")
            require(
                all(old[k] == new[k] for k in common if not k.endswith("seconds")),
                f"Replay differs in {item.name}",
            )
    print("Matching calls", total, "source", sources.pop())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    replay(args.root, args.prior)
