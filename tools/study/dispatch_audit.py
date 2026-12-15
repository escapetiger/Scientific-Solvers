"""Audit ordering, resource use and interruptions independently of measured errors."""

import argparse
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from scientific_solvers import dataset as ds
from scientific_solvers.development import ABLATIONS, REPEATS
from scientific_solvers.strategy import METHODS
from study.driver import verify_unit
from study.protocol import private_root, sha, verify
from study.sandbox import read, request

ORDER = METHODS + ABLATIONS


def _utc(value: object) -> datetime:
    instant = datetime.fromisoformat(ds.text(value))
    offset = instant.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError("Missing UTC offset")
    return instant


def balance(pool: list[ds.Record], plan: list[ds.Record], pilot: bool) -> ds.Record:
    """Check all ranks within each population and each planned split stratum."""
    populations: dict[str, dict[str, list[int]]] = {}
    position = 0
    for g in pool:
        f = ds.text(g["benchmark"])
        p = ds.text(g["profile"])
        params = ds.parameters(g)
        strata = ["all"]
        if f == "transport":
            strata.append("positive" if params["c"] > 0 else "negative")
        elif f == "poisson" and p == "ood_parameter":
            strata.append("low" if params["kappa"] < 0.5 else "high")
        seen = set()
        for rank in range(len(ORDER)):
            entry = plan[position]
            if (
                entry["unit"] != position
                or entry["group"] != g["group_id"]
                or entry["intervention"] is not None
            ):
                raise ValueError("Design does not keep a physical group together")
            m = ds.text(entry["method"])
            if m not in ORDER or m in seen:
                raise ValueError("Repeated or unknown route")
            seen.add(m)
            for s in strata:
                name = "/".join([f, p, s])
                if name not in populations:
                    populations[name] = {k: [0] * len(ORDER) for k in ORDER}
                populations[name][m][rank] += 1
            position += 1
    if any(entry["intervention"] is None for entry in plan[position:]):
        raise ValueError("Nominal unit follows an intervention")
    if not pilot:
        if len(populations) != 22:
            raise ValueError("Missing sign or coefficient stratum")
        for key, counts in populations.items():
            n = 8 if key.endswith("/all") else 4
            if any(values != [n] * 8 for values in counts.values()):
                raise ValueError("Unbalanced route position in " + key)
    return {
        "nominal_units": position,
        "interventions": len(plan) - position,
        "route_order": list(ORDER),
        "scheduled_per_position": {
            k: sorted({v for cell in x.values() for v in cell})
            for k, x in populations.items()
        },
    }


def _outage(folder: Path, item: ds.Record, group: ds.Record) -> ds.Record:
    artifacts = ds.obj(item["artifacts"])
    p = ds.obj(item["process"])
    rows = ds.rows(item["rows"])
    missed = [ds.text(r["repeat"]) for r in rows if not r["returned"]]
    entry = ds.obj(item["entry"])
    return {
        **entry,
        "family": group["benchmark"],
        "profile": group["profile"],
        "index": group["index"],
        "started_utc": read(folder / "intent.json")["started_utc"]
        if (folder / "intent.json").is_file()
        else None,
        "sealed_utc": item["completed_utc"],
        "receipt_sha256": sha(folder / "receipt.json"),
        "intent_sha256": sha(folder / "intent.json")
        if (folder / "intent.json").is_file()
        else None,
        "provider": "provider.json" in artifacts,
        "missing": missed,
        "started_without_return": [s for s in missed if s + ".start" in artifacts],
        "primary_available": (
            "stress" if entry["intervention"] is not None else "warm-1"
        )
        not in missed,
        "process_seconds": None if p.get("interrupted") else p["seconds"],
        "execution": [r["execution"] for r in rows],
    }


def audit(root: Path, digest: str) -> ds.Record:
    header, pool, plan = verify(root, digest, host_required=False)
    closed = read(root / "completed.json")
    limits = ds.obj(header["limits"])
    cpu = ds.integer(ds.obj(header["environment"])["pinned_cpu"])
    design = balance(pool, plan, header["scope"] == "pilot")
    if (
        header["units"] != closed["units"]
        or header["attempts"] != closed["attempts"]
        or closed["freeze_sha256"] != digest
        or len(plan) != closed["units"]
        or {p.name for p in (root / "units").iterdir()}
        != {f"{i:06}" for i in range(len(plan))}
    ):
        raise ValueError("Incomplete closed design")
    index = {r["group_id"]: r for r in pool}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    repeated: dict[str, Counter[str]] = defaultdict(Counter)
    head = digest
    peak = spent = timed = present = providers = 0
    durations: list[float] = []
    pauses: list[float] = []
    scheduling: list[float] = []
    interruptions = []
    returned: set[int] = set()
    last_utc = None
    last_mono = None
    origin = None
    longest = 0.0
    for i, entry in enumerate(plan):
        directory = root / "units" / f"{i:06}"
        group = index[entry["group"]]
        method = ds.text(entry["method"])
        fault = entry["intervention"]
        ask = request(group, method, None if fault is None else ds.text(fault))
        prior = head
        head, unit = verify_unit(directory, entry, ask, prior)
        end = _utc(unit["completed_utc"])
        process = ds.obj(unit["process"])
        artifacts = ds.obj(unit["artifacts"])
        complete = unit["worker_completed"]
        intent = directory / "intent.json"
        if intent.is_file():
            marker = read(intent)
            begin = _utc(marker["started_utc"])
            if (
                marker["entry"] != entry
                or marker["previous_sha256"] != prior
                or begin > end
                or (last_utc is not None and last_utc > begin)
            ):
                raise ValueError(f"Clocks or link mismatch at unit {i}")
            if origin is None:
                origin = begin
            if last_utc is not None:
                pauses.append((begin - last_utc).total_seconds())
        elif not process.get("interrupted"):
            raise ValueError("Missing intact intent")
        last_utc = end
        worker = directory / "worker"
        spent += (
            sum((worker / k).stat().st_size for k in artifacts)
            + (directory / "receipt.json").stat().st_size
        )
        if not complete:
            interruptions.append(_outage(directory, unit, group))
        if not process.get("interrupted"):
            seconds = ds.number(process["seconds"])
            start_mono = ds.number(process["started"])
            end_mono = ds.number(process["ended"])
            if (
                not math.isclose(
                    end_mono - start_mono, seconds, rel_tol=0, abs_tol=1e-8
                )
                or (
                    complete
                    and (
                        seconds > ds.number(limits["worker_seconds"])
                        or process["exit_code"] != 0
                    )
                )
                or (last_mono is not None and start_mono < last_mono)
            ):
                raise ValueError(f"Process overlap or invalid clock at {i}")
            last_mono = end_mono
            durations.append(seconds)
        if "provider.json" in artifacts:
            providers += 1
            provider = read(worker / "provider.json")
            if (
                provider["affinity"] != [cpu]
                or provider["offline_modules_visible"] is not False
                or provider["request_sha256"] != unit["request_sha256"]
                or provider["policy_sha256"] != header["policy_sha256"]
            ):
                raise ValueError(f"Runtime boundary drift at {i}")
            peak = max(peak, ds.integer(provider["provider_peak"]))
        if complete:
            if "provider.json" not in artifacts:
                raise ValueError("Complete unit missing its runtime identity")
            peak = max(peak, ds.integer(read(worker / "done.json")["peak_bytes"]))
            scheduling.append(
                (end - _utc(read(intent)["started_utc"])).total_seconds()
                - ds.number(process["seconds"])
            )
        kind = (
            "stress"
            if fault is not None
            else "primary"
            if method in METHODS
            else "ablation"
        )
        order = ["stress"] if fault is not None else list(REPEATS)
        for label, row in zip(order, ds.rows(unit["rows"]), strict=True):
            status = ds.text(row["execution"])
            counts[kind][status] += 1
            repeated[label][status] += 1
            if row["repeat"] != label or row["returned"] != (
                label + ".end" in artifacts
            ):
                raise ValueError(f"Incorrect trial order or return at {i}")
            if not row["returned"]:
                if complete or status not in ("FAILED", "TIMED_OUT"):
                    raise ValueError("Unreturned attempt counted as success")
                continue
            receipt = read(worker / (label + ".end"))
            elapsed = ds.number(receipt["query_seconds"])
            if (
                status != receipt["execution"]
                or receipt["sha256"] != artifacts[label + ".json.zst"]
                or not 0 <= elapsed <= ds.number(limits["query_seconds"])
            ):
                raise ValueError("Timing, field or status mismatch")
            longest = max(longest, elapsed)
            peak = max(peak, ds.integer(receipt["peak_bytes"]))
            timed += 1
            if label in ("warm-1", "stress"):
                returned.add(i)
            present += ds.integer(receipt["bytes"])
    if origin is None or last_utc is None or _utc(closed["closed_utc"]) < last_utc:
        raise ValueError("Missing execution clock")
    elapsed_utc = (_utc(closed["closed_utc"]) - origin).total_seconds()
    sums = Counter(x for c in counts.values() for x in c.elements())
    if (
        head != closed["head_sha256"]
        or dict(sums) != closed["statuses"]
        or sums.total() != header["attempts"]
        or ds.number(closed["worker_bytes_and_receipts"]) != spent
        or len(interruptions) != closed["interruptions"]
        or peak > ds.integer(limits["peak_worker_bytes"])
        or spent > ds.integer(limits["bytes"])
        or ds.number(closed["seconds_including_dispatch"])
        > ds.number(limits["wall_seconds"])
    ):
        raise ValueError("Closed study, budget or receipt mismatch")
    return {
        "scope": header["scope"],
        "freeze_sha256": digest,
        "head_sha256": head,
        "completed_sha256": sha(root / "completed.json"),
        "script_sha256": sha(Path(__file__)),
        "design": design,
        "scheduled": header["attempts"],
        "returned": timed,
        "primary_returned": len(returned),
        "primary_unavailable": sorted(set(range(len(plan))) - returned),
        "executions": {k: dict(v) for k, v in counts.items()},
        "by_repeat": {k: dict(v) for k, v in repeated.items()},
        "origin_utc": origin.isoformat(),
        "closed_utc": closed["closed_utc"],
        "elapsed_utc_seconds": elapsed_utc,
        "measured_process_seconds": math.fsum(durations),
        "measured_processes": len(durations),
        "longest_process_seconds": max(durations),
        "max_between_units_seconds": max(pauses),
        "sum_between_units_seconds": math.fsum(pauses),
        "median_complete_unit_overhead_seconds": median(scheduling),
        "driver_seconds": closed["seconds_including_dispatch"],
        "longest_query_seconds": longest,
        "affinity_verified": providers,
        "pinned_cpu": cpu,
        "peak_worker_bytes": peak,
        "recorded_bytes": spent,
        "compressed_query_bytes": present,
        "interruptions": interruptions,
        "note": "Elapsed UTC includes pauses. The driver sums known process seconds on prior invocations plus current elapsed time. Interrupted process durations are unavailable.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--output", default="dispatch")
    args = parser.parse_args()
    base = private_root(args.name)
    if Path(args.output).name != args.output or not args.output.isidentifier():
        parser.error("Use a new name")
    result = audit(base, args.digest)
    target = base / (args.output + ".json")
    ds.write_json(target, result)
    print(
        sha(target),
        result["scheduled"],
        "scheduled,",
        result["returned"],
        "returned,",
        result["primary_unavailable"],
        "unavailable",
    )
