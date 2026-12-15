"""Verify every private receipt before scoring independent development outputs offline."""

import argparse
import math
from collections import Counter
from compression import zstd
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.development import REPEATS, require_development
from scientific_solvers.outcomes import _trace, observe
from study.driver import _publish, verify_unit
from study.protocol import private_root, sha, timestamp, verify
from study.sandbox import read, request


def unpack(output: Path, name: str) -> ds.Record:
    end = read(output / f"{name}.end")
    raw = (output / f"{name}.json.zst").read_bytes()
    if ds.digest(raw) != end["sha256"] or len(raw) != end["bytes"]:
        raise ValueError("Compressed record changed")
    decoded = zstd.decompress(raw)
    if ds.digest(decoded) != end["raw_sha256"]:
        raise ValueError("Decompressed record changed")
    record = ds.obj(ds.decode(decoded))
    if (
        ds.obj(record["execution"])["status"] != end["execution"]
        or record["wall_seconds"] != end["query_seconds"]
    ):
        raise ValueError("Reported execution or time changed")
    return record


def compare_fields(left: object, right: object) -> tuple[bool, float | None]:
    """Strict geometry, per-value absolute plus relative tolerance."""
    if left is None or right is None:
        return (left is None and right is None), None
    a, b = ds.obj(left), ds.obj(right)

    def mesh(field: ds.Record) -> ds.Record:
        return {k: v for k, v in field.items() if k != "values"}

    if mesh(a) != mesh(b):
        return False, None
    delta = 0.0
    close = True
    for v, w in zip(ds.items(a["values"]), ds.items(b["values"]), strict=True):
        for x, y in zip(ds.items(v), ds.items(w), strict=True):
            diff = abs(ds.number(x) - ds.number(y))
            delta = max(delta, diff)
            if diff > 1e-10 + 1e-8 * abs(ds.number(x)):
                close = False
    return close, delta


def _missing(group: ds.Record, entry: ds.Record, row: ds.Record) -> ds.Record:
    return {
        "group": group["group_id"],
        "family": group["benchmark"],
        "method": entry["method"],
        "intervention": entry["intervention"],
        "profile": group["profile"],
        "execution": row["execution"],
        "limit": 0.05 if group["profile"] == "id" else 0.1,
        "validation": "UNVERIFIED",
        "error": None,
        "metrics": None,
        "field_sha256": None,
        "runtime": "UNVERIFIED",
        "actions": [],
        "accepted": False,
        "direct": False,
        "corrected": False,
        "fallback": False,
        "seconds": None,
        "solver_seconds": None,
        "stages": {},
        "other_seconds": None,
        "adapter_seconds": None,
        "sweeps": None,
        "subsolves": None,
        "score": None,
        "cutoff": None,
        "correction_steps": None,
        "fallback_steps": None,
        "partition_steps": None,
        "shared_flux_weight": None,
    }


def _observation(group: ds.Record, method: str, raw: ds.Record) -> ds.Record:
    try:
        return observe(group, method, raw)
    except ArithmeticError as exc:
        # Keep the actual solver status. An unverified quadrature is a measurement failure.
        result = _trace(ds.text(group["benchmark"]), method, raw)
        return {
            **result,
            "group": group["group_id"],
            "family": group["benchmark"],
            "method": method,
            "intervention": raw["intervention"],
            "profile": group["profile"],
            "limit": 0.05 if group["profile"] == "id" else 0.1,
            "validation": "UNVERIFIED",
            "error": None,
            "metrics": None,
            "field_sha256": ds.digest(ds.encode(raw["field"])),
            "assessment_failure": str(exc),
        }


def work_details(anchor: ds.Record | None) -> ds.Record:
    """Reduce convergence work without losing failed-attempt costs."""
    if anchor is None:
        return {}
    trace = ds.obj(ds.obj(anchor["execution"])["details"])
    facts = ds.obj(trace["evidence"])
    summary: ds.Record = {}
    if anchor["family"] == "poisson":
        exchange = ds.obj(facts.get("exchange", {}))
        summary["proposal_jump"] = exchange.get("jump")
        summary["discarded"] = exchange.get("discarded", 0)
        summary["interface_seconds"] = exchange.get("seconds")
        summary["provider_seconds"] = sum(
            ds.number(s["seconds"]) for s in ds.rows(exchange.get("strips", []))
        )
        summary["cg_iterations"] = sum(
            ds.integer(ds.obj(ds.obj(facts[name])["details"]).get("iterations", 0))
            for name in ("classical", "correction", "fallback")
            if name in facts
        )
    if anchor["family"] == "heat":
        attempts = ds.rows(facts.get("attempts", []))
        metrics = [ds.obj(a["metrics"]) for a in attempts if a["committed"]]
        summary["max_balance"] = max(
            (abs(ds.number(m["balance"])) for m in metrics), default=None
        )
        summary["cg_iterations"] = sum(
            ds.integer(ds.obj(a["global"])["iterations"])
            for a in attempts
            if "global" in a
        )
        summary["proposal_jump"] = max(
            (
                ds.number(c["jump"])
                for c in ds.rows(facts.get("exchange", []))
                if c.get("jump") is not None
            ),
            default=None,
        )
    if anchor["family"] == "transport":
        for key in (
            "max_mass_drift",
            "cell_balance",
            "max_block_imbalance",
            "max_energy_growth",
            "max_face_jump",
            "cfl",
            "steps",
        ):
            summary[key] = facts.get(key)
        summary["final_energy_ratio"] = (
            ds.items(facts["energy_ratios"])[-1] if "energy_ratios" in facts else None
        )
    return summary


def assess_unit(
    directory: Path,
    group: ds.Record,
    entry: ds.Record,
    receipt: ds.Record,
    model_sha: str,
    policy_sha: str,
    cpu: int,
) -> ds.Record:
    """Compare every repetition to warm-1 without promoting another primary."""
    require_development(group)
    family = ds.text(group["benchmark"])
    method = ds.text(entry["method"])
    stress = entry["intervention"] is not None
    primary = "stress" if stress else "warm-1"
    output = directory / "worker"
    process = ds.obj(receipt["process"])
    rows = ds.rows(receipt["rows"])
    expected = ["stress"] if stress else list(REPEATS)
    if [r["repeat"] for r in rows] != expected:
        raise ValueError("Unplanned repeat count or order")
    provider = (
        read(output / "provider.json") if (output / "provider.json").exists() else None
    )
    ready = 0.0
    peak = 0
    setup = None
    startup = None
    load = None
    if provider is not None:
        if (
            provider["request_sha256"] != receipt["request_sha256"]
            or provider["policy_sha256"] != policy_sha
            or provider["offline_modules_visible"] is not False
            or provider["affinity"] != [cpu]
        ):
            raise ValueError("Wrong launch identities or affinity")
        ready = ds.number(provider["loaded"])
        peak = ds.integer(provider["provider_peak"])
        origin = ds.number(provider["ready"])
        load = ds.number(provider["model_seconds"])
        setup = ds.number(provider["loading"]) - origin
        if (
            not math.isclose(ready - origin, load + setup, abs_tol=1e-9)
            or min(load, setup) < 0
        ):
            raise ValueError("Invalid provider timing")
        if "started" in process:
            startup = origin - ds.number(process["started"])
            if startup < 0:
                raise ValueError("Incompatible monotonic clocks")
    payloads = {}
    for row in rows:
        if not row["returned"]:
            continue
        name = ds.text(row["repeat"])
        start = ds.number(read(output / f"{name}.start")["at"])
        end = read(output / f"{name}.end")
        finish = ds.number(end["completed"])
        wall = ds.number(end["query_seconds"])
        if (
            not ready <= start <= finish <= ds.number(end["written"])
            or wall > 30
            or finish - start + 1e-8 < wall
            or ds.number(end["encode_write_seconds"]) < 0
        ):
            raise ValueError("Overlapping, inconsistent or over-budget trial")
        ready = ds.number(end["written"])
        peak = max(peak, ds.integer(end["peak_bytes"]))
        candidate = unpack(output, name)
        if (
            candidate["model_sha256"] != (None if method == "classical" else model_sha)
            or candidate["intervention"] != entry["intervention"]
            or row["execution"] != ds.obj(candidate["execution"])["status"]
        ):
            raise ValueError("Model, stress or execution mismatch")
        payloads[name] = candidate
    if receipt["worker_completed"]:
        done = read(output / "done.json")
        peak = max(peak, ds.integer(done["peak_bytes"]))
        if (
            not ready <= ds.number(done["at"]) <= ds.number(process["ended"])
            or len(payloads) != len(rows)
            or process["exit_code"] != 0
        ):
            raise ValueError("Incomplete worker timeline")
    if peak > 2**31:
        raise MemoryError("Peak worker RSS cap exceeded")
    anchor = payloads.get(primary)
    result = (
        _observation(group, method, anchor)
        if anchor is not None
        else _missing(group, entry, next(r for r in rows if r["repeat"] == primary))
    )
    flags = []
    repeats: dict[str, ds.Record] = {}
    warm = []
    worst_difference = 0.0
    for row in rows:
        name = ds.text(row["repeat"])
        raw = payloads.get(name)
        if raw is None:
            repeats[name] = {
                "execution": row["execution"],
                "validation": "UNVERIFIED",
                "seconds": None,
                "cause": row.get("cause"),
                "returned": False,
            }
            flags.append(name + " missing")
            continue
        end = read(output / f"{name}.end")
        if name == primary:
            item = result
            identical = True
        else:
            field_digest = (
                ds.digest(ds.encode(raw["field"])) if raw["field"] is not None else None
            )
            identical = anchor is not None and field_digest == result["field_sha256"]
            if identical:
                # The exact same field on the exact same group has the same quadrature.
                item = {**result, **_trace(family, method, raw)}
            else:
                item = _observation(group, method, raw)
                close, difference = compare_fields(
                    anchor["field"] if anchor else None, raw["field"]
                )
                worst_difference = max(worst_difference, difference or 0.0)
                flags.append(
                    name + (" field discrepancy" if not close else " within tolerance")
                )
            for k in ("execution", "runtime", "validation", "actions"):
                if item[k] != result[k]:
                    flags.append(name + " " + k)
            if (
                item["error"] is not None
                and result["error"] is not None
                and abs(ds.number(item["error"]) - ds.number(result["error"])) > 1e-8
            ):
                flags.append(name + " scalar discrepancy")
        if name.startswith("warm"):
            warm.append(ds.number(item["seconds"]))
        repeats[name] = {
            k: item[k]
            for k in (
                "execution",
                "validation",
                "runtime",
                "actions",
                "field_sha256",
                "error",
                "seconds",
                "solver_seconds",
                "stages",
                "adapter_seconds",
                "other_seconds",
            )
        }
        repeats[name].update(
            identical=identical,
            returned=True,
            serialization_seconds=end["encode_write_seconds"],
            compressed_bytes=end["bytes"],
        )
    if "assessment_failure" in result:
        flags.append("assessment failure")
    if not receipt["worker_completed"]:
        flags.append("worker interrupted")
    p = ds.parameters(group)
    stratum = (
        ("positive" if p["c"] > 0 else "negative")
        if family == "transport"
        else (
            ("low" if p["kappa"] < 0.5 else "high")
            if family == "poisson" and group["profile"] == "ood_parameter"
            else "all"
        )
    )
    return {
        **result,
        "unit": entry["unit"],
        "stratum": stratum,
        "repeats": repeats,
        "warm_median": median(warm) if warm else None,
        "warm_mean": sum(warm) / len(warm) if warm else None,
        "work": work_details(anchor),
        "startup_seconds": startup,
        "binding_seconds": setup,
        "load_seconds": load,
        "process_seconds": process["seconds"],
        "peak_bytes": peak,
        "flags": flags,
        "max_field_difference": worst_difference,
    }


def evaluate(root: Path, digest: str, destination: Path) -> ds.Record:
    """One pass over the chain. Retain all repetitions, status changes and cost."""
    started = perf_counter()
    header, pool, plan = verify(root, digest, host_required=False)
    closed = read(root / "completed.json")
    if closed["freeze_sha256"] != digest or len(
        list((root / "units").iterdir())
    ) != len(plan):
        raise ValueError("Missing or unrelated results")
    membership = {r["group_id"]: r for r in pool}
    counts: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    destination.mkdir(mode=0o700)
    previous = digest
    flagged = []
    maximum = 0
    data = destination / "observations.jsonl"
    with data.open("xb") as stream:
        for i, entry in enumerate(plan):
            folder = root / "units" / f"{i:06}"
            group = membership[entry["group"]]
            method = ds.text(entry["method"])
            fault = entry["intervention"]
            case = request(group, method, None if fault is None else ds.text(fault))
            previous, receipt = verify_unit(folder, entry, case, previous)
            item = assess_unit(
                folder,
                group,
                entry,
                receipt,
                ds.text(ds.obj(header["models"])[ds.text(group["benchmark"])]),
                ds.text(header["policy_sha256"]),
                ds.integer(ds.obj(header["environment"])["pinned_cpu"]),
            )
            counts.update(ds.text(r["execution"]) for r in ds.rows(receipt["rows"]))
            outcomes[
                ("stress" if fault else "nominal") + "_" + ds.text(item["validation"])
            ] += 1
            if item["flags"]:
                flagged.append(i)
            maximum = max(maximum, ds.integer(item["peak_bytes"]))
            stream.write(ds.encode(item))
            if (i + 1) % 256 == 0:
                print(i + 1, "units assessed", len(flagged), "flagged", flush=True)
    if (
        previous != closed["head_sha256"]
        or dict(counts) != closed["statuses"]
        or counts.total() != header["attempts"]
        or outcomes.total() != len(plan)
    ):
        raise ValueError("Study reconciliation failed")
    summary: ds.Record = {
        "scope": header["scope"],
        "assessed_utc": timestamp(),
        "seconds": perf_counter() - started,
        "freeze_sha256": digest,
        "head_sha256": previous,
        "completed_sha256": sha(root / "completed.json"),
        "observations_sha256": sha(data),
        "units": len(plan),
        "attempts": counts.total(),
        "execution": dict(counts),
        "primary": dict(outcomes),
        "flagged_units": flagged,
        "peak_bytes": maximum,
    }
    _publish(destination / "assessment.json", summary)
    return summary


def observations(root: Path, digest: str, destination: Path) -> list[ds.Record]:
    """Reload a complete offline record, checking the exact planned order."""
    header, _, plan = verify(root, digest, host_required=False)
    summary = read(destination / "assessment.json")
    source = destination / "observations.jsonl"
    if (
        summary["freeze_sha256"] != digest
        or summary["completed_sha256"] != sha(root / "completed.json")
        or summary["observations_sha256"] != sha(source)
        or summary["attempts"] != header["attempts"]
    ):
        raise ValueError("Changed analysis input")
    with source.open("rb") as stream:
        values = []
        for entry, line in zip(plan, stream, strict=True):
            row = ds.obj(ds.decode(line))
            if any(row[k] != v for k, v in entry.items()):
                raise ValueError("Unexpected measurement order")
            values.append(row)
        return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--output", default="assessment")
    args = parser.parse_args()
    path = private_root(args.name)
    if Path(args.output).name != args.output or args.output.startswith("."):
        parser.error("Use a new child directory")
    print(ds.encode(evaluate(path, args.digest, path / args.output)).decode().strip())
