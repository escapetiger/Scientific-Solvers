"""Audit detached benchmark records and score development observations offline."""

from statistics import median

from scientific_solvers import dataset as ds
from scientific_solvers.development import require_development
from scientific_solvers.physical_metrics import grade, measure_physical
from scientific_solvers.strategy import METHODS, VARIANTS
from scientific_solvers.validation import wilson


def _trace(family: str, method: str, raw: ds.Record) -> ds.Record:
    execution = ds.obj(raw["execution"])
    details = ds.obj(execution["details"])
    evidence = ds.obj(details["evidence"])
    stages = ds.obj(details["stages"])
    actions = [ds.text(a["action"]) for a in ds.rows(details["actions"])]
    status = execution["status"]
    runtime = details["runtime_validation"]
    success = status == "SUCCESS"
    elapsed = ds.number(execution["elapsed_seconds"])
    wall = ds.number(raw["wall_seconds"])
    other = ds.number(details["other_seconds"])
    if (
        raw["family"] != family
        or raw["method"] != method
        or method not in METHODS + VARIANTS
        or details["method"] != method
        or execution["producer_id"] != f"{family}-{method}"
        or status not in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED")
        or runtime not in ("UNVERIFIED", "FAIL", "PASS")
        or details["reference_validation"] != "UNVERIFIED"
        or success != (raw["field"] is not None)
        or elapsed < 0
        or wall < elapsed
        or other < 0
        or any(ds.number(x) < 0 for x in stages.values())
        or abs(elapsed - other - sum(ds.number(x) for x in stages.values())) > 1e-10
    ):
        raise ValueError("Inconsistent execution, label, clock or field")
    ranking = ["ADAPT", "CORRECT", "FALLBACK", "ACCEPT"]
    if actions != [a for a in ranking if a in actions]:
        raise ValueError("Unbounded or out-of-order policy")
    if method in ("classical", "neural", "corrected"):
        if (
            runtime != "UNVERIFIED"
            or (method != "corrected" and actions)
            or (method == "corrected" and success and actions != ["CORRECT"])
        ):
            raise ValueError("Control mislabelled as policy")
    elif success and (
        ("ACCEPT" in actions) != (runtime == "PASS") or runtime == "UNVERIFIED"
    ):
        raise ValueError("Missing or unwarranted acceptance")
    if success:
        for action in ("CORRECT", "FALLBACK"):
            stage = "correction" if action == "CORRECT" else "fallback"
            if (action in actions) != (stage in stages):
                raise ValueError("Missing or unreported solver work")
        field = ds.obj(raw["field"])
        if family == "transport":
            if len(ds.items(field["edges"])) != 513:
                raise ValueError("P0 mesh changed")
        elif len(ds.items(field["coordinates"])) != 1089:
            raise ValueError("P1 mesh changed")
    if method == "classical":
        if raw["model_sha256"] is not None:
            raise ValueError("Classical control must be independent")
    else:
        ds._hash(raw["model_sha256"])
    attempts = ds.rows(evidence.get("attempts", []))
    interface = ds.obj(evidence.get("interface", {}))
    if family != "poisson" and method != "neural" and success:
        count = ds.integer(evidence["steps"], 1)
        committed = [a for a in attempts if a["committed"] is True]
        if (
            ds.integer(evidence["committed"]) != count
            or len(committed) != count
            or [a["step"] for a in committed] != list(range(1, count + 1))
            or evidence["checkpoint_times"] != ds.TIMES
        ):
            raise ValueError("Invalid transient history")
        if family == "heat":
            if count != 64 or any(
                ds.obj(a["metrics"])["valid"] is not True for a in committed
            ):
                raise ValueError("Rejected heat step committed")
        elif (
            not 0 < ds.number(evidence["cfl"]) <= 0.5
            or count % 4
            or max(
                ds.number(evidence[k])
                for k in (
                    "max_mass_drift",
                    "cell_balance",
                    "max_block_imbalance",
                    "max_energy_growth",
                )
            )
            > 1e-12
        ):
            raise ValueError("Invalid transport balance")
    # Keep subsolves, steps and sweeps distinct for cross-family reports.
    local = sum(ds.integer(x) for x in ds.items(interface.get("local_attempts", [])))
    local += sum(
        ds.integer(ds.obj(a["strip"])["attempts"]) for a in attempts if "strip" in a
    )
    sweeps = ds.integer(interface.get("sweeps", 0))
    sweeps += sum(
        len(ds.items(ds.obj(a["strip"])["exchanges"])) for a in attempts if "strip" in a
    )
    steps = sum(a["mode"] == "correction" for a in attempts)
    recovered = sum(a["mode"] == "fallback" for a in attempts)
    score = evidence.get("score")
    if family == "poisson" and "prediction" in evidence:
        score = ds.obj(evidence["prediction"])["relative_residual"]
    return {
        "execution": status,
        "runtime": runtime,
        "actions": actions,
        "seconds": wall,
        "solver_seconds": elapsed,
        "stages": stages,
        "other_seconds": other,
        "adapter_seconds": wall - elapsed,
        "accepted": success and "ACCEPT" in actions,
        "direct": success and actions == ["ACCEPT"],
        "corrected": "CORRECT" in actions,
        "fallback": "FALLBACK" in actions,
        "sweeps": sweeps,
        "subsolves": local,
        "correction_steps": steps,
        "fallback_steps": recovered,
        "score": score,
        "cutoff": evidence.get("threshold"),
        "shared_flux_weight": evidence.get("mean_proposal_weight"),
        "partition_steps": sum(
            a["mode"] in ("proposal", "correction") for a in attempts
        )
        if family == "transport" and evidence.get("partitioned")
        else 0,
    }


def observe(group: ds.Record, method: str, raw: ds.Record) -> ds.Record:
    """Check execution first, then assess continuous error outside the query."""
    require_development(group)
    family = ds.text(group["benchmark"])
    observation = _trace(family, method, raw)
    limit = 0.05 if group["profile"] == "id" else 0.1
    field = raw["field"]
    metrics = (
        None
        if field is None
        else measure_physical(family, ds.parameters(group), ds.obj(field))
    )
    return {
        "group": group["group_id"],
        "profile": group["profile"],
        "family": family,
        "method": method,
        "intervention": raw["intervention"],
        "limit": limit,
        "validation": grade(family, metrics, limit),
        "metrics": metrics,
        "error": metrics["primary"] if metrics is not None else None,
        "field_sha256": ds.digest(ds.encode(field)) if field is not None else None,
        **observation,
    }


def table(rows: list[ds.Record], *, scheduled: int) -> ds.Record:
    """Aggregate one specified cell with every scheduled attempt in the denominator."""
    if len(rows) != scheduled or scheduled <= 0:
        raise ValueError("Missing or excess scheduled attempts")
    passed = sum(
        r["execution"] == "SUCCESS" and r["validation"] == "PASS" for r in rows
    )
    failed = sum(r["execution"] != "SUCCESS" for r in rows)
    unverified = sum(r["validation"] == "UNVERIFIED" for r in rows)
    misses = sum(r["validation"] == "FAIL" for r in rows)
    if passed + misses + unverified != scheduled:
        raise ValueError("Inconsistent validation status")
    errors = [ds.number(r["error"]) for r in rows if r["error"] is not None]
    direct = sum(bool(r["direct"]) for r in rows)
    accepted = sum(bool(r["accepted"]) for r in rows)
    false = sum(r["validation"] == "FAIL" and bool(r["accepted"]) for r in rows)
    return {
        "scheduled": scheduled,
        "execution_failures": failed,
        "pass": passed,
        "miss": misses,
        "unverified": unverified,
        "measured": len(errors),
        "fraction": passed / scheduled,
        "wilson": wilson(passed, scheduled),
        "max_relative_error": max(errors, default=None),
        "median_seconds": median(ds.number(r["seconds"]) for r in rows),
        "accepted": accepted,
        "direct": direct,
        "false_accepts": false,
        "false_per_query": false / scheduled,
        "false_per_accepted": false / accepted if accepted else None,
        "corrections": sum(bool(r["corrected"]) for r in rows),
        "fallbacks": sum(bool(r["fallback"]) for r in rows),
    }
