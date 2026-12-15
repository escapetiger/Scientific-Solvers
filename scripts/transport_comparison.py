"""Private signed transport comparison, trajectory calibration and offline checks."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_transport import (
    probe_transport,
    solve_transport,
    step_count,
)
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import METHODS
from scientific_solvers.trajectory import fit_trajectory, restore_gate

ROOT = Path("research/contracts")
FILES = (
    "strategy",
    "trajectory",
    "coordinated_transport",
    "_transport_torch",
    "_spectral_torch",
)
FAULTS = ("midpoint", "seam", "recover", "exhausted")


def identities():
    spec = ds.decode((ROOT / "stage1-models.json").read_bytes())
    sources = {
        name: ds.digest(Path(f"src/scientific_solvers/{name}.py").read_bytes())
        for name in FILES
    }
    return dict(
        model_sha256=spec["trials"]["transport"]["model_sha256"],
        dataset_sha256=spec["dataset_sha256"],
        source_sha256=ds.digest(ds.encode(sources)),
    )


def orders(calibration):
    groups = proposed_groups("transport")
    if calibration:
        for g in groups:
            if g["role"] == "calibration":
                yield g, "probe", None
    else:
        selected = [g for g in groups if g["role"] == "validation"][:8]
        for i, g in enumerate(selected):
            for method in (
                METHODS[i % 4 :] + METHODS[: i % 4] + ("no_gate", "no_partition")
            ):
                yield g, method, None
        for g in selected[:2]:
            for fault in FAULTS:
                yield g, "hybrid", fault


def run(model_path, calibration):
    from scientific_solvers import _spectral_torch as op
    from scientific_solvers._transport_torch import transport_provider

    identity = identities()
    model, _ = op.load_model(
        model_path, identity["model_sha256"], "transport", identity["dataset_sha256"]
    )
    gate = (
        None
        if calibration
        else restore_gate(
            "transport",
            ds.decode((ROOT / "transport-calibration.json").read_bytes()),
            **identity,
        )
    )
    records = []
    for group, method, fault in orders(calibration):
        p = ds.parameters(group)
        provider = transport_provider(model, p)
        at = step_count(p) // 2 + 1

        def predict(j, edges, ids, t):
            values = provider(j, edges, ids, t)
            if fault and j == 1:
                values[at - 1, -1 if fault == "seam" else 0] += 0.25
            return values

        if calibration:
            field, report = probe_transport(p, predict)
        else:
            field, report = solve_transport(
                p,
                method,
                predict=predict,
                gate=gate,
                fail_correction_step=at if fault in ("recover", "exhausted") else None,
                fail_fallback_step=at if fault == "exhausted" else None,
            )
        if fault or report["status"] != "SUCCESS":
            print(
                p["c"],
                fault,
                method,
                report["status"],
                [a["action"] for a in report["details"]["actions"]],
            )
        records.append(
            dict(
                group=group["group_id"],
                method=method,
                fault=fault,
                field=field,
                report=report,
            )
        )
    if (
        "scientific_solvers.validation" in sys.modules
        or "scientific_solvers.assessment" in sys.modules
    ):
        raise RuntimeError("Unexpected offline validator in query process")
    print("Completed", len(records), "trajectories")
    return {"identity": identity, "records": records}


def aligned(path, calibration):
    from scientific_solvers.validation import _verified

    content = ds.decode(path.read_bytes())
    if content["identity"] != identities():
        raise ValueError("Artifact mismatch")
    for (g, method, fault), record in zip(
        orders(calibration), content["records"], strict=True
    ):
        if (record["group"], record["method"], record["fault"]) != (
            g["group_id"],
            method,
            fault,
        ):
            raise ValueError("Unknown group or incomplete pairing")
        report = record["report"]
        detail = report["details"]
        facts = detail["evidence"]
        success = fault != "exhausted"
        if (
            report["status"] != ("SUCCESS" if success else "FAILED")
            or detail["reference_validation"] != "UNVERIFIED"
            or success != (record["field"] is not None)
            or min(detail["stages"].values()) < 0
            or detail["other_seconds"] < 0
            or abs(
                sum(detail["stages"].values())
                + detail["other_seconds"]
                - report["elapsed_seconds"]
            )
            > 1e-12
        ):
            raise ValueError("Execution, timing or reference access mismatch")
        if method != "neural":
            count = step_count(ds.parameters(g))
            committed = [a for a in facts["attempts"] if a["committed"]]
            if (
                [a["step"] for a in committed]
                != list(range(1, 1 + (count if success else count // 2)))
                or facts["steps"] != count
                or facts["committed"] != len(committed)
                or facts["dt"] != 0.25 / count
                or not 0 < facts["cfl"] <= 0.5
                or facts["velocity"] != ds.parameters(g)["c"]
                or count % 4
                or (success and facts["cell_balance"] > 1e-12)
            ):
                raise ValueError("Invalid clock, balance or repeated commit")
            for a in committed:
                if max(a["mass_drift"], a["energy_growth"], a["left_balance"]) > 1e-12:
                    raise ValueError("Conservation or stability failure")
        metrics = None
        if success:
            if record["field"]["times"] != ds.TIMES or record["field"]["edges"] != [
                i / 512 for i in range(513)
            ]:
                raise ValueError("Missing or incompatible P0 observation")
            metrics = _verified("transport", ds.parameters(g), record["field"])
        yield record, metrics, ds.parameters(g)


def fit(path):
    started = perf_counter()
    pairs = {}
    wall = 0.0
    for r, m, p in aligned(path, True):
        report = r["report"]
        wall += report["elapsed_seconds"]
        facts = report["details"]["evidence"]
        if not facts["calibration_probe"] or report["details"]["actions"]:
            raise ValueError("Calibration must precede policy decisions")
        pairs[r["group"]] = (facts["score"], m["primary"])
    fit = fit_trajectory("transport", pairs, **identities())
    fit.update(
        record_sha256=ds.digest(path.read_bytes()),
        query_seconds=wall,
        offline_seconds=perf_counter() - started,
    )
    return fit


def summarize(path):
    nominal = {}
    interventions = {}
    baselines = {}
    rows = []
    for r, m, p in aligned(path, False):
        method, fault = r["method"], r["fault"]
        detail = r["report"]["details"]
        facts = detail["evidence"]
        actions = [a["action"] for a in detail["actions"]]
        attempts = facts.get("attempts", [])
        sign = "negative" if p["c"] < 0 else "positive"
        row = {
            "group": r["group"],
            "sign": sign,
            "method": method,
            "fault": fault,
            "actions": actions,
            "field_sha256": ds.digest(ds.encode(r["field"])),
            "status": r["report"]["status"],
            "errors": m["relative"] if m else None,
            "steps": [[a["step"], a["mode"], a["committed"]] for a in attempts],
        }
        rows.append(row)
        if fault is None:
            row.update(
                seconds=r["report"]["elapsed_seconds"],
                mass=facts.get("max_mass_drift"),
                energy=facts.get("energy_ratios", [None])[-1],
                weight=facts.get("mean_proposal_weight"),
                balance=facts.get("cell_balance"),
                block=facts.get("max_block_imbalance"),
                cfl=facts.get("cfl"),
            )
            nominal.setdefault(method, []).append(row)
            baselines[r["group"], method] = r["field"]["values"]
        else:
            at = step_count(p) // 2 + 1
            retry = [a for a in attempts if a["step"] == at]
            modes = [a["mode"] for a in retry]
            expected = ["proposal", "correction"] + (
                ["fallback"] if fault in ("recover", "exhausted") else []
            )
            if (
                modes != expected
                or any(a["committed"] for a in retry[:-1])
                or retry[-1]["committed"] != (fault != "exhausted")
            ):
                raise ValueError("Wrong restart step or commit")
            if (
                abs(retry[0]["jump"] - abs(p["c"]) * 0.125) > 1e-12
                or abs(facts["max_halo_jump"] - 0.25) > 1e-12
                or facts["invalid_pairs"] != 1
                or any(
                    a["restart_from"] != at - 1
                    for a in detail["actions"]
                    if a["action"] != "ACCEPT"
                )
            ):
                raise ValueError("Missed interface corruption or wrong restart state")
            if fault == "exhausted" and (
                facts["committed"] != at - 1
                or len(facts["partial_values"]) != 3
                or facts["checkpoint_times"] != ds.TIMES[:3]
                or "ACCEPT" in actions
            ):
                raise ValueError("Invalid failed prefix")
            prefix = r["field"]["values"] if m else facts["partial_values"]
            if prefix[:3] != baselines[r["group"], "hybrid"][:3]:
                raise ValueError("The rejected step changed trusted history")
            interventions[sign + "_" + fault] = dict(
                actions=actions,
                modes=modes,
                at=at,
                committed=facts["committed"],
                jump=retry[0]["jump"],
                primary=m["primary"] if m else None,
            )
    comparison = {}
    for control, partition in (("corrected", "no_gate"), ("no_partition", "hybrid")):
        difference = max(
            abs(x - y)
            for row in nominal[control]
            for a, b in zip(
                baselines[row["group"], control],
                baselines[row["group"], partition],
                strict=True,
            )
            for x, y in zip(a, b, strict=True)
        )
        if difference > 1e-10:
            raise ValueError("Partition and single-region fluxes differ")
        comparison[control + "_versus_" + partition] = difference

    def stats(samples):
        fields = dict(
            groups=len(samples),
            median_seconds=median(s["seconds"] for s in samples),
            pass_005=sum(max(s["errors"][1:]) <= 0.05 for s in samples),
            relative_max=[
                max(x) for x in zip(*(s["errors"] for s in samples), strict=True)
            ],
            corrections=sum("CORRECT" in s["actions"] for s in samples),
            fallbacks=sum("FALLBACK" in s["actions"] for s in samples),
        )
        if samples[0]["mass"] is not None:
            fields.update(
                max_mass_drift=max(r["mass"] for r in samples),
                max_cell_imbalance=max(r["balance"] for r in samples),
                max_block_imbalance=max(r["block"] for r in samples),
                min_final_energy_ratio=min(r["energy"] for r in samples),
                max_cfl=max(r["cfl"] for r in samples),
                median_proposal_weight=median(r["weight"] for r in samples),
            )
        return fields

    result = {
        method: {
            sign: stats([s for s in samples if sign == "all" or s["sign"] == sign])
            for sign in ("positive", "negative", "all")
        }
        for method, samples in nominal.items()
    }
    return dict(
        scope="Eight signed validation trajectories, six methods, eight separate interventions",
        record_sha256=ds.digest(path.read_bytes()),
        calibration_sha256=ds.digest(
            (ROOT / "transport-calibration.json").read_bytes()
        ),
        signature_sha256=ds.digest(
            ds.encode(
                [{k: v for k, v in row.items() if k != "seconds"} for row in rows]
            )
        ),
        times=ds.TIMES,
        nominal=result,
        faults=interventions,
        comparisons=comparison,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["probe", "fit", "validate", "report"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage in ("probe", "validate"):
        ds.write_json(args.output, run(args.source, args.stage == "probe"))
    else:
        value = fit(args.source) if args.stage == "fit" else summarize(args.source)
        with args.output.open("x") as out:
            print(
                json.dumps(value, indent=2, allow_nan=False, sort_keys=True), file=out
            )
        print(value.get("nominal", {}).get("hybrid", value))
