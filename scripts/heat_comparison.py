"""Private heat calibration, gated validation and offline paired assessment."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_heat import probe_heat, solve_heat
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import METHODS
from scientific_solvers.trajectory import fit_trajectory, restore_gate

ROOT = Path("research/contracts")
FILES = (
    "strategy",
    "trajectory",
    "coordinated_heat",
    "_heat_fem",
    "schwarz",
    "_spectral_torch",
)
FAULTS = ("jump", "scale", "recover", "exhausted")


def identities():
    spec = ds.decode((ROOT / "stage1-models.json").read_bytes())
    sources = {
        name: ds.digest(Path(f"src/scientific_solvers/{name}.py").read_bytes())
        for name in FILES
    }
    return dict(
        model_sha256=spec["trials"]["heat"]["model_sha256"],
        dataset_sha256=spec["dataset_sha256"],
        source_sha256=ds.digest(ds.encode(sources)),
    )


def orders(calibration):
    groups = proposed_groups("heat")
    if calibration:
        for g in groups:
            if g["role"] == "calibration":
                yield g, "probe", None
    else:
        selected = [g for g in groups if g["role"] == "validation"][:8]
        for i, g in enumerate(selected):
            for method in METHODS[i % 4 :] + METHODS[: i % 4] + ("no_gate",):
                yield g, method, None
        for fault in FAULTS:
            yield selected[0], "hybrid", fault


def run(model_path, calibration):
    from scientific_solvers import _spectral_torch as op

    identity = identities()
    model, _ = op.load_model(
        model_path, identity["model_sha256"], "heat", identity["dataset_sha256"]
    )
    gate = (
        None
        if calibration
        else restore_gate(
            "heat", ds.decode((ROOT / "heat-calibration.json").read_bytes()), **identity
        )
    )
    records = []
    for group, method, fault in orders(calibration):
        p = ds.parameters(group)

        def predict(j, xy, t):
            frames = (
                op.predict("heat", model, p, op._tensor(xy), list(t))
                .numpy()
                .copy(order="C")
            )
            if fault == "scale":
                frames[32] *= 0.5
            elif fault and j == 1:
                (center,) = [
                    i
                    for i, (x, y) in enumerate(xy)
                    if (round(x * 32), round(y * 32)) == (16, 16)
                ]
                frames[32, center] += 0.25
            return frames

        if calibration:
            field, report = probe_heat(p, predict)
        else:
            field, report = solve_heat(
                p,
                method,
                predict=predict,
                gate=gate,
                fail_block_step=33 if fault in ("recover", "exhausted") else None,
                fallback_iterations=1 if fault == "exhausted" else 1000,
            )
        if fault or report["status"] != "SUCCESS":
            print(
                fault,
                method,
                report["status"],
                report["message"],
                report["details"]["actions"],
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
            committed = [a for a in facts["attempts"] if a["committed"]]
            if [a["step"] for a in committed] != list(range(1, 65 if success else 33)):
                raise ValueError("Missing or repeated commit")
            energy = facts["initial_energy"]
            for a in committed:
                m = a["metrics"]
                if (
                    not m["valid"]
                    or m["energy"] > energy + 1e-12
                    or abs(m["balance"]) > 1e-10
                    or m["boundary"] > 1e-10
                    or (a["mode"] != "proposal" and m["defect"] > 1e-9)
                    or ("global" in a and a["global"]["ksp_reason"] <= 0)
                    or (
                        "strip" in a
                        and (
                            a["strip"]["min_reason"] <= 0
                            or a["strip"]["exchanges"][-1] > 1e-10
                        )
                    )
                ):
                    raise ValueError("Invalid energy, convergence or boundary evidence")
                energy = m["energy"]
        metrics = None
        if success:
            if record["field"]["times"] != ds.TIMES:
                raise ValueError("Missing observation")
            metrics = _verified("heat", ds.parameters(g), record["field"])
        yield record, metrics


def fit(path):
    started = perf_counter()
    pairs = {}
    wall = 0.0
    for r, m in aligned(path, True):
        report = r["report"]
        wall += report["elapsed_seconds"]
        facts = report["details"]["evidence"]
        if not facts["calibration_probe"] or report["details"]["actions"]:
            raise ValueError("Calibration must precede policy decisions")
        pairs[r["group"]] = (facts["score"], m["primary"])
    fit = fit_trajectory("heat", pairs, **identities())
    fit.update(
        record_sha256=ds.digest(path.read_bytes()),
        query_seconds=wall,
        offline_seconds=perf_counter() - started,
    )
    return fit


def summarize(path):
    nominal = {}
    interventions = {}
    reference = {}
    rows = []
    balances = []
    energies = []
    for r, m in aligned(path, False):
        method, fault = r["method"], r["fault"]
        detail = r["report"]["details"]
        facts = detail["evidence"]
        actions = [a["action"] for a in detail["actions"]]
        attempts = facts.get("attempts", [])
        balances.extend(
            abs(a["metrics"]["balance"]) for a in attempts if a["committed"]
        )
        if method != "neural":
            energies.append(
                facts["initial_energy"]
                - next(
                    a["metrics"]["energy"] for a in reversed(attempts) if a["committed"]
                )
            )
        row = {
            "group": r["group"],
            "method": method,
            "fault": fault,
            "actions": actions,
            "field_sha256": ds.digest(ds.encode(r["field"])),
            "status": r["report"]["status"],
            "errors": m["relative"] if m else None,
            "steps": [
                [
                    a["step"],
                    a["mode"],
                    a["committed"],
                    a.get("global", {}).get("iterations"),
                    a.get("strip", {}).get("attempts"),
                ]
                for a in attempts
            ],
        }
        rows.append(row)
        if fault is None:
            row["seconds"] = r["report"]["elapsed_seconds"]
            nominal.setdefault(method, []).append(row)
            if method == "classical":
                reference[r["group"]] = r["field"]
        else:
            retry = [a for a in attempts if a["step"] == 33]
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
            if fault == "scale":
                if retry[0]["score"] <= facts["threshold"]:
                    raise ValueError("Injected amplitude did not breach threshold")
            elif abs(facts["exchange"][32]["jump"] - 0.25) > 1e-12:
                raise ValueError("Missed interface corruption")
            if len(retry) == 3 and retry[1]["strip"]["attempts"] != 2:
                raise ValueError("Fallback skipped a partial update")
            if fault == "exhausted" and (
                retry[-1]["global"]["ksp_reason"] >= 0
                or facts["committed"] != 32
                or len(facts["partial_values"]) != 3
                or facts["checkpoint_times"] != ds.TIMES[:3]
                or "ACCEPT" in actions
            ):
                raise ValueError("Invalid failed prefix")
            interventions[fault] = dict(
                actions=actions,
                modes_at_33=modes,
                committed=facts["committed"],
                final_ksp=retry[-1].get("global"),
                primary=m["primary"] if m else None,
            )
    comparison = {}

    def indexed(field):
        coordinates = [(round(x * 32), round(y * 32)) for x, y in field["coordinates"]]
        return [
            dict(zip(coordinates, values, strict=True)) for values in field["values"]
        ]

    for r in ds.decode(path.read_bytes())["records"]:
        if r["fault"] is None:
            baseline = indexed(reference[r["group"]])
            candidate = indexed(r["field"])
            diffs = [
                max(abs(a[k] - b[k]) for k in a)
                for a, b in zip(baseline, candidate, strict=True)
            ]
            comparison.setdefault(r["method"], []).append(diffs)
    result = {}
    for method, samples in nominal.items():
        result[method] = dict(
            groups=len(samples),
            median_seconds=median(s["seconds"] for s in samples),
            pass_005=sum(max(s["errors"][1:]) <= 0.05 for s in samples),
            relative_max=[
                max(x) for x in zip(*(s["errors"] for s in samples), strict=True)
            ],
            nodal_max_vs_global=[max(x) for x in zip(*comparison[method], strict=True)],
            corrections=sum("CORRECT" in s["actions"] for s in samples),
            fallbacks=sum("FALLBACK" in s["actions"] for s in samples),
        )
    if max(result["no_gate"]["nodal_max_vs_global"]) > 1e-9:
        raise ValueError("Partition and global integrations differ")
    return dict(
        scope="Eight validation trajectories, additional unconditional strip suffix and four separate interventions",
        record_sha256=ds.digest(path.read_bytes()),
        calibration_sha256=ds.digest((ROOT / "heat-calibration.json").read_bytes()),
        signature_sha256=ds.digest(
            ds.encode(
                [{k: v for k, v in row.items() if k != "seconds"} for row in rows]
            )
        ),
        times=ds.TIMES,
        nominal=result,
        faults=interventions,
        largest_balance=max(balances),
        minimum_energy_drop=min(energies),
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
        print(value)
