"""Run a private validation comparison or independently score two completed runs."""

import argparse
from pathlib import Path
from statistics import median

from scientific_solvers import dataset as ds
from scientific_solvers import poisson_runtime
from scientific_solvers.coordinated_poisson import solve_poisson
from scientific_solvers.poisson_recovery import calibrated_criterion
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import METHODS

FAULTS = ("scale", "jump", "local", "exhausted")


def orders():
    groups = [g for g in proposed_groups("poisson") if g["role"] == "validation"][:8]
    for i, g in enumerate(groups):
        k = i % len(METHODS)
        for method in METHODS[k:] + METHODS[:k]:
            yield g, method, None
    for fault in FAULTS:
        yield groups[0], "hybrid", fault


def run(model_path):
    from scientific_solvers import _spectral_torch as op

    root = Path("research/contracts")
    spec = ds.decode((root / "stage1-models.json").read_bytes())
    digest = spec["trials"]["poisson"]["model_sha256"]
    data = spec["dataset_sha256"]
    model, _ = op.load_model(model_path, digest, "poisson", data)
    calibration = (root / "poisson-calibration.json").read_bytes()
    criterion = calibrated_criterion(
        ds.decode(calibration),
        model_sha256=digest,
        dataset_sha256=data,
        assembled_sha256=ds.digest(Path(poisson_runtime.__file__).read_bytes()),
    )
    records = []
    for group, method, fault in orders():
        p = ds.parameters(group)

        def predict(j, xy):
            values = op.predict("poisson", model, p, op._tensor(xy), []).tolist()
            if fault == "jump" and j == 1:
                (center,) = [
                    i
                    for i, (x, y) in enumerate(xy)
                    if (round(x * 32), round(y * 32)) == (16, 16)
                ]
                values[center] += 0.25
            if fault in ("scale", "local", "exhausted"):
                values = [0.5 * v for v in values]
            return tuple(values)

        candidate, execution = solve_poisson(
            p,
            method,
            predict=predict if method != "classical" else None,
            criterion=criterion,
            fail_block=1 if fault in ("local", "exhausted") else None,
            fallback_iterations=1 if fault == "exhausted" else 1000,
        )
        field = (
            None
            if candidate is None
            else {
                "coordinates": [list(x) for x in candidate.coordinates],
                "triangles": [list(x) for x in candidate.triangles],
                "values": [list(candidate.values)],
            }
        )
        records.append(
            {
                "group": group["group_id"],
                "method": method,
                "fault": fault,
                "field": field,
                "execution": execution,
            }
        )
        if fault is not None:
            print(
                fault,
                execution["status"],
                [a["action"] for a in execution["details"]["actions"]],
            )
    return {
        "model_sha256": digest,
        "calibration_sha256": ds.digest(calibration),
        "records": records,
    }


def score(path):
    from scientific_solvers.validation import _verified

    content = ds.decode(path.read_bytes())
    metrics = []
    for (group, method, fault), row in zip(orders(), content["records"], strict=True):
        if (row["group"], row["method"], row["fault"]) != (
            group["group_id"],
            method,
            fault,
        ):
            raise ValueError("Missing or reordered case")
        execution = row["execution"]
        detail = execution["details"]
        facts = detail["evidence"]
        actions = [item["action"] for item in detail["actions"]]
        wall = execution["elapsed_seconds"]
        stages = detail["stages"]
        expected = "FAILED" if fault == "exhausted" else "SUCCESS"
        if (
            execution["status"] != expected
            or (row["field"] is None) != (expected == "FAILED")
            or detail["method"] != method
            or detail["reference_validation"] != "UNVERIFIED"
            or min(stages.values()) < 0
            or detail["other_seconds"] < 0
            or abs(sum(stages.values()) + detail["other_seconds"] - wall) > 1e-12
            or ("CORRECT" in actions) != ("correction" in stages)
            or ("FALLBACK" in actions) != ("fallback" in stages)
            or (method == "hybrid" and ("ACCEPT" in actions) != (expected == "SUCCESS"))
            or detail["runtime_validation"]
            != (
                "PASS" if method == "hybrid" and expected == "SUCCESS" else "UNVERIFIED"
            )
        ):
            raise ValueError("Invalid trace, execution, field or cost")
        if (
            fault
            and actions
            != {
                "scale": ["CORRECT", "ACCEPT"],
                "jump": ["ADAPT", "CORRECT", "ACCEPT"],
                "local": ["CORRECT", "FALLBACK", "ACCEPT"],
                "exhausted": ["CORRECT", "FALLBACK"],
            }[fault]
        ):
            raise ValueError("Unexpected fault trace")
        if fault == "jump" and (
            abs(facts["exchange"]["jump"] - 0.25) > 1e-12
            or facts["exchange"]["discarded"] != 2
        ):
            raise ValueError("Corruption not isolated")
        if fault in ("local", "exhausted") and (
            facts["correction"]["status"] != "FAILED"
            or facts["fallback"]["status"] != expected
            or facts["interface"]["local_attempts"] != [1, 1]
        ):
            raise ValueError("Lost failed subsolve")
        if fault == "exhausted" and facts["fallback"]["details"]["iterations"] != 1:
            raise ValueError("Wrong bounded fallback")
        primary = None
        if row["field"] is not None:
            primary = _verified("poisson", ds.parameters(group), row["field"])[
                "primary"
            ]
        metrics.append(
            {
                "group": row["group"],
                "method": method,
                "fault": fault,
                "status": expected,
                "actions": actions,
                "field_sha256": ds.digest(ds.encode(row["field"])),
                "error": primary,
                "seconds": wall,
                "stages": stages,
                "subsolves": sum(facts.get("interface", {}).get("local_attempts", [])),
                "cg_iterations": facts.get(
                    "fallback", facts.get("classical", facts.get("correction", {}))
                )
                .get("details", {})
                .get("iterations"),
            }
        )
    return metrics


def summarize(path, metrics):
    report = {
        "record_sha256": ds.digest(path.read_bytes()),
        "nominal": {},
        "faults": [],
    }
    for method in METHODS:
        rows = [r for r in metrics if r["method"] == method and r["fault"] is None]
        report["nominal"][method] = {
            "queries": len(rows),
            "pass_005": sum(r["error"] <= 0.05 for r in rows),
            "worst": max(r["error"] for r in rows),
            "median_seconds": median(r["seconds"] for r in rows),
            "corrected": sum("CORRECT" in r["actions"] for r in rows),
            "fallback": sum("FALLBACK" in r["actions"] for r in rows),
            "direct": sum(r["actions"] == ["ACCEPT"] for r in rows),
        }
    for r in metrics:
        if r["fault"]:
            report["faults"].append(
                {
                    k: r[k]
                    for k in (
                        "fault",
                        "status",
                        "actions",
                        "error",
                        "subsolves",
                        "cg_iterations",
                    )
                }
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--score", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.model:
        if not args.output:
            parser.error("--model requires --output")
        ds.write_json(args.output, run(args.model))
    else:
        reports = []
        reference = None
        for path in args.score:
            metrics = score(path)
            signature = ds.digest(
                ds.encode(
                    [
                        {k: v for k, v in m.items() if k not in ("seconds", "stages")}
                        for m in metrics
                    ]
                )
            )
            if reference and reference != signature:
                raise ValueError(
                    "Fields, actions, iteration counts or errors differ on replay"
                )
            reference = signature
            reports.append(summarize(path, metrics))
        value = {
            "scope": "first eight Poisson validation groups and four separate interventions",
            "replay_sha256": reference,
            "runs": reports,
        }
        if args.output:
            ds.write_json(args.output, value)
        print(value)
