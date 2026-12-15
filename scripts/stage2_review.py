"""Audit the private Stage 2 report and replay its development demonstrations."""

import argparse
import json
import sys
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import load_operator, run_case, verify_binding
from scientific_solvers.development import PROFILES, groups
from scientific_solvers.strategy import METHODS

ROOT = Path("research/contracts")
INDEX = ROOT / "interim-2.json"
REPORT = Path("docs/reports/interim-2.md")
FILES = """docs/project/scope-and-deliverables.md docs/project/test-schedule-v2.md docs/project/decision-log.md docs/project/benchmark-cards.md docs/reports/interim-1.md docs/reports/stage1-review.md docs/reports/poisson-strips.md docs/development/poisson-recovery.md docs/development/hybrid-routes.md docs/development/heat-routes.md docs/development/transport-routes.md docs/development/research-matrix.md docs/development/toolbox.md research/contracts/interim-1.json research/contracts/stage1-models.json research/contracts/test-definition-draft.json research/contracts/poisson-calibration.json research/contracts/poisson-recovery.json research/contracts/poisson-strips.json research/contracts/poisson-routes.json research/contracts/heat-calibration.json research/contracts/heat-routes.json research/contracts/transport-calibration.json research/contracts/transport-routes.json research/contracts/matrix-draft.json research/contracts/hybrid-policy.json research/contracts/integration-evidence.json scripts/compare_routes.py examples/solve.py src/scientific_solvers/benchmark.py src/scientific_solvers/physical_metrics.py src/scientific_solvers/development.py src/scientific_solvers/outcomes.py
docs/reports/interim-2.md docs/reports/stage2-review.md docs/development/stage2-demo.md scripts/stage2_review.py""".split()


def read(name):
    return ds.decode((ROOT / (name + ".json")).read_bytes())


def table_lines():
    data = read("integration-evidence")["nominal"]
    for family in ds.BENCHMARKS:
        for method in METHODS:
            block = data[family][method]
            fields = [
                family,
                method,
                *[format(block[p]["max_relative_error"], ".6f") for p in PROFILES],
                str(sum(v["pass"] for v in block.values())) + "/8",
            ]
            yield "| " + " | ".join(fields) + " |"


def plan():
    for g in groups("integration"):
        if g["profile"] == "id":
            for fault in (None, "reject", "recover", "exhaust"):
                yield g, fault


def demo(model_dir, output):
    if Path(".local").exists() or Path("/data").exists():
        raise PermissionError("Use the isolated demonstration command")
    operators = {
        f: load_operator(f, model_dir / (f + ".pt"), contracts=ROOT)
        for f in ds.BENCHMARKS
    }
    rows = []
    for group, fault in plan():
        f = group["benchmark"]
        record = run_case(
            f, ds.parameters(group), "hybrid", operators[f], intervention=fault
        )
        rows.append({"group": group["group_id"], "query": record})
    if any(
        "scientific_solvers." + name in sys.modules
        for name in ("assessment", "physical_metrics", "outcomes", "validation")
    ):
        raise RuntimeError("Unexpected offline import")
    ds.write_json(output, {"policy": verify_binding(ROOT), "rows": rows})
    print("Demo queries", len(rows))


def summarize(path):
    from scientific_solvers.outcomes import observe

    data = ds.decode(path.read_bytes())
    if data["policy"] != verify_binding(ROOT):
        raise ValueError("Wrong demonstration policy")
    observations = []
    for (g, fault), record in zip(plan(), data["rows"], strict=True):
        if record["group"] != g["group_id"] or record["query"]["intervention"] != fault:
            raise ValueError("Unexpected demonstration order")
        item = observe(g, "hybrid", record["query"])
        expected = {
            None: ["ACCEPT"],
            "reject": ["CORRECT", "ACCEPT"],
            "recover": ["CORRECT", "FALLBACK", "ACCEPT"],
            "exhaust": ["CORRECT", "FALLBACK"],
        }[fault]
        if g["benchmark"] == "poisson" and fault:
            expected.insert(0, "ADAPT")
        if (
            item["actions"] != expected
            or item["execution"] != ("FAILED" if fault == "exhaust" else "SUCCESS")
            or (item["validation"] != ("UNVERIFIED" if fault == "exhaust" else "PASS"))
        ):
            raise ValueError("Incorrect recovery, acceptance or error")
        observations.append(
            {
                k: item[k]
                for k in (
                    "family",
                    "intervention",
                    "actions",
                    "execution",
                    "validation",
                    "error",
                    "field_sha256",
                )
            }
        )
    return {
        "record_sha256": ds.digest(path.read_bytes()),
        "signature_sha256": ds.digest(ds.encode(observations)),
        "attempts": len(observations),
        "successes": sum(x["execution"] == "SUCCESS" for x in observations),
        "exhausted": sum(x["execution"] == "FAILED" for x in observations),
    }


def verify_report():
    report = REPORT.read_text().splitlines()
    for line in table_lines():
        if report.count(line) != 1:
            raise ValueError(f"Incorrect report table row {line}")
    integration = read("integration-evidence")
    if (
        integration["denied"] != 12
        or integration["records"] != 228
        or integration["policy"] != verify_binding(ROOT)
    ):
        raise ValueError("Invalid integrated evidence")
    for f in ds.BENCHMARKS:
        fit = read(f + "-calibration")
        if fit["model_sha256"] != read("stage1-models")["trials"][f]["model_sha256"]:
            raise ValueError("Calibration mismatch")
        if f == "poisson":
            data = fit["methods"]["assembled"]
            cutoff, accepted, false = (
                data["cutoff"],
                data["calibration"]["accepted"],
                data["calibration"]["false_accepts"],
            )
        else:
            cutoff, accepted, false = (
                fit["cutoff"],
                fit["accepted"],
                fit["false_accepts"],
            )
        if report.count(f"| {f} | {cutoff:.8f} | {accepted}/64 | {false} |") != 1:
            raise ValueError("Calibration table mismatch")
        routes = read(f + "-routes")["nominal"]
        times = [
            (routes[m]["all"] if f == "transport" else routes[m])["median_seconds"]
            for m in METHODS
        ]
        timing = (
            "| "
            + " | ".join([f.title(), *[format(t * 1000, ".2f") for t in times]])
            + " |"
        )
        if report.count(timing) != 1:
            raise ValueError(f"Incorrect timing row {timing}")
        if integration["stress_dry_run"][f]["execution_failures"] != 8:
            raise ValueError("Missing intervention costs")
        if (
            sum(
                row["corrections"]
                for row in integration["nominal"][f]["hybrid"].values()
            )
            != 6
        ):
            raise ValueError("Wrong hybrid correction count")
    for path, digest in read("interim-1")["sha256"].items():
        if ds.digest(Path(path).read_bytes()) != digest:
            raise ValueError(f"Earlier report evidence changed {path}")
    if any(
        read(f)["final_access"] is not False
        for f in ("matrix-draft", "test-definition-draft", "interim-1")
    ):
        raise ValueError("Review status changed")
    if read("test-definition-draft")["written_agreement"] is not None:
        raise ValueError("Reconcile new conditions before issuing a report")


def inventory(demo_path):
    verify_report()
    evidence = [f"research/evidence/S{i}/check-01.md" for i in range(17, 24)]
    evidence.extend(
        ["research/evidence/S20/failure-01.md", "research/evidence/S20/check-02.md"]
    )
    return {
        "stage": 2,
        "scope": "private development, internal technical review only",
        "written_conditions": None,
        "final_access": False,
        "client_witness": None,
        "transfer": None,
        "demo": summarize(demo_path),
        "sources": {
            "calibration": [
                f"research/contracts/{f}-calibration.json" for f in ds.BENCHMARKS
            ],
            "paired": "research/contracts/integration-evidence.json",
            "timing": [f"research/contracts/{f}-routes.json" for f in ds.BENCHMARKS],
        },
        "sha256": {
            p: ds.digest(Path(p).read_bytes()) for p in sorted(FILES + evidence)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("demo", "index", "check", "replay"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.action == "demo":
        if not args.models:
            parser.error("--models is required")
        demo(args.models, args.path)
    else:
        value = inventory(args.path)
        if args.action == "index":
            with INDEX.open("x") as stream:
                print(
                    json.dumps(value, indent=2, sort_keys=True, allow_nan=False),
                    file=stream,
                )
        else:
            original = read("interim-2")
            if args.action == "replay":
                # The raw trace contains a new set of measured wall times.
                original["demo"]["record_sha256"] = value["demo"]["record_sha256"]
            if value != original:
                raise ValueError("Stage 2 index drift")
        if (
            args.replay
            and summarize(args.replay)["signature_sha256"]
            != value["demo"]["signature_sha256"]
        ):
            raise ValueError("Demo replay discrepancy")
        print(len(value["sha256"]), "hashes verified", value["demo"])
