"""Generate DG data, train once and evaluate four participants on two inputs.

Requires the train extra. The demo uses a temporary model library, development
partitions and generated queries. The CG comparison measures agreement only.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scientific_solvers import Protocol, Route, Scheme
from scientific_solvers.lab import reuse_checkpoint, run
from scientific_solvers.studies import Record, run_study


def experiment(plan: Record, models: Path) -> Record:
    state = run(plan, models=models)
    if state["status"] != "success":
        raise RuntimeError(state.get("error", state["status"]))
    return state


def example(models: Path) -> Record:
    source = json.loads(Path(__file__).with_name("scheme-data.json").read_text())
    report = experiment(source, models)["report"]
    teacher = Scheme.from_dict(report["teacher"]["scheme"])
    data = {
        "source": "library",
        "dataset": source["dataset"],
        "digest": report["digest"],
    }
    trial = experiment(
        {
            "operation": "train",
            "name": "Small transport model",
            "problem": source["problem"],
            "samples": source["samples"],
            "validation": source["validation"],
            "data": data,
            "training": {"epochs": 3, "batch": 4, "seed": 1702, "device": "cpu"},
        },
        models,
    )
    target = {
        "trial": trial["id"],
        "checkpoint": "best",
        "fingerprint": trial["fingerprint"],
    }
    experiment(
        {"operation": "validate", "target": target, "data": data, "samples": 2},
        models,
    )
    version = reuse_checkpoint(target, models=models)["target"]["model"]
    routes = [
        Route("input_gate", 2.0, teacher, version),
        Route("agreement_gate", 0.10, teacher, version),
    ]
    grid = source["data"]["grid"]
    study: Record = {
        "workspace": "benchmarks",
        "problem": source["problem"],
        "mesh": {"resolution": grid["resolution"], "kind": grid["kind"]},
        "frames": grid["frames"],
        "seeds": [11, 19],
        "methods": [teacher.method, "neural", *(r.strategy for r in routes)],
        "fem": {teacher.method: dict(teacher.options)},
        "operator": version,
        "routes": {r.strategy: r.to_dict() for r in routes},
        "benchmark": Protocol("cg").to_dict(),
    }
    state = run_study(study, models / "scores.zip", models=models)
    if state["status"] != "success":
        raise RuntimeError(state["failures"])
    return state


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        result = example(Path(directory))
        print("Mean relative L² gap from the common CG control")
        for name, row in result["totals"].items():
            assert row["scored"] == row["attempts"] == 2
            print(f"{name:>16}  {row['mean']:.6g}  ({row['scored']} inputs)")
