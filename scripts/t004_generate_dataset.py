"""Generate <=9 solver-backed DEVELOPMENT_ONLY instances, never a full pool.

Run from repository root with PYTHONPATH=src in the existing environment.
All equations, quadrature and numerical tolerances come from the existing
bounded reference solvers; retry configurations and quality gates are recorded.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds


def solve(benchmark, parameters, configuration):
    # Native imports happen only for an explicitly requested offline generation.
    from t004_reference_solvers import heat_case, poisson_case, transport_case

    if benchmark == "poisson":
        return poisson_case(parameters, **configuration)
    if benchmark == "heat":
        return heat_case(parameters, **configuration)
    return transport_case(parameters, **configuration)


def run(output, train_only=False, exercise_failure=False):
    if not __debug__:
        raise RuntimeError("Numerical verification requires enabled assertions")
    started = perf_counter()
    plan = ds.small_plan()
    if train_only:
        plan = [row for row in plan if row["role"] == "train"]
    if exercise_failure:
        for row in plan:
            if row["benchmark"] == "heat":
                row["configurations"] = [
                    {"n": 16, "steps": 128, "fail_step": 65},
                    {"n": 32, "steps": 512},
                ]
    catalog = ds.generate(output, plan, solve, ds.local_provenance())
    reader = ds.DatasetReader(output, "train")
    if len(ds.read_inputs(output)) != len(plan):
        raise ValueError("Public input readback mismatch")
    for row in ds.rows(catalog["instances"]):
        if row["role"] == "train" and row["label_status"] == "QUALIFIED":
            reader.label(ds.text(row["sample_id"]))
    reader.write_audit(output / "training-access.json")
    attempts = ds.rows(catalog["attempts"])
    costs = {
        "schema_id": ds.SCHEMA + ".cost",
        "schema_version": 1,
        "catalog_sha256": ds.digest((output / "catalog.json").read_bytes()),
        "scope": "generation, quality control, storage, full catalog/hash/normalization verification, input/label readback and audit; excludes this cost-report write",
        "end_to_end_seconds": perf_counter() - started,
        "instance_count": len(plan),
        "attempt_count": len(attempts),
        "execution_failures": sum(
            a["label_status"] == "EXECUTION_FAILED" for a in attempts
        ),
        "accuracy_failures": sum(
            a["label_status"] == "ACCURACY_FAILED" for a in attempts
        ),
        "retries": sum(a["retry_of"] is not None for a in attempts),
        "qualified_labels": sum(
            i["label_status"] == "QUALIFIED" for i in ds.rows(catalog["instances"])
        ),
        "unqualified_labels": sum(
            i["label_status"] != "QUALIFIED" for i in ds.rows(catalog["instances"])
        ),
        "bytes_before_cost_report": sum(p.stat().st_size for p in output.iterdir()),
        "files_before_cost_report": len(list(output.iterdir())),
        "peak_rss_kib": ds.obj(catalog["cost"])["peak_rss_kib"],
        "reproducibility_digest": ds.reproducibility_digest(catalog),
    }
    ds.write_json(output / "generation-cost.json", costs)
    return costs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--exercise-failure", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.output, args.train_only, args.exercise_failure),
            indent=2,
            allow_nan=False,
        )
    )
