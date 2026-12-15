"""Run one private acceptance example and five controlled Poisson recovery paths."""

import argparse
from pathlib import Path
from time import perf_counter

from scientific_solvers import _spectral_torch as op
from scientific_solvers import dataset as ds
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_recovery import calibrated_criterion, recover_poisson
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.splits import proposed_groups


def demonstrate(checkpoint, calibration, bundle):
    trial = bundle["trials"]["poisson"]
    criterion = calibrated_criterion(
        calibration,
        model_sha256=trial["model_sha256"],
        dataset_sha256=bundle["dataset_sha256"],
        assembled_sha256=ds.digest(
            Path("src/scientific_solvers/poisson_runtime.py").read_bytes()
        ),
    )
    model, _ = op.load_model(
        checkpoint, trial["model_sha256"], "poisson", bundle["dataset_sha256"]
    )
    group = next(g for g in proposed_groups("poisson") if g["role"] == "validation")
    p = ds.parameters(group)

    def predict(scale):
        started = perf_counter()
        xy, cells = canonical_grid(32)
        values = op.predict("poisson", model, p, op._tensor(xy), [])
        field = Solution(xy, tuple((scale * values).tolist()), cells)
        return field, {
            "status": "SUCCESS",
            "producer_id": "spectral-response-v1",
            "elapsed_seconds": perf_counter() - started,
            "timing_scope": "grid, inference, detached export",
            "message": "Nominal proposal"
            if scale == 1
            else "Controlled half-scale proposal",
            "details": {"output_scale": scale},
        }

    records = {}
    for name in ("nominal", "correction", "fallback", "failed", "timeout", "cancel"):
        scale = 1 if name == "nominal" else 0.5
        result = recover_poisson(
            p,
            lambda factor=scale: predict(factor),
            criterion,
            correction_iterations=1 if name in ("fallback", "failed") else 256,
            fallback_iterations=1 if name == "failed" else 1000,
            seconds=1e-12 if name == "timeout" else 30.0,
            cancel=lambda key=name: key == "cancel",
        )
        records[name] = {
            "elapsed_seconds": result.elapsed_seconds,
            "execution": result.execution["status"],
            "accepted": result.accepted,
            "trace": result.trace,
            "has_field": result.solution is not None,
            "reference_validation": result.reference_validation,
            "runtime_validation": result.runtime_validation,
        }

    # Independent calls compare native statuses and exact iteration counts.
    bad, _ = predict(0.5)
    native = {}
    with PoissonSystem(p, 32) as system:
        for route, initial, limit in (
            ("CORRECT", bad, 256),
            ("CORRECT", bad, 1),
            ("FALLBACK", None, 1000),
            ("FALLBACK", None, 1),
        ):
            field, report = system.solve(initial, iterations=limit)
            assert (field is not None) == (report["status"] == "SUCCESS")
            native[f"{route}-{limit}"] = [
                report["status"],
                report["details"]["iterations"],
                report["details"]["ksp_reason"],
            ]
    for key, record in records.items():
        for item in record["trace"]:
            if item["action"] in ("CORRECT", "FALLBACK"):
                execution = item["execution"]
                details = execution["details"]
                assert native[f"{item['action']}-{details['max_iterations']}"] == [
                    execution["status"],
                    details["iterations"],
                    details["ksp_reason"],
                ]
        print(
            key, record["execution"], [t["action"] for t in record["trace"]], flush=True
        )
    return {
        "case": group["group_id"],
        "model_sha256": trial["model_sha256"],
        "mesh": 32,
        "threshold": criterion.threshold,
        "records": records,
        "native": native,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertion checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = Path("research/contracts")
    calibration = ds.decode((base / "poisson-calibration.json").read_bytes())
    bundle = ds.decode((base / "stage1-models.json").read_bytes())
    ds.write_json(args.output, demonstrate(args.model, calibration, bundle))
