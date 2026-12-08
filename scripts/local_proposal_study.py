"""Development-only local reuse of frozen global DeepONet; no final tuning."""

import argparse
import resource
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers._deeponet_torch import load_checkpoint, predict_field
from scientific_solvers.deeponet_assessment import assess_prediction
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import solve_schwarz


def main(output):
    output.mkdir(mode=0o700)
    start = perf_counter()
    model_path = Path(".local/t005-autonomous-01/selected.pt")
    model, _, _ = load_checkpoint(model_path)
    rows, _, _ = dn.load_experiment(
        Path(".local/t005-cpu-01/data"), Path(".local/t005-cpu-01/memberships.json")
    )
    cases = [rows[i] for i in (8, 10)]
    ds.write_json(
        output / "plan.json",
        {
            "model_sha256": ds.digest(model_path.read_bytes()),
            "instances": [r["sample_id"] for r in cases],
            "roles": ["validation", "validation"],
            "variants": ["classical", "neural_local", "bad_neural_local"],
            "rule": "at first sweep propose existing global neural field restricted to each strip; retain only strict global-residual reduction, then classical local correction",
            "limits": "40 sweeps, 10 s per solve, no retraining/calibration/final labels or new references",
        },
    )
    records = []
    for row in cases:
        with PoissonSystem(row["parameters"], 32) as system:
            field, neural_execution = predict_field(
                model,
                row["parameters"],
                system.geometry.coordinates,
                system.geometry.triangles,
            )
            assert field is not None
            bad = Solution(
                field.coordinates,
                tuple(-100 * v for v in field.values),
                field.triangles,
            )
            for name, proposal in [
                ("classical", None),
                ("neural_local", field),
                ("bad_neural_local", bad),
            ]:
                result, execution, report = solve_schwarz(
                    system, local_proposal=proposal
                )
                assert result is not None and execution["status"] == "SUCCESS"
                assessment, _ = assess_prediction(result, execution, row["parameters"])
                records.append(
                    {
                        "id": row["sample_id"],
                        "variant": name,
                        "execution": execution,
                        "neural_prediction_execution": None
                        if proposal is None
                        else neural_execution,
                        "assembly_seconds": system.assembly_seconds,
                        "coupling": report,
                        "reference_error": assessment["value"],
                    }
                )
    ds.write_json(
        output / "report.json",
        {
            "records": records,
            "seconds": perf_counter() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    print(
        [
            (
                r["variant"],
                r["reference_error"],
                r["coupling"]["neural_local_proposals"],
            )
            for r in records
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
