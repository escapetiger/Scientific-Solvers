"""Run the frozen bounded Poisson policy without opening reference labels."""

import argparse
import hashlib
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers.contracts import Execution
from scientific_solvers.hybrid import Criterion, run_hybrid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--criterion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = ds.obj(ds.decode(args.criterion.read_bytes()))
    if (
        hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        != record["model_sha256"]
    ):
        raise ValueError("Calibrated model identity differs")
    data = ds.obj(record["criterion"])
    criterion = Criterion(
        ds.number(data["threshold"]), ds.integer(data["calibration_count"])
    )
    from scientific_solvers._deeponet_torch import load_checkpoint, predict_field

    model, _, _ = load_checkpoint(args.checkpoint)
    parameters = dict(A=1.0, beta=0.2, kappa=0.7, L=1.0, b=0.0)
    with PoissonSystem(parameters, 32) as native:

        def predict() -> tuple[Solution | None, Execution]:
            return predict_field(
                model,
                parameters,
                native.geometry.coordinates,
                native.geometry.triangles,
            )

        outcome = run_hybrid(
            predict,
            native.indicator,
            lambda field: native.solve(field, iterations=200),
            native.solve,
            criterion,
        )
        assembly = native.assembly_seconds
    args.output.mkdir(mode=0o700)
    ds.write_json(
        args.output / "outcome.json",
        {
            "schema_version": 1,
            "parameters": parameters,
            "execution": outcome.execution,
            "accepted": outcome.accepted,
            "runtime_validation": outcome.runtime_validation,
            "reference_validation": outcome.reference_validation,
            "trace": outcome.trace,
            "seconds_excluding_assembly": outcome.elapsed_seconds,
            "assembly_seconds": assembly,
            "solution": None
            if outcome.solution is None
            else dn.field_record(outcome.solution),
        },
    )
    print(
        outcome.execution["status"],
        outcome.runtime_validation,
        outcome.reference_validation,
    )


if __name__ == "__main__":
    main()
