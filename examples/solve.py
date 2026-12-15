"""Run one CPU benchmark on a physical query. No reference data are needed."""

import argparse
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import load_operator, run_case
from scientific_solvers.strategy import METHODS

SAMPLES = {
    "poisson": dict(A=1.0, beta=0.1, L=1.0, kappa=1.0, b=0.0),
    "heat": dict(A=1.0, beta=-0.1, L=1.0, kappa=0.05, b=0.0),
    "transport": dict(A=1.0, beta=0.15, L=1.0, c=-0.75, gamma=0.0, phase=0.125),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=ds.BENCHMARKS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument(
        "--weights", type=Path, help="Selected checkpoint for this family"
    )
    parser.add_argument("--contracts", type=Path, default=Path("research/contracts"))
    parser.add_argument(
        "--parameters", help="Complete JSON object with physical inputs"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Exclusive JSON output with the detached field and trace",
    )
    args = parser.parse_args()
    operator = None
    if args.method != "classical":
        if not args.weights:
            parser.error("Provide --weights for the selected method")
        operator = load_operator(args.family, args.weights, contracts=args.contracts)
    p = ds.parameters(
        {
            "benchmark": args.family,
            "parameters": (
                ds.decode(args.parameters.encode())
                if args.parameters is not None
                else SAMPLES[args.family]
            ),
        }
    )
    raw = run_case(args.family, p, args.method, operator)
    if args.output:
        ds.write_json(args.output, {"parameters": p, "query": raw})
    execution = ds.obj(raw["execution"])
    details = ds.obj(execution["details"])
    print(
        ds.encode(
            {
                "family": args.family,
                "method": args.method,
                "parameters": p,
                "execution": execution["status"],
                "message": execution["message"],
                "actions": details["actions"],
                "runtime": details["runtime_validation"],
                "reference": details["reference_validation"],
                "seconds": raw["wall_seconds"],
                "field_saved": args.output is not None and raw["field"] is not None,
                "field_sha256": ds.digest(ds.encode(raw["field"]))
                if raw["field"] is not None
                else None,
            }
        )
        .decode()
        .strip()
    )
    return (
        0
        if execution["status"] == "SUCCESS" and details["runtime_validation"] != "FAIL"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
