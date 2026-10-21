"""Two producers, offline assessment and strict manifests on the Poisson pilot.

Run from root: PYTHONPATH=src python examples/poisson_records.py --output-dir NEW_DIR
The demonstration threshold 0.01 is declared before evaluation, not calibrated
or claimed as a general accuracy guarantee. Existing paths are never overwritten.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import cast

from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.contracts import JSONValue
from scientific_solvers.fenicsx import generate_poisson
from scientific_solvers.manifest import read_manifest, validate_manifest, write_manifest
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import PoissonProblem
from scientific_solvers.stub import generate_polynomial_stub


def _json_copy(value: object) -> JSONValue:
    return cast(JSONValue, json.loads(json.dumps(value, allow_nan=False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    n = 32
    tolerance = 0.01
    # Neither producer receives reference data, an evaluator or an action policy.
    coordinates, triangles = canonical_grid(n)
    candidates = (
        generate_poisson(PoissonProblem(n)),
        generate_polynomial_stub(n, coordinates, triangles),
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout
    )
    versions = {"python": platform.python_version()}
    for package in ("fenics-dolfinx", "numpy", "petsc4py", "mpi4py"):
        versions[package] = version(package)

    def reference(x: float, y: float) -> float:
        return math.sin(math.pi * x) * math.sin(math.pi * y)

    pending = []
    for candidate, execution in candidates:
        assessment = assess_relative_l2(
            candidate,
            execution,
            reference=reference,
            reference_id="manufactured-sine-v1",
            tolerance=tolerance,
        )
        name = execution["producer_id"]
        payload = (
            json.dumps(asdict(candidate), allow_nan=False, sort_keys=True).encode()
            if candidate is not None
            else None
        )
        artifact: JSONValue = (
            None
            if payload is None
            else {
                "id": f"{name}-field.json",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        record: dict[str, JSONValue] = {
            "schema_version": 1,
            "problem": {"id": "manufactured-unit-square-poisson"},
            "configuration": {
                "cells_per_axis": n,
                "relative_l2_tolerance": tolerance,
                "quadrature_degree": 8,
                "reference_norm_floor": 1e-12,
            },
            "source": {"revision": revision, "dirty": dirty},
            "versions": _json_copy(versions),
            "seed": None,
            "solution_artifact": artifact,
            "execution": _json_copy(execution),
            "assessments": [_json_copy(assessment)],
            "actions": [],
        }
        validate_manifest(record)
        pending.append((name, payload, record))
    # Validate all records before creating the NEW directory or any output file.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, payload, record in pending:
        if payload is not None:
            with (args.output_dir / f"{name}-field.json").open("xb") as stream:
                stream.write(payload)
        path = args.output_dir / f"{name}-run.json"
        write_manifest(path, record)
        assert read_manifest(path) == record
        print(
            json.dumps(
                {
                    "producer_id": name,
                    "execution": record["execution"],
                    "assessments": record["assessments"],
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
