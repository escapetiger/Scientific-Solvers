"""Run one predeclared S08 development probe in an externally timed process."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

from t004_generate_dataset import solve

from scientific_solvers import dataset as ds

# One physical training instance per family. Failed attempts retain their cost.
CONFIGURATIONS = {
    "poisson": [{"n": 64}],
    "heat": [
        {"n": 32, "steps": 128, "fail_step": 65},
        {"n": 32, "steps": 128},
    ],
    "transport": [{"n": 512}],
}


def probe(family: str, output: Path) -> dict[str, object]:
    if not __debug__:
        raise RuntimeError("Enable assertions for the reference checks")
    started = perf_counter()
    manifest = Path(f"research/contracts/{family}-v1.json")
    contract = json.loads(manifest.read_bytes())
    if contract["family"] != family or contract["protocol"] != ds.PROTOCOL:
        raise ValueError("Incompatible reference contract")
    for path, digest in contract["sha256"].items():
        if ds.digest(Path(path).read_bytes()) != digest:
            raise ValueError(f"Stale reference input {path}")
    row = next(
        r for r in ds.small_plan() if r["benchmark"] == family and r["role"] == "train"
    )
    row["configurations"] = CONFIGURATIONS[family]
    if row["times"] != contract["times"]:
        raise ValueError("Checkpoint mismatch")
    provenance = ds.local_provenance()
    ds.obj(provenance["bundle"])["pilot_probe.py"] = Path(__file__).read_text()
    catalog = ds.generate(output, [row], solve, provenance)
    (instance,) = ds.rows(catalog["instances"])
    (public,) = ds.read_inputs(output)
    if public["group_id"] != instance["group_id"]:
        raise ValueError("Group changed during publication")
    reader = ds.DatasetReader(output, "train")
    sample = ds.text(instance["sample_id"])
    if instance["label_status"] == "QUALIFIED":
        field = reader.label(sample)
        for key in ("times", "representation", "dtype"):
            if field[key] != contract[key]:
                raise ValueError(f"Field contract mismatch: {key}")
    else:
        try:
            reader.label(sample)
        except ValueError as exc:
            if str(exc) != "Reference label is not qualified":
                raise
        else:
            raise AssertionError("Unqualified field became a label")
    attempts = ds.rows(catalog["attempts"])
    if family == "heat" and attempts[0]["label_status"] != "EXECUTION_FAILED":
        raise AssertionError("Expected failed heat prefix")
    return {
        "family": family,
        "scope": "development-only generation and readback",
        "manifest_sha256": ds.digest(manifest.read_bytes()),
        "catalog_sha256": ds.digest((output / "catalog.json").read_bytes()),
        "group_id": instance["group_id"],
        "label": instance["label_status"],
        "attempts": [
            {
                "configuration": a["configuration"],
                "status": a["label_status"],
                "cost": a["cost"],
                "errors": ds.obj(a["assessment"])["values"],
            }
            for a in attempts
        ],
        "stored_bytes": sum(f.stat().st_size for f in output.iterdir() if f.is_file()),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=CONFIGURATIONS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(ds.encode(probe(args.family, args.output)).decode())
