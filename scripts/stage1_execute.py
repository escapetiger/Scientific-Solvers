"""Query-only paired validation execution. No access to offline scoring."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from scientific_solvers import _spectral_torch as op
from scientific_solvers import dataset as ds
from scientific_solvers.comparison import run_paired
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.transient_partition import heat_partition, transport_partition

OUT = Path("/out")
N = 32
CELLS = 512


def snapshots(fields):
    return {
        "coordinates": fields[0].coordinates,
        "triangles": fields[0].triangles,
        "values": [f.values for f in fields],
    }


def classical(family, p, timer):
    with timer.stage("classical"):
        if family == "poisson":
            with PoissonSystem(p, N) as system:
                field, report = system.solve()
            return (snapshots([field]) if field else None), report
        if family == "heat":
            fields, report = heat_partition(p, n=N, steps=64, partitioned=False)
            result = snapshots(fields) if report["status"] == "SUCCESS" else None
        else:
            values, report = transport_partition(p, n=CELLS, partitioned=False)
            result = {"values": values}
        return result, {
            "status": report["status"],
            "message": f"{family} {report['steps']} steps",
        }


def predict(family, model, p, timer):
    with timer.stage("neural"):
        if family == "transport":
            edges = torch.linspace(
                0, p["L"], CELLS + 1, dtype=torch.float64, device="cpu"
            )
            values = op.predict(family, model, p, edges, ds.TIMES)
            result = {"values": values.tolist()}
        else:
            coordinates, triangles = canonical_grid(N)
            grid = op._tensor(coordinates)
            times = ds.TIMES if family == "heat" else []
            values = op.predict(family, model, p, grid, times)
            result = {
                "coordinates": coordinates,
                "triangles": triangles,
                "values": values.reshape(-1, len(coordinates)).tolist(),
            }
        return result, {"status": "SUCCESS", "message": "Detached CPU prediction"}


def forced(model, p):
    start = perf_counter()
    with PoissonSystem(p, N) as system:
        geometry = system.geometry
        proposal = op.predict("poisson", model, p, op._tensor(geometry.coordinates), [])
        field = Solution(
            geometry.coordinates, tuple(proposal.tolist()), geometry.triangles
        )
        # Controlled refusal irrespective of the diagnostic, without tuning a threshold.
        before = system.indicator(field)
        corrected, execution = system.solve(field, iterations=256)
        after = system.indicator(corrected)
    return {
        "forced": True,
        "action": "CORRECT",
        "reason": "Injected refusal of first validation proposal",
        "before": before,
        "after": after,
        "execution": execution,
        "wall_seconds": perf_counter() - start,
        "proposal": snapshots([field]),
        "corrected": snapshots([corrected]) if corrected else None,
    }


def execute(family, job):
    ids = job["queries"][family]
    start = perf_counter()
    model, _ = op.load_model(
        Path(f"/{family}.pt"), job["models"][family], family, job["dataset"]
    )
    load = perf_counter() - start
    outputs = []

    def capture(case, candidate):
        # The comparison hook only spools detached outputs, outside provider timing.
        outputs.append((case, candidate))
        return None

    trials = run_paired(
        ids,
        {
            "classical": lambda p, t: classical(family, p, t),
            "neural": lambda p, t: predict(family, model, p, t),
        },
        score=capture,
        tolerance=0.05,
        repeats=1,
        synchronize=lambda _: None,
    )
    records = []
    candidates = iter(outputs)
    for trial in trials:
        assert trial.validation == "UNVERIFIED" and trial.relative_error is None
        candidate = None
        if trial.execution == "SUCCESS":
            case, candidate = next(candidates)
            assert case == trial.case
        records.append({"trial": asdict(trial), "field": candidate})
    assert next(candidates, None) is None
    data = {"load_seconds": load, "records": records}
    if family == "poisson":
        first = next(iter(ids))
        data["forced"] = {"case": first, **forced(model, ids[first])}
    with (OUT / f"{family}.json").open("x") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    print(
        family,
        len(trials),
        sum(t.execution == "SUCCESS" for t in trials),
        "successful",
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__ or Path("/data").exists() or Path("/offline").exists():
        raise RuntimeError("Run in the query-only namespace")
    job = json.loads(Path("/job.json").read_bytes())
    for name in ds.BENCHMARKS:
        execute(name, job)
    if {
        "scientific_solvers.validation",
        "scientific_solvers.assessment",
    } & sys.modules.keys():
        raise RuntimeError("Offline modules imported in query process")
    ds.write_json(
        OUT / "execution.json",
        {
            "status": "complete",
            "scored": False,
            "job_sha256": ds.digest(Path("/job.json").read_bytes()),
        },
    )
