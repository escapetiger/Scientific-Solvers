"""Short generated gas trajectories for comparing two assemblies of the same P1 form.

Each trial uses a new Linux process. Wall time excludes the coarse mesh, input
generation and validation. NOEM timing includes fitting its small local operator.
The direct comparison disables one internal optimization in that process only.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

from scientific_solvers import Problem, fit_element, initial_fields, make_mesh, solve
from scientific_solvers.inputs import conserved
from scientific_solvers.mesh import Array
from scientific_solvers.numerical.laws import Transport
from scientific_solvers.numerical.space import Space

type Case = tuple[int, str, int, str, float]
type Record = dict[str, Any]

CASES: tuple[Case, ...] = (
    (2, "structured", 64, "cg", 0.003),
    (2, "unstructured", 48, "cg", 0.003),
    (2, "structured", 48, "noem", 0.0007),
    (2, "unstructured", 48, "noem", 0.0007),
    (3, "structured", 16, "cg", 0.015),
    (3, "unstructured", 12, "cg", 0.005),
    (3, "structured", 13, "noem", 0.002),
    (3, "unstructured", 12, "noem", 0.001),
)


def trial(case: Case, direct: bool) -> tuple[Record, Array]:
    import resource

    dim, kind, n, method, end = case
    params = {"eta": 0.01, "zeta": 0.01} if dim == 2 else None
    p = Problem(f"{dim}d_cfd", parameters=params, seed=7017, end=end)
    mesh = make_mesh(p.bounds, n, kind=kind, seed=3069)
    data = initial_fields(p, mesh)
    initialize = Transport.__init__

    def cell_assembly(law: Transport, problem: Problem, space: Space) -> None:
        initialize(law, problem, space)
        law.large_volume = False
        if law.viscous is not None:
            law.viscous.sparse_volume = False

    with patch.object(Transport, "__init__", cell_assembly if direct else initialize):
        start = perf_counter()
        op = fit_element() if method == "noem" else None
        cells = np.arange(0, len(mesh.cells), 13) if op is not None else None
        field = solve(
            p, mesh, method=method, inputs=data, frames=3, operator=op, elements=cells
        )
        seconds = perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def total(frame: int) -> Array:
        q = conserved(p, field.values[frame])
        m = field.mesh
        result: Array = np.einsum("ic,i->c", q[m.cells].mean(axis=1), m.volumes)
        return result

    drift = float(np.max(abs(total(0) - total(-1))))
    stats = field.diagnostics
    return dict(
        seconds=seconds,
        peak_rss_mib=rss,
        drift=drift,
        steps=stats["steps"],
        cells=len(field.mesh.cells),
        dofs=stats["spatial_dofs"],
        iterative_forms=stats.get("iterative_forms", 0),
        max_jacobi_sweeps=stats.get("max_jacobi_sweeps", 0),
    ), field.values


def measure(case: Case) -> Record:
    dim, kind, n, method, end = case
    row: Record = dict(dimension=dim, kind=kind, n=n, method=method, end=end)
    records: dict[str, list[Record]] = {"direct": [], "optimized": []}
    differences = []
    with ProcessPoolExecutor(
        max_workers=1, mp_context=get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        for i in range(3):
            values = {}
            for direct in (True, False) if i == 1 else (False, True):
                key = "direct" if direct else "optimized"
                sample, values[key] = pool.submit(trial, case, direct).result()
                records[key].append(sample)
            differences.append(
                float(np.max(abs(values["direct"] - values["optimized"])))
            )
    for field in ("cells", "steps", "dofs"):
        entries = {r[field] for group in records.values() for r in group}
        if len(entries) != 1:
            raise ValueError(f"Mismatched {field} in the assembly comparison.")
        row[field] = entries.pop()
    row["max_abs_difference"] = max(differences)
    for key, group in records.items():
        row[key] = dict(
            seconds=[r["seconds"] for r in group],
            peak_rss_mib=[r["peak_rss_mib"] for r in group],
            median_seconds=median(r["seconds"] for r in group),
            median_rss_mib=median(r["peak_rss_mib"] for r in group),
            max_conservation_drift=max(r["drift"] for r in group),
            max_jacobi_sweeps=max(r["max_jacobi_sweeps"] for r in group),
        )
    row["time_ratio"] = (
        row["direct"]["median_seconds"] / row["optimized"]["median_seconds"]
    )
    return row


if __name__ == "__main__":
    if not sys.platform.startswith("linux"):
        raise SystemExit("Peak resident memory is reported in Linux units.")
    for case in CASES:
        print(json.dumps(measure(case), allow_nan=False), flush=True)
