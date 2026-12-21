"""Compare each selected frozen operator to CG on independent generated inputs."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from scientific_solvers import (
    EQUATIONS,
    MESHES,
    PRESETS,
    FieldNetwork,
    Problem,
    initial_fields,
    make_mesh,
    solve,
)
from scientific_solvers.mesh import Array, Mesh
from scientific_solvers.neural.field import signature
from scientific_solvers.studies import DEFAULT_MODELS, model_path

SEEDS = (910501, 934108, 947893, 958922, 968418, 971624, 989973, 993747)
MESH_SEED = 4501


def squared_l2(mesh: Mesh, values: Array) -> Array:
    """Sum the P1 squared spatial L2 norms over equally weighted observations."""
    local = values[:, mesh.cells, :]
    product = np.sum(local * local, axis=2) + np.sum(local, axis=2) ** 2
    q = mesh.dimension + 1
    norm: Array = np.einsum("icf,c->f", product, mesh.volumes) / (q * (q + 1))
    return norm


def examples() -> list[str]:
    """The first indexed filename for each distinct physics key."""
    representative: dict[str, str] = {}
    for name in PRESETS:
        representative.setdefault(signature(Problem.from_filename(name)), name)
    return list(representative.values())


def audit(example: str, models: Path) -> dict[str, Any]:
    p = Problem(example) if example in EQUATIONS else Problem.from_filename(example)
    net = FieldNetwork.load(model_path(models, p))
    n = p.resolution
    fixed = p.profile.startswith("sod") or p.profile in {
        "radial",
        "kelvin_helmholtz",
        "blast",
        "orszag_tang",
        "quadrants",
    }
    seeds = SEEDS[:1] if fixed else SEEDS
    row: dict[str, Any] = {
        "family": p.family,
        "preset": p.preset,
        "profile": p.profile,
        "norms": {},
        "resolution": n,
        "samples": net.samples,
        "fingerprint": net.fingerprint,
        "realizations": len(seeds),
    }
    for kind in MESHES:
        errors = []
        norms = []
        for i, seed in enumerate(seeds):
            query = replace(p, seed=seed)
            mesh = make_mesh(p.bounds, n, kind=kind, seed=MESH_SEED + i)
            data = initial_fields(query, mesh)
            prediction = solve(query, mesh, inputs=data, method="neural", operator=net)
            control = solve(query, mesh, inputs=data, method="cg")
            if not np.array_equal(control.times, prediction.times):
                raise ValueError("Incompatible times.")
            start = int(bool(query.end))
            observed = control.values[start:]
            errors.append(squared_l2(mesh, prediction.values[start:] - observed))
            norms.append(squared_l2(mesh, observed))
        error = np.sqrt(np.sum(errors, axis=0))
        scale = np.sqrt(np.sum(norms, axis=0))
        divisor = np.sqrt(len(seeds) * len(observed))
        row["norms"][kind] = {
            k: {"l2_rms": float(e / divisor), "reference_l2_rms": float(s / divisor)}
            for k, e, s in zip(p.equation.fields, error, scale, strict=True)
        }
        row[kind] = {
            k: float(e / s) if s else None
            for k, e, s in zip(p.equation.fields, error, scale, strict=True)
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--all-presets", action="store_true", help="Check all distinct physics keys."
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count.")
    names = examples() if args.all_presets else list(EQUATIONS)
    results = {}
    if args.workers == 1:
        results = {k: audit(k, args.models) for k in names}
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as workers:
            futures = {workers.submit(audit, k, args.models): k for k in names}
            for item in as_completed(futures):
                key = futures[item]
                results[key] = item.result()
                print(f"{len(results)}/{len(names)} {key}", file=sys.stderr, flush=True)
    print(
        json.dumps(
            {
                "seeds": SEEDS,
                "mesh_seed_start": MESH_SEED,
                "families": [results[k] for k in names],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
