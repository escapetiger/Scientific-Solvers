"""Reproduce bounded development trials. No final labels enter this script."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np

from scientific_solvers import (
    MESHES,
    PDEBENCH_EQUATIONS,
    FieldNetwork,
    Problem,
    make_mesh,
    solve,
)
from scientific_solvers.lab import run
from scientific_solvers.lab.exports import field
from scientific_solvers.lab.storage import resolve
from scientific_solvers.neural.field import signature

type Record = dict[str, Any]


def _complete(raw: Record, models: Path) -> Record:
    state = run(raw, models=models)
    if state["status"] != "success":
        raise RuntimeError(f"{state['family']} {state['operation']}: {state['error']}")
    return state


def repeated_queries(net: FieldNetwork) -> Record:
    """Alternate order and include setup. Report measurements without a speed gate."""
    grid = make_mesh(net.problem.bounds, 8, kind="unstructured", seed=495)
    problems = [replace(net.problem, seed=910500 + i) for i in range(8)]

    def timed(shared: bool) -> tuple[float, list[np.ndarray[Any, Any]]]:
        start = perf_counter()
        predictor = net.on_mesh(grid) if shared else net
        values = [
            solve(p, grid, method="neural", operator=predictor, frames=4).values
            for p in problems
        ]
        return perf_counter() - start, values

    left, right = timed(False), timed(True)
    for a, b in zip(left[1], right[1], strict=True):
        np.testing.assert_array_equal(a, b)
    times: dict[bool, list[float]] = {True: [], False: []}
    for i in range(6):
        for shared in (i % 2 == 0, i % 2 == 1):
            elapsed, values = timed(shared)
            times[shared].append(elapsed)
            for a, b in zip(left[1], values, strict=True):
                np.testing.assert_array_equal(a, b)
    return {
        "queries": len(problems),
        "vertices": len(grid.points),
        "per_query_setup_seconds": times[False],
        "shared_setup_seconds": times[True],
    }


def check_family(family: str, models: Path, device: str) -> Record:
    p = Problem(family, end=0.01 if Problem(family).end else 0.0)
    d = len(p.bounds)
    config: Record = {
        "problem": p.to_dict(),
        "samples": 4,
        "validation": 2,
        "data": {
            "grid": {"frames": 3 if p.end else 1, "resolution": (12, 8, 4)[d - 1]}
        },
        "training": {"epochs": 2, "batch": 2, "device": device, "seed": 1702},
        "architecture": {
            "width": 6,
            "radius": 2,
            "rank": 5,
            "blocks": [
                {"kind": k} for k in ("fourier", "graph", "branch", "pointwise")
            ],
        },
    }
    train = _complete(config, models)
    assert len(set(train["lineage"]["train"] + train["lineage"]["validation"])) == 6
    test = _complete(
        {
            "operation": "validate",
            "target": {"trial": train["id"], "checkpoint": "best"},
            "data": {
                "grid": {
                    "frames": 4 if p.end else 1,
                    "resolution": (16, 10, 4)[d - 1],
                    "grid_seed": 4501,
                    "kind": "unstructured",
                }
            },
            "samples": 1,
            "shift": 1.6,
        },
        models,
    )
    for i, partition in enumerate(("id", "ood")):
        sol, truth, _ = field(models, test["id"], i)
        assert truth is not None and sol.values.shape == truth.shape
        assert sol.diagnostics["operator"] == train["fingerprint"]
        assert sol.mesh.kind == "unstructured"
        for stats in test["report"]["distributions"][partition]["overall"].values():
            assert np.isfinite(stats["max_abs"])
    return {
        "family": family,
        "problem": p.to_dict(),
        "parameters": train["summary"]["parameters"],
        "fingerprint": train["fingerprint"],
        "best": train["best_loss"],
        "diagnostics": test["report"]["distributions"],
        **(
            {"timings": repeated_queries(resolve(models, test["request"]["target"])[0])}
            if family == "3d_cfd"
            else {}
        ),
    }


def transport(models: Path, device: str) -> Record:
    result: Record = {}
    inputs: dict[str, str] = {}
    cohort = ""
    for key, blocks in {
        "fourier": ["fourier"] * 3,
        "graph": ["graph"] * 4,
        "branch": ["pointwise", "branch", "pointwise"],
        "mixed": ["fourier", "graph", "pointwise", "fourier"],
    }.items():
        train = _complete(
            {
                "problem": {"family": "advection", "end": 0.5},
                "samples": 32,
                "validation": 8,
                "architecture": {
                    "width": 16,
                    "blocks": [
                        {"kind": k, "activation": "tanh" if k == "branch" else "silu"}
                        for k in blocks
                    ],
                    "radius": 0 if key == "graph" else 5,
                },
                "training": {
                    "batch": 8,
                    "epochs": 60,
                    "patience": 0,
                    "device": device,
                    "seed": 1702,
                },
                "data": {
                    "source": "translation",
                    "grid": {"resolution": 32, "frames": 6},
                    "seed": 811,
                },
            },
            models,
        )
        assert train["history"][-1]["updates"] == 240
        test = _complete(
            {
                "operation": "validate",
                "target": {"trial": train["id"], "checkpoint": "best"},
                "data": {
                    "source": "translation",
                    "grid": {"resolution": 32, "frames": 6},
                    "seed": 811,
                },
                "samples": 8,
                "shift": 1.6,
            },
            models,
        )
        dist = test["report"]["distributions"]
        digests = {**train["partitions"], **{k: v["inputs"] for k, v in dist.items()}}
        assert not inputs or inputs == digests
        inputs = digests
        assert not cohort or cohort == test["cohort"]
        cohort = test["cohort"]
        result[key] = {
            "parameters": train["summary"]["parameters"],
            "fingerprint": train["fingerprint"],
            "best_epoch": train["best_epoch"],
            "best": train["best_loss"],
            "initial": train["history"][0]["validation"],
            "errors": {k: v["overall"]["u"] for k, v in dist.items()},
        }
    return {"partitions": inputs, "models": result, "cohort": cohort}


def defaults(directory: Path) -> Record:
    checks: Record = {}
    for path in sorted(directory.glob("*.npz")):
        if len(path.stem) != 64:
            continue
        net = FieldNetwork.load(path)
        p = replace(net.problem, seed=910501)
        assert path.stem == signature(p)
        for kind in MESHES:
            grid = make_mesh(p.bounds, p.resolution, kind=kind, seed=4501)
            sol = solve(p, grid, method="neural", operator=net, frames=11)
            assert sol.diagnostics["operator"] == net.fingerprint
            assert np.isfinite(sol.values).all()
        checks[path.stem] = net.fingerprint
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        result = {
            "device": args.device,
            "families": [
                check_family(f, root, args.device) for f in PDEBENCH_EQUATIONS
            ],
            "advection": transport(root, args.device),
            "defaults": defaults(args.models) if args.models else {},
        }
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
