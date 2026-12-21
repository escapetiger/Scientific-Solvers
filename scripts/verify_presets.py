"""Exercise every PDEBench preset with generated inputs, or check local HDF5 inputs.

Print one JSON record per run. Each filename gets its own generated seed.
Neither a preset name nor an execution status establishes a benchmark score.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from scientific_solvers import (
    MESHES,
    METHODS,
    PRESETS,
    FieldNetwork,
    Problem,
    fit_element,
    initial_fields,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import cg_control, compare
from scientific_solvers.neural.field import signature
from scientific_solvers.neural.simplex import ElementOperator
from scientific_solvers.pdebench import read_inputs
from scientific_solvers.studies import DEFAULT_MODELS, model_path


@lru_cache(maxsize=3)
def network(path: Path) -> FieldNetwork:
    return FieldNetwork.load(path)


@lru_cache(maxsize=1)
def element() -> ElementOperator:
    return fit_element()


type Job = tuple[str, int, str, str, Path, Path | None, float, bool]
type Row = dict[str, Any]


def run(job: Job, *, project_input: bool = False) -> Row:
    filename, seed, kind, method, models, source, fraction, defaults = job
    p = Problem.from_filename(filename, seed=seed)
    full = p
    if method != "neural" and fraction != 1:
        p = replace(p, end=p.end * fraction)
    n = (
        (24, 6, 4)[p.equation.dimension - 1]
        if source is None
        else (32, 8, 4)[p.equation.dimension - 1]
    )
    if defaults:
        n = p.resolution
    result: Row = dict(
        family=p.family,
        preset=filename,
        method=method,
        mesh=kind,
        resolution=n,
        end=p.end,
    )
    if source is None:
        result.update(generated_seed=seed)
    else:
        result.update(sample=0, project_input=project_input)
    try:
        m = make_mesh(p.bounds, n, kind=kind)
        data = (
            initial_fields(p, m)
            if source is None
            else read_inputs(source, p, m, sample=0, project=project_input)
        )
        cells = None
        op: FieldNetwork | ElementOperator | None = None
        if method == "noem":
            op = element()
            cells = np.arange(
                0,
                len(m.cells),
                1 if defaults else 3 if source is None else 4,
                dtype=np.int64,
            )
        elif method == "neural":
            op = network(model_path(models, full))
        sol = solve(
            p,
            m,
            inputs=data,
            method=method,
            frames=11 if defaults else 5 if source is None else 3,
            operator=op,
            elements=cells,
        )
        if (
            sol.times[-1] != p.end
            or sol.fields != p.equation.fields
            or not np.isfinite(sol.values).all()
        ):
            raise ArithmeticError("Incomplete fields.")
        if p.family.endswith("_cfd") and np.min(sol.values[:, :, [0, -1]]) <= 0:
            raise ArithmeticError("Nonpositive gas state.")
        if p.family == "swe" and np.min(sol.values[:, :, 0]) <= 0:
            raise ArithmeticError("Nonpositive water depth.")
        for key in ("limited_stages", "unfiltered_stages"):
            if key in sol.diagnostics:
                result[key] = sol.diagnostics[key]
        if method == "noem":
            ref = cg_control(sol, data, coarse=m, elements=cells)
            result.update(cg_control=compare(sol, ref))
        result.update(
            ok=True,
            steps=sol.diagnostics["steps"],
            frames=len(sol.times),
            range=[float(sol.values.min()), float(sol.values.max())],
        )
    except Exception as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--mesh", nargs="+", choices=MESHES, default=MESHES)
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Use only the named local files. Read sample zero.",
    )
    parser.add_argument(
        "--project-input",
        action="store_true",
        help="Project transient local inputs to the mesh.",
    )
    parser.add_argument(
        "--files", nargs="+", help="Limit to specific published filenames."
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Horizon fraction for FEM and NOEM. Neural models use the full horizon.",
    )
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Check each distinct physics key at the workbench resolution and seed, with all cells selected for NOEM.",
    )
    args = parser.parse_args()
    if args.defaults and (args.data_dir or args.fraction != 1):
        parser.error("Use --defaults with generated inputs and a full horizon.")
    if not 0 < args.fraction <= 1:
        parser.error("Use a horizon fraction in (0,1].")
    if args.files and not set(args.files) <= PRESETS.keys():
        parser.error("Use filenames from the pinned index.")
    if args.data_dir and not args.files:
        parser.error("Choose local copies explicitly with --files.")
    if args.project_input and (
        not args.data_dir or any(PRESETS[name].family == "darcy" for name in args.files)
    ):
        parser.error("Use --project-input with transient HDF5 files only.")
    seen = set()
    jobs: list[Job] = []
    for i, name in enumerate(PRESETS):
        if args.files and name not in args.files:
            continue
        if args.defaults:
            key = signature(Problem.from_filename(name))
            if key in seen:
                continue
            seen.add(key)
        path = None
        if args.data_dir:
            path = args.data_dir / name
            if not path.is_file():
                path = args.data_dir / PRESETS[name].relative_path
            if not path.is_file():
                parser.error(f"Missing {name}.")
        jobs.extend(
            (
                name,
                0 if args.defaults else 10001 + i,
                kind,
                method,
                args.models,
                path,
                args.fraction,
                args.defaults,
            )
            for kind in args.mesh
            for method in args.method
        )
    failures = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as workers:
        for record in workers.map(partial(run, project_input=args.project_input), jobs):
            print(json.dumps(record, allow_nan=False), flush=True)
            failures += int(not record["ok"])
    if failures:
        raise SystemExit(f"{failures} failures in {len(jobs)} runs.")


if __name__ == "__main__":
    main()
