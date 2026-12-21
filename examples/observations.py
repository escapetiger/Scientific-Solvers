"""Compare predictions with an explicitly selected, time-matched PDEBench frame.

Supply a local file whose evaluation is authorized. The example runs all four
methods from the initial data before reading the requested observation.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scientific_solvers import (
    MESHES,
    FieldNetwork,
    Problem,
    fit_element,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import compare_frame, compare_grid
from scientific_solvers.pdebench import Source, read_frame, read_inputs
from scientific_solvers.studies import DEFAULT_MODELS, model_path


def evaluate(
    filename: str,
    source: Source,
    *,
    frame: int = -1,
    sample: int = 0,
    kind: str = "structured",
    models: Path = DEFAULT_MODELS,
    project: bool = False,
) -> dict[str, Any]:
    p = Problem.from_filename(filename)
    n = (48, 8, 4)[p.equation.dimension - 1]
    m = make_mesh(p.bounds, n, kind=kind)
    inputs = read_inputs(source, p, m, sample=sample, project=project)
    common = solve(p, m, inputs=inputs, method="cg", frames=5)
    traces = solve(p, m, inputs=inputs, method="dg", frames=5)
    network = FieldNetwork.load(model_path(models, p))
    prediction = solve(p, m, inputs=inputs, method="neural", operator=network, frames=5)
    region = solve(
        p,
        m,
        inputs=inputs,
        method="noem",
        operator=fit_element(),
        elements=np.arange(0, len(m.cells), 4),
        frames=5,
    )
    # The explicit offline read is deliberately last.
    observed = read_frame(source, family=p.family, sample=sample, frame=frame)
    return {
        "filename": filename,
        "sample": sample,
        "project_input": project,
        "frame": observed.index,
        "time": observed.time,
        "mesh": m.kind,
        "resolution": n,
        "interpolated": not bool(
            np.isclose(common.times, observed.time, rtol=2e-6, atol=0.0).any()
        ),
        "archive_grid": [len(x) for x in observed.axes],
        "archive_errors": {
            s.method: compare_grid(s, observed, frame=None)
            for s in (common, traces, prediction, region)
        },
        "errors": {
            s.method: compare_frame(s, observed, frame=None)
            for s in (common, traces, prediction, region)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--frame",
        type=int,
        default=-1,
        help="File observation index within the saved interval (default last).",
    )
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--mesh", choices=MESHES, default="structured")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--project-input",
        action="store_true",
        help="Project a fine transient input onto the solver grid.",
    )
    args = parser.parse_args()
    report = evaluate(
        args.file.name,
        args.file,
        sample=args.sample,
        frame=args.frame,
        kind=args.mesh,
        models=args.models,
        project=args.project_input,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
