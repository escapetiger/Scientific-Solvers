"""Offline consistency diagnostics for public reaction and Darcy training files.

No model is loaded. These conditions concern stated mathematical problems,
independently of any FEM or neural prediction. See docs/reports/pdebench.md.
"""

import argparse
import json
from collections.abc import Callable
from math import exp, expm1, pi
from pathlib import Path

import numpy as np

from scientific_solvers import PRESETS, Problem
from scientific_solvers.mesh import Array
from scientific_solvers.pdebench import Frame, read_frame


def reaction_bounds(p: Problem, initial: Array) -> tuple[float, float, float]:
    """Bounds for the uniform point-sample mean of the periodic logistic PDE.

    The initial condition is periodic piecewise linear at equally spaced
    coordinates. Values must be in [0,1]. Return lower, upper and the
    sampling allowance, with the allowance already included in the bounds.
    """
    if p.family != "1d_reacdiff" or p.boundary != "periodic":
        raise ValueError("Expected scalar periodic reaction and diffusion.")
    if (
        initial.ndim != 1
        or len(initial) < 2
        or not np.all((0 <= initial) & (initial <= 1))
    ):
        raise ValueError("Expected a finite initial fraction at each point.")
    t = p.end
    nu, rho = p.parameters["nu"], p.parameters["rho"]
    length = p.bounds[0][1] - p.bounds[0][0]
    decay = 2 * (nu * (2 * pi / length) ** 2 - rho)
    if decay <= 0:
        raise ValueError("This diagnostic requires decay of spatial variance.")
    start = float(initial.mean())
    if start == 0:
        return 0.0, 0.0, 0.0
    z = initial - start
    adjacent = np.roll(z, -1)
    variance = float(np.mean(2 * z * z + z * adjacent) / 3)
    ratio = (1 - start) / start
    mean = 1 / (1 + ratio * exp(-rho * t))
    a = rho * start

    def convolution(rate: float) -> float:
        gap = abs(rate - a)
        if gap == 0:
            return t * exp(-a * t)
        return exp(-min(rate, a) * t) * (-expm1(-gap * t)) / gap

    error = (
        rho * variance * mean * (convolution(decay) + ratio * convolution(decay + rho))
    )
    allowance = float(np.sqrt(np.mean((z - adjacent) ** 2))) * exp(-0.5 * decay * t)
    return max(0.0, mean - error - allowance), min(1.0, mean + allowance), allowance


def audit(load: Callable[[str, int], Frame]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    first: Frame | None = None
    for name, preset in PRESETS.items():
        if preset.split != "train" or preset.family not in ("1d_reacdiff", "darcy"):
            continue
        p = Problem.from_filename(name)
        if p.family == "1d_reacdiff":
            start = load(name, 0)
            end = load(name, -1)
            n = len(start.axes[0])
            spacing = (p.bounds[0][1] - p.bounds[0][0]) / n
            start.check_domain(p.bounds)
            if not (
                start.time == 0
                and np.isclose(end.time, p.end, rtol=2e-6, atol=0.0)
                and start.sample == end.sample
                and np.array_equal(start.axes[0], end.axes[0])
                and np.allclose(np.diff(start.axes[0]), spacing, rtol=1e-10, atol=0.0)
            ):
                raise ValueError("Expected matching, uniformly spaced periodic frames.")
            low, high, allowance = reaction_bounds(p, start.fields["u"])
            records.append(
                dict(
                    filename=name,
                    sample=start.sample,
                    initial_mean=float(start.fields["u"].mean()),
                    lower=low,
                    upper=high,
                    sampling_allowance=allowance,
                    observed_mean=float(end.fields["u"].mean()),
                )
            )
        else:
            field = load(name, -1)
            if first is None:
                first = field
            same = (
                first.sample == field.sample
                and all(
                    np.array_equal(a, b)
                    for a, b in zip(first.axes, field.axes, strict=True)
                )
                and np.array_equal(
                    first.fields["permeability"], field.fields["permeability"]
                )
            )
            beta = p.parameters["beta"]
            records.append(
                dict(
                    filename=name,
                    sample=field.sample,
                    beta=beta,
                    same_grid_and_coefficient=same,
                    mean_over_beta=float(field.fields["pressure"].mean()) / beta,
                )
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Local copies of the 21 training files.",
    )
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()

    def load(name: str, frame: int) -> Frame:
        path = args.data_dir / name
        if not path.is_file():
            path = args.data_dir / PRESETS[name].relative_path
        return read_frame(path, frame=frame, sample=args.sample)

    print(json.dumps(audit(load), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
