"""Final-time checks against the inviscid limit of the seven Sod profiles.

Offline quadrature only. No PDEBench samples are read. The four forward
methods keep the preset viscosity and receive no analytic data.
"""

import argparse
import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq

from scientific_solvers import (
    MESHES,
    METHODS,
    FieldNetwork,
    Problem,
    Solution,
    fit_element,
    make_mesh,
    solve,
)
from scientific_solvers.inputs import SOD
from scientific_solvers.mesh import Array
from scientific_solvers.studies import DEFAULT_MODELS, model_path

type State = tuple[float, float, float]


def _change(pressure: float, state: State, g: float) -> float:
    """Velocity change along a shock or a centered isentropic expansion."""
    density, _, p = state
    if pressure > p:
        return (pressure - p) * sqrt(2 / (density * ((g + 1) * pressure + (g - 1) * p)))
    c = sqrt(g * p / density)
    return float(2 * c / (g - 1) * ((pressure / p) ** ((g - 1) / (2 * g)) - 1))


def reference(p: Problem, vertices: Array) -> tuple[Array, Array, Array, float]:
    """Quadrature points, lengths, exact primitive states and scaled balance defect."""
    if (
        p.family != "1d_cfd"
        or not p.profile.startswith("sod")
        or p.boundary != "outflow"
        or p.parameters["gamma"] != 5 / 3
    ):
        raise ValueError("Expected a Sod profile with open ends and gamma = 5/3.")
    g = p.parameters["gamma"]
    a, b = p.bounds[0]
    fraction, left, right = SOD[int(p.profile[-1]) - 1]
    x0 = a + (b - a) * fraction

    def residual(z: float) -> float:
        return _change(z, left, g) + _change(z, right, g) + right[1] - left[1]

    # All seven wave pairs admit positive intermediate pressure in this bracket.
    pressure = (
        left[2]
        if left[1:] == right[1:]
        else float(brentq(residual, 0.0, 1.0e5, xtol=1.0e-16))
    )
    speed = 0.5 * (
        left[1] + right[1] + _change(pressure, right, g) - _change(pressure, left, g)
    )
    waves = [speed]
    sides = []
    for sign, (rho, u, q) in ((-1, left), (1, right)):
        c = sqrt(g * q / rho)
        ratio = pressure / q
        if pressure > q:
            z = (g - 1) / (g + 1)
            star = rho * (ratio + z) / (1 + z * ratio)
            head = tail = u + sign * c * sqrt(((g + 1) * ratio + g - 1) / (2 * g))
        else:
            star = rho * ratio ** (1 / g)
            head = u + sign * c
            tail = speed + sign * c * ratio ** ((g - 1) / (2 * g))
        if pressure != q:
            waves.extend([head, tail])
        sides.append((sign, rho, u, q, c, star, head, tail))

    locations = x0 + p.end * np.asarray(waves)
    if locations.min() <= a or locations.max() >= b:
        raise ValueError("An active wave reaches the boundary before observation.")
    # Split each P1 cell at every front and fan edge. For gamma=5/3,
    # density is cubic and pressure quintic inside the expansion fan.
    ends = np.unique(np.r_[vertices, locations])
    ends = ends[np.r_[True, np.diff(ends) > 1.0e-13 * (b - a)]]
    x, w = np.polynomial.legendre.leggauss(6)
    lengths = np.diff(ends)[:, None]
    points = (ends[:-1, None] + lengths * (x + 1) * 0.5).ravel()
    weight = (lengths * w * 0.5).ravel()
    similarity = (points - x0) / p.end
    exact = np.empty((len(points), 3))
    for sign, rho, u, q, c, star, head, tail in sides:
        side = sign * (similarity - speed) >= 0
        exact[side] = star, speed, pressure
        exact[side & (sign * (similarity - head) >= 0)] = rho, u, q
        fan = side & (sign * (similarity - tail) > 0) & (sign * (similarity - head) < 0)
        s = similarity[fan]
        acoustic = (2 * c + (g - 1) * sign * (s - u)) / (g + 1)
        exact[fan, 0] = rho * (acoustic / c) ** 3
        exact[fan, 1] = s - sign * acoustic
        exact[fan, 2] = q * (acoustic / c) ** 5

    def totals(v: Array) -> Array:
        density, velocity, press = v.T
        return np.column_stack(
            (density, density * velocity, press / (g - 1) + 0.5 * density * velocity**2)
        )

    # Check all conserved integrals by the fluxes of the untouched outer states.
    outer = totals(np.asarray([left, right]))
    flux = np.asarray([left[1], right[1]])[:, None] * outer
    flux[:, 1] += left[2], right[2]
    flux[:, 2] += left[1] * left[2], right[1] * right[2]
    initial = np.asarray([x0 - a, b - x0]) @ outer
    defect = weight @ totals(exact) - initial - p.end * (flux[0] - flux[1])
    scale = 1 + abs(initial) + p.end * np.sum(abs(flux), axis=0)
    error = float(np.max(abs(defect) / scale))
    if not error < 1.0e-11 or np.min(exact[:, [0, 2]]) <= 0:
        raise ArithmeticError("Invalid analytic states or conservation balance.")
    return points, weight, exact, error


def measure(solution: Solution) -> dict[str, Any]:
    p = solution.problem
    x, w, ref, defect = reference(p, solution.mesh.points[:, 0])
    fitted = solution.on_grid((x,))
    mins = np.min(solution.values, axis=(0, 1))
    if min(mins[0], mins[-1]) <= 0:
        raise ArithmeticError("Expected positive density and pressure.")
    w = w / w.sum()
    error = np.sqrt(w @ ((fitted - ref) ** 2))
    norm = np.sqrt(w @ (ref**2))
    return dict(
        preset=p.preset,
        method=solution.method,
        steps=solution.diagnostics["steps"],
        reference_balance=defect,
        min_density=float(mins[0]),
        min_pressure=float(mins[-1]),
        fields={
            k: dict(
                rms=float(v),
                reference_rms=float(s),
                relative_rms=float(v / s) if s else None,
            )
            for k, v, s in zip(solution.fields, error, norm, strict=True)
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    element = fit_element() if "noem" in args.method else None
    for i in range(1, 8):
        p = Problem.from_filename(f"Sod{i}.hdf5")
        operator = (
            FieldNetwork.load(model_path(args.models, p))
            if "neural" in args.method
            else None
        )
        for kind in MESHES:
            for n in (48, 96, 192):
                mesh = make_mesh(p.bounds, n, kind=kind, seed=65)
                for method in args.method:
                    op = (
                        element
                        if method == "noem"
                        else operator
                        if method == "neural"
                        else None
                    )
                    ids = np.arange(0, n, 4) if method == "noem" else None
                    result = solve(p, mesh, method=method, operator=op, elements=ids)
                    print(
                        json.dumps(
                            dict(mesh=kind, n=n, **measure(result)), allow_nan=False
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
