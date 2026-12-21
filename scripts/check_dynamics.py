"""Independent smooth-wave and small-perturbation tests for six PDE families."""

import argparse
import json
from itertools import product
from math import exp, pi, sqrt

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from scientific_solvers import (
    MESHES,
    Inputs,
    Problem,
    Solution,
    fit_element,
    make_mesh,
    solve,
)
from scientific_solvers.mesh import Array
from scientific_solvers.neural.simplex import ElementOperator

EPS = 1.0e-4

CASES = (
    Problem("burgers", parameters={"nu": 0.1}, end=0.4),
    Problem("diff_sorp", parameters={"diffusion": 4 / (3 * pi), "n_f": 1.0}, end=1.0),
    Problem("1d_reacdiff", end=0.08),
    Problem("2d_reacdiff", parameters={"k": 0.0}, end=0.5),
    Problem("swe", boundary="periodic", bounds=((0.0, 1.0),) * 2, end=0.125),
    Problem("ns_incom", boundary="periodic", end=0.1),
)


def wave(p: Problem, points: Array, t: float) -> Array:
    """Physical fields, or their derivative with respect to perturbation size."""
    x = points[..., 0]
    a = p.parameters
    if p.family == "burgers":
        k = a["nu"] / pi
        b = 0.6 * exp(-4 * pi * pi * k * t)
        u = 4 * pi * k * b * np.sin(2 * pi * x) / (1 + b * np.cos(2 * pi * x))
        return u[..., None]
    if p.family == "diff_sorp":
        d = a["diffusion"]
        k = 3 * pi / 4
        storage = 1 + (1 - a["porosity"]) * a["density"] * a["k_f"] / a["porosity"]
        c = 1 - x / (1 + d) + 0.3 * exp(-k * k * d * t / storage) * np.sin(k * x)
        return c[..., None]
    if p.family == "1d_reacdiff":
        # Derivative of the logistic flow about m(0) = 0.3.
        m = 1 / (1 + (0.7 / 0.3) * exp(-a["rho"] * t))
        u = (
            exp(-4 * pi * pi * a["nu"] * t)
            * m
            * (1 - m)
            / (0.3 * 0.7)
            * np.sin(2 * pi * x)
        )
        return u[..., None]
    y = points[..., 1]
    if p.family == "2d_reacdiff":
        # Neumann eigenmode in the linearization at the origin.
        lam = 2 * pi * pi
        linear = np.array([[1 - a["du"] * lam, -1], [1, -1 - a["dv"] * lam]])
        amplitudes = expm(t * linear) @ np.array([1.0, 0.5])
        mode: Array = (np.cos(pi * x) * np.cos(pi * y))[..., None] * amplitudes
        return mode
    if p.family == "swe":
        # The left-running invariant is -2. Invert x = a+(3c(a)-2)t.
        c = np.ones_like(x)
        for _ in range(32):
            c = 1 + 0.12 * np.sin(2 * pi * (x - (3 * c - 2) * t))
        return np.stack((c**2, 2 * (c - 1), np.zeros_like(c)), axis=-1)
    if p.family == "ns_incom":
        decay = exp(-8 * pi * pi * a["nu"] * t)
        u = np.sin(2 * pi * x) * np.cos(2 * pi * y) * decay
        v = -np.cos(2 * pi * x) * np.sin(2 * pi * y) * decay
        return np.stack((u, v, np.ones_like(u)), axis=-1)
    raise ValueError(p.family)


def relative(
    p: Problem, kind: str, method: str, n: int, element: ElementOperator
) -> dict[str, float]:
    mesh = make_mesh(p.bounds, n, kind=kind, seed=12)
    mode = wave(p, mesh.points, 0)
    tangent = p.family.endswith("reacdiff")
    base = 0.3 if p.family == "1d_reacdiff" else 0.0
    force = np.zeros_like(mesh.points) if p.family == "ns_incom" else None
    operator = element if method == "noem" else None
    ids = np.arange(0, len(mesh.cells), 4) if operator is not None else None
    dt = p.end / (4 * n)

    def simulate(initial: Array) -> Solution:
        return solve(
            p,
            mesh,
            inputs=Inputs(initial, force=force),
            method=method,
            frames=2,
            operator=operator,
            elements=ids,
            dt=dt,
        )

    result = simulate(base + EPS * mode if tangent else mode)
    second = simulate(base - EPS * mode) if tangent else None
    if mesh.dimension == 1:
        z, weights = np.polynomial.legendre.leggauss(7)
        barycentric = 0.5 * np.stack((1 - z, 1 + z), axis=1)
        weights *= 0.5
    else:
        barycentric = np.eye(3) * 0.5 + 1 / 6
        weights = np.full(3, 1 / 3)
    r = result.mesh
    x = np.einsum("ij,cjd->cid", barycentric, r.points[r.cells])
    oracle = wave(p, x, p.end)
    errors: dict[str, float] = {}
    for i, name in enumerate(result.fields):
        if name == "tracer" or (p.family == "swe" and name == "vy"):
            continue
        coefficients = result.local(name)
        if second is not None:
            coefficients = (coefficients - second.local(name)) / (2 * EPS)
        predicted = coefficients @ barycentric.T
        if name == "pressure":
            # Compare modulo the spatially constant pressure gauge.
            factor = 0.25 * exp(-16 * pi * pi * p.parameters["nu"] * p.end)
            reference = factor * np.cos(4 * pi * x).sum(axis=-1)
            predicted -= (r.volumes @ (predicted @ weights)) / r.volumes.sum()
            reference -= (r.volumes @ (reference @ weights)) / r.volumes.sum()
        else:
            reference = oracle[..., i]
        offset = 1.0 if name == "height" else 0.0
        error = r.volumes @ ((predicted - reference) ** 2 @ weights)
        norm = r.volumes @ ((reference - offset) ** 2 @ weights)
        errors[name] = float(np.sqrt(error / norm))
    return errors


def dam_break(
    kind: str, method: str, n: int, element: ElementOperator
) -> dict[str, float]:
    """Wet planar dam in a closed box before waves reach either end."""
    p = Problem("swe", bounds=((0.0, 1.0), (0.0, 0.2)), boundary="wall", end=0.15)
    mesh = make_mesh(p.bounds, (n, 1 + n // 5), kind=kind, seed=65)
    depth = 1.0 + (mesh.points[:, 0] < 0.5)
    data = Inputs(np.column_stack((depth, np.zeros_like(mesh.points))))
    operator = element if method == "noem" else None
    ids = np.arange(0, len(mesh.cells), 4) if operator else None
    solution = solve(
        p, mesh, inputs=data, method=method, frames=4, operator=operator, elements=ids
    )
    # Match the left rarefaction and the right Rankine–Hugoniot curve.
    c = sqrt(2)
    middle = brentq(
        lambda h: 2 * (c - sqrt(h)) - (h - 1) * sqrt((1 + h) / (2 * h)), 1, 2
    )
    speed = 2 * (c - sqrt(middle))
    tail = speed - sqrt(middle)
    shock = speed * middle / (middle - 1)
    weights = np.eye(3) * 0.5 + 1 / 6
    m = solution.mesh
    x = (m.points[m.cells, 0] @ weights.T - 0.5) / p.end
    regions = [x < -c, x < tail, x < shock]
    exact = {
        "height": np.select(
            regions, [2.0, ((2 * c - x) / 3) ** 2, middle], default=1.0
        ),
        "vx": np.select(regions, [0.0, 2 * (c + x) / 3, speed], default=0.0),
    }
    out = {
        "mass_drift": abs(solution.integral("height") - solution.integral("height", 0)),
        "min_depth": float(solution.field("height").min()),
        "max_depth": float(solution.field("height").max()),
    }
    for key, reference in exact.items():
        defect = abs(solution.local(key) @ weights.T - reference)
        out["mean_absolute_" + key] = float(m.volumes @ defect.mean(axis=1) / 0.2)
    return out


def stability(element: ElementOperator) -> None:
    """Check mass, wet states, divergence and the tracer range in long runs."""
    for family, kind, method in product(
        ("swe", "ns_incom"), MESHES, ("cg", "dg", "noem")
    ):
        cases = []
        if family == "swe":
            for seed, bc in enumerate(("outflow", "wall", "periodic")):
                for n, h in ((12, 2.0), (9, 10.0)):
                    cases.append(
                        (
                            n,
                            Problem(
                                family, seed=seed, boundary=bc, parameters={"inner": h}
                            ),
                        )
                    )
        else:
            for i, bc in enumerate(("no_slip", "periodic")):
                for seed, v, nu in (
                    (473, 0.4, 0.01),
                    (394, 0.8, 0.0),
                    (505, 1.3, 0.01),
                ):
                    cases.append(
                        (
                            10,
                            Problem(
                                family,
                                seed=seed + i,
                                boundary=bc,
                                parameters={"speed": v, "nu": nu},
                            ),
                        )
                    )
        for n, p in cases:
            mesh = make_mesh(p.bounds, n, kind=kind, seed=123 + p.seed)
            op = element if method == "noem" else None
            ids = np.arange(0, len(mesh.cells), 4) if op else None
            result = solve(p, mesh, method=method, operator=op, elements=ids)
            measurements: dict[str, float] = {}
            if family == "swe":
                mass = np.array(
                    [result.integral("height", j) for j in range(len(result.times))]
                )
                drift = float(np.max(abs(mass - mass[0])))
                depth = float(result.values[:, :, 0].min())
                measurements.update(mass_change=drift, min_depth=depth)
                if depth <= 0 or (p.boundary != "outflow" and drift > 1e-8):
                    raise ArithmeticError("Depth or mass failure in the wet dam.")
            else:
                q = result.values[:, :, 2]
                excess = max(float(q.max() - q[0].max()), float(q[0].min() - q.min()))
                div = float(result.diagnostics["weak_divergence"])
                measurements.update(tracer_overshoot=excess, weak_divergence=div)
                if excess > 1e-8 or div > 1e-7:
                    raise ArithmeticError(
                        "Tracer range or pressure projection failure."
                    )
            print(
                json.dumps(
                    dict(
                        family=family,
                        seed=p.seed,
                        mesh=kind,
                        method=method,
                        n=n,
                        boundary=p.boundary,
                        steps=result.diagnostics["steps"],
                        **measurements,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument(
        "--dam", action="store_true", help="Compare a wet dam with a Riemann solution."
    )
    checks.add_argument(
        "--stability",
        action="store_true",
        help="Run long shallow-water and tracer checks.",
    )
    args = parser.parse_args()
    element = fit_element()
    if args.stability:
        stability(element)
        return
    if args.dam:
        for kind, method, n in product(MESHES, ("cg", "dg", "noem"), (15, 31, 63)):
            output = dict(
                mesh=kind, method=method, n=n, **dam_break(kind, method, n, element)
            )
            print(json.dumps(output, allow_nan=False), flush=True)
        return
    for p in CASES:
        sizes = (16, 32, 64, 128) if p.equation.dimension == 1 else (6, 12, 24)
        for kind in MESHES:
            for method in ("cg", "dg", "noem"):
                errors = [relative(p, kind, method, n, element) for n in sizes]
                row = dict(
                    family=p.family,
                    method=method,
                    mesh=kind,
                    resolutions=sizes,
                    relative_l2=errors,
                )
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
