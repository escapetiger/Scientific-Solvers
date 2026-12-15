"""Offline-only continuous P1/P0 integration for the three physical families."""

import math
from functools import lru_cache
from typing import Any

from scientific_solvers import dataset as ds
from scientific_solvers.assessment import triangle_rule
from scientific_solvers.contracts import ValidationStatus, finite_number
from scientific_solvers.p1 import Coordinates, Triangles, validate_field
from scientific_solvers.poisson import Solution
from scientific_solvers.strategy import physical

FLOOR = 1e-12


@lru_cache(maxsize=8)
def _triangle_data(xy: Coordinates, cells: Triangles, degree: int) -> tuple[Any, ...]:
    """Cache reference geometry only. The physical determinant is applied per case."""
    import numpy as np

    validate_field(Solution(xy, (0.0,) * len(xy), cells))
    r, s, w = np.array(triangle_rule(degree)).T
    phi = np.array([1 - r - s, r, s])
    ids = np.asarray(cells)
    vertices = np.asarray(xy)[ids]
    weights = np.abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))[:, None] * w
    x = vertices[:, :, 0] @ phi
    y = vertices[:, :, 1] @ phi
    first = np.sin(math.pi * x) * np.sin(math.pi * y)
    second = np.sin(math.tau * x) * np.sin(math.pi * y)
    return ids, phi, weights, first, second


@lru_cache(maxsize=4)
def _interval_data(n: int, degree: int) -> tuple[Any, Any]:
    import numpy as np

    points, w = np.polynomial.legendre.leggauss(degree)
    return (np.arange(n)[:, None] + (1 + points) / 2) / n, w / (2 * n)


def _geometry(field: ds.Record) -> tuple[Coordinates, Triangles]:
    xy = ds.items(field["coordinates"])
    cells = ds.items(field["triangles"])
    if any(len(ds.items(x)) != 2 for x in xy) or any(
        len(ds.items(t)) != 3 for t in cells
    ):
        raise ValueError("Invalid P1 coordinate or triangle axes")
    coordinates = tuple(
        (ds.number(ds.items(x)[0]), ds.number(ds.items(x)[1])) for x in xy
    )
    triangles = tuple(
        (
            ds.integer(ds.items(t)[0]),
            ds.integer(ds.items(t)[1]),
            ds.integer(ds.items(t)[2]),
        )
        for t in cells
    )
    return coordinates, triangles


def _amplitudes(family: str, p: dict[str, float], time: float) -> tuple[float, float]:
    if family == "poisson":
        first = p["A"] / p["kappa"]
        return first, first * p["beta"]
    rate = p["kappa"] * math.pi**2 * time
    ix = p["L"] ** -2
    return (
        p["A"] * math.exp(-rate * (1 + ix)),
        p["A"] * p["beta"] * math.exp(-rate * (1 + 4 * ix)),
    )


def _measure(
    family: str,
    p: dict[str, float],
    geometry: tuple[Coordinates, Triangles] | None,
    values: Any,
    times: list[float],
    degree: int,
) -> ds.Record:
    import numpy as np

    length = p["L"]
    if geometry is None:
        x, w = _interval_data(values.shape[1], degree)
    else:
        ids, phi, w, first, second = _triangle_data(*geometry, degree)
    weights = length * w
    errors: list[float] = []
    norms: list[float] = []
    relative: list[float | None] = []
    fluctuation: list[float | None] = []
    for t, v in zip(times, values, strict=True):
        if geometry is None:
            angle = math.tau * (x - p["phase"] - p["c"] * t / length)
            exact = p["A"] * (np.sin(angle) + p["beta"] * np.sin(2 * angle)) + p[
                "gamma"
            ] * np.sin(3 * angle)
            computed = v[:, None]
            norm = math.sqrt(length / 2) * math.hypot(
                p["A"], p["A"] * p["beta"], p["gamma"]
            )
            centered = norm
        else:
            a, b = _amplitudes(family, p, t)
            offset = p["b"]
            exact = offset + a * first + b * second
            computed = v[ids] @ phi
            centered = math.sqrt(length) * math.hypot(a, b) / 2
            # The first x-sine has nonzero mean. The second integrates to zero.
            norm = math.sqrt(
                length * (offset**2 + 8 * offset * a / math.pi**2 + (a * a + b * b) / 4)
            )
        norm2 = float(np.sum(weights * exact**2))
        if not math.isfinite(norm) or not math.isclose(
            norm**2, norm2, abs_tol=1e-12, rel_tol=1e-12
        ):
            raise ArithmeticError("Physical reference norm disagrees with quadrature")
        error = math.sqrt(float(np.sum(weights * (computed - exact) ** 2)))
        if not math.isfinite(error):
            raise ArithmeticError("Non-finite physical error")
        norms.append(norm)
        errors.append(error)
        relative.append(error / norm if norm > FLOOR else None)
        fluctuation.append(error / centered if centered > FLOOR else None)
    selected = relative if family == "poisson" else relative[1:]
    primary = None if None in selected else max(ds.number(x) for x in selected)
    # Trapezoidal weights divided by elapsed observation time.
    weights_t = [1.0] if family == "poisson" else [0.125, 0.25, 0.375, 0.25]

    def rms(series: list[float]) -> float:
        return math.sqrt(
            math.fsum(w * v * v for w, v in zip(weights_t, series, strict=True))
        )

    denominator = rms(norms)
    return {
        "times": times if family != "poisson" else [],
        "absolute": errors,
        "norm": norms,
        "relative": relative,
        "primary": primary,
        "weighted_ratio": rms(errors) / denominator if denominator > FLOOR else None,
        "fluctuation_relative": fluctuation,
        "degree": degree,
        "floor": FLOOR,
    }


def measure_physical(
    family: str, parameters: dict[str, float], field: ds.Record
) -> ds.Record:
    """Integrate represented fields against continuous solutions after execution.

    Rectangular P1 coordinates are on the unit square with Jacobian L.
    Uniform P0 edges are physical. Each observation is assessed independently.
    """
    import numpy as np

    p = physical(family, parameters)
    transport = family == "transport"
    ds.obj(
        field,
        {"edges", "times", "values"}
        if transport
        else {"coordinates", "triangles", "times", "values"},
    )
    checkpoints = [] if family == "poisson" else ds.TIMES
    if [ds.number(x) for x in ds.items(field["times"])] != checkpoints:
        raise ValueError("Incomplete or unexpected observation times")
    times = checkpoints or [0.0]
    frames = ds.items(field["values"])
    if len(frames) != len(times) or not all(
        all(map(finite_number, ds.items(frame))) for frame in frames
    ):
        raise ValueError("Non-finite or incomplete trajectory")
    values = np.asarray(frames, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected [observation,degree of freedom]")
    geometry = None
    if transport:
        edges = [ds.number(x) for x in ds.items(field["edges"])]
        n = values.shape[1]
        if len(edges) != n + 1 or any(
            abs(x / p["L"] - i / n) > 2e-14 for i, x in enumerate(edges)
        ):
            raise ValueError("Expected uniform physical P0 edges")
    else:
        geometry = _geometry(field)
        if len(geometry[0]) != values.shape[1]:
            raise ValueError("P1 field and node count disagree")
    high = _measure(family, p, geometry, values, times, 12)
    low = _measure(family, p, geometry, values, times, 8)
    delta = 0.0
    for a, b in zip(ds.items(high["relative"]), ds.items(low["relative"]), strict=True):
        if a is not None and b is not None:
            delta = max(delta, abs(ds.number(a) - ds.number(b)))
        elif (a is None) != (b is None):
            raise ArithmeticError("Inconsistent near-zero norm")
    if delta > 1e-10:
        raise ArithmeticError("Insufficient quadrature accuracy")
    high["quadrature_difference"] = delta
    return high


def grade(family: str, metrics: ds.Record | None, limit: float) -> ValidationStatus:
    """Apply the unrounded target. Failures with no exported field are unverified."""
    if family not in ds.BENCHMARKS or not finite_number(limit) or limit <= 0:
        raise ValueError("Invalid benchmark or error limit")
    if metrics is None:
        return "UNVERIFIED"
    relative = ds.items(metrics["relative"])
    if len(relative) != (1 if family == "poisson" else 4):
        raise ValueError("Unexpected observations")
    selected = relative if family == "poisson" else relative[1:]
    if any(ds.number(x) < 0 for x in relative if x is not None):
        raise ValueError("Negative relative error")
    if any(ds.number(x) > limit for x in selected if x is not None):
        return "FAIL"
    return "UNVERIFIED" if None in selected else "PASS"
