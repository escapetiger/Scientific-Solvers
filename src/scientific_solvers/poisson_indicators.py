"""Query evidence for uniform Poisson fields and a fixed offline calibration rule."""

import math
from collections.abc import Mapping

from scientific_solvers import dataset as ds
from scientific_solvers.contracts import finite_number
from scientific_solvers.p1 import validate_field
from scientific_solvers.poisson import Solution
from scientific_solvers.splits import proposed_groups


def stencil(p: dict[str, float], field: Solution) -> ds.Record:
    """Five-point relative residual on a mapped rectangle, using query data only."""
    params = ds.parameters({"benchmark": "poisson", "parameters": p})
    length = params["L"]
    if min(length, params["kappa"], params["A"]) <= 0:
        raise ValueError("Positive length, conductivity and forcing required")
    n = validate_field(field)
    u = [[0.0] * (n + 1) for _ in range(n + 1)]
    boundary = 0.0
    for (x, y), value in zip(field.coordinates, field.values, strict=True):
        i, j = round(x * n), round(y * n)
        u[j][i] = value
        if i in (0, n) or j in (0, n):
            boundary = max(boundary, abs(value - params["b"]))
    ix = length**-2
    source = []
    residual = []
    for j in range(1, n):
        for i in range(1, n):
            f = (
                params["A"]
                * math.pi**2
                * math.sin(math.pi * j / n)
                * (
                    (1 + ix) * math.sin(math.pi * i / n)
                    + params["beta"] * (1 + 4 * ix) * math.sin(2 * math.pi * i / n)
                )
            )
            laplace = (
                n
                * n
                * (
                    ix * (2 * u[j][i] - u[j][i - 1] - u[j][i + 1])
                    + 2 * u[j][i]
                    - u[j - 1][i]
                    - u[j + 1][i]
                )
            )
            source.append(f)
            residual.append(params["kappa"] * laplace - f)
    norm = math.hypot(*source)
    return {
        "relative_residual": math.hypot(*residual) / norm if norm > 1e-14 else None,
        "boundary": boundary,
    }


def eligible(evidence: ds.Record, threshold: float | None) -> bool:
    """Check usability and the frozen cutoff. Never consult a label."""
    score = evidence.get("relative_residual")
    trace = evidence.get("boundary")
    return (
        finite_number(threshold)
        and finite_number(score)
        and finite_number(trace)
        and 0 <= ds.number(trace) <= 1e-10
        and 0 <= ds.number(score) <= ds.number(threshold) <= 0.05
    )


def fit_cutoff(samples: Mapping[str, tuple[float, float]]) -> float | None:
    """Fit once from all 64 predeclared Poisson calibration (score, error) pairs."""
    expected = {
        g["group_id"] for g in proposed_groups("poisson") if g["role"] == "calibration"
    }
    if set(samples) != expected or len(samples) != 64:
        raise ValueError("Need the complete disjoint Poisson calibration roster")
    slacks = []
    for score, error in samples.values():
        if (
            not finite_number(score)
            or not finite_number(error)
            or min(score, error) < 0
        ):
            raise ValueError("Missing or invalid calibration evidence")
        slacks.append(error - score)
    # ceil(0.95 * (64 + 1)) = 62. Never expand the raw 5% cutoff.
    limit = 0.05 - max(0.0, sorted(slacks)[61])
    return limit if limit >= 0 else None
