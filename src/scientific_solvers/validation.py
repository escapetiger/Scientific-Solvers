"""Offline continuous scoring of the Stage 1 unit-domain validation runs."""

import math
from statistics import median

from scientific_solvers import dataset as ds
from scientific_solvers.assessment import triangle_rule
from scientific_solvers.p1 import validate_field
from scientific_solvers.poisson import Solution


def measure(
    family: str, p: dict[str, float], field: ds.Record, degree: int = 12
) -> ds.Record:
    """Integrate P1 or P0 fields against the continuous ID solution after execution."""
    import numpy as np

    if (
        p["L"] != 1
        or p.get("b", 0) != 0
        or p.get("gamma", 0) != 0
        or degree not in (8, 12)
    ):
        raise ValueError("This comparator covers unit-domain validation only")
    ds.parameters({"benchmark": family, "parameters": p})
    times = [0.0] if family == "poisson" else ds.TIMES
    values = np.asarray(field["values"], dtype=np.float64)
    if values.ndim != 2 or len(values) != len(times) or not np.isfinite(values).all():
        raise ValueError("Invalid field shape or missing checkpoints")
    if family == "transport":
        n = values.shape[1]
        if n < 2:
            raise ValueError("Missing physical cells")
        points, w = np.polynomial.legendre.leggauss(degree)
        x = (np.arange(n)[:, None] + (1 + points) / 2) / n
        weights = w / (2 * n)
    else:
        xy = np.asarray(field["coordinates"], dtype=np.float64)
        cells = np.asarray(field["triangles"])
        validate_field(
            Solution(
                tuple(map(tuple, xy.tolist())),
                tuple(values[0].tolist()),
                tuple(map(tuple, cells.tolist())),
            )
        )
        r, s, w = np.array(triangle_rule(degree)).T
        barycentric = np.array([1 - r - s, r, s])
        vertices = xy[cells]
        weights = np.abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))[:, None] * w
        x = vertices[:, :, 0] @ barycentric
        y = vertices[:, :, 1] @ barycentric
        first = np.sin(math.pi * x) * np.sin(math.pi * y)
        second = np.sin(2 * math.pi * x) * np.sin(math.pi * y)

    absolute = []
    norms = []
    relative = []
    for t, v in zip(times, values, strict=True):
        if family == "transport":
            angle = math.tau * (x - p["phase"] - p["c"] * t)
            exact = p["A"] * (np.sin(angle) + p["beta"] * np.sin(2 * angle))
            computed = v[:, None]
            norm = math.hypot(p["A"], p["A"] * p["beta"]) / math.sqrt(2)
        else:
            if family == "poisson":
                a = p["A"] / p["kappa"]
                b = a * p["beta"]
            else:
                rate = math.pi**2 * p["kappa"] * t
                a = p["A"] * math.exp(-2 * rate)
                b = p["A"] * p["beta"] * math.exp(-5 * rate)
            norm = math.hypot(a, b) / 2
            exact = a * first + b * second
            computed = v[cells] @ barycentric
        norm2 = float(np.sum(weights * exact**2))
        if norm <= 1e-12 or not math.isclose(
            norm**2, norm2, abs_tol=1e-12, rel_tol=1e-12
        ):
            raise ValueError("Unverified reference norm")
        error = math.sqrt(float(np.sum(weights * (computed - exact) ** 2)))
        if not math.isfinite(error):
            raise ValueError("Invalid physical error")
        absolute.append(error)
        norms.append(norm)
        relative.append(error / norm)
    primary = relative[0] if family == "poisson" else max(relative[1:])
    time_weights = [1] if family == "poisson" else [1, 2, 3, 2]

    def weighted(series: list[float]) -> float:
        return math.fsum(w * x * x for w, x in zip(time_weights, series, strict=True))

    return {
        "times": [] if family == "poisson" else list(times),
        "absolute": absolute,
        "norm": norms,
        "relative": relative,
        "primary": primary,
        "weighted_ratio": math.sqrt(weighted(absolute) / weighted(norms)),
    }


def _verified(family: str, p: dict[str, float], field: ds.Record) -> ds.Record:
    result = measure(family, p, field)
    low = measure(family, p, field, degree=8)
    delta = max(
        abs(ds.number(a) - ds.number(b))
        for a, b in zip(
            ds.items(result["relative"]), ds.items(low["relative"]), strict=True
        )
    )
    if delta > 1e-10:
        raise ValueError("Unverified quadrature")
    return {**result, "quadrature_difference": delta}


def wilson(passed: int, total: int) -> list[float]:
    """Two-sided 95% Wilson score interval for a descriptive pass fraction."""
    if total <= 0 or not 0 <= passed <= total:
        raise ValueError("Invalid pass count")
    z = 1.959963984540054
    p = passed / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
        / (1 + z * z / total)
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def assess_batch(
    family: str, queries: dict[str, dict[str, float]], data: ds.Record
) -> ds.Record:
    """Keep nominal pairs complete and controlled rejection outside their statistics."""
    routes = ("classical", "neural")
    expected = {(case, method) for case in queries for method in routes}
    results: list[ds.Record] = []
    for row in ds.rows(data["records"]):
        trial = ds.obj(row["trial"])
        case = ds.text(trial["case"])
        method = ds.text(trial["route"])
        if (
            (case, method) not in expected
            or trial["repeat"] != 0
            or trial["validation"] != "UNVERIFIED"
            or trial["relative_error"] is not None
        ):
            raise ValueError("Unexpected pair or pre-scored candidate")
        expected.remove((case, method))
        if (
            trial["execution"] not in ("SUCCESS", "FAILED", "CANCELLED", "TIMED_OUT")
            or ds.number(trial["wall_seconds"]) < 0
        ):
            raise ValueError("Invalid execution or cost")
        if (trial["execution"] == "SUCCESS") != (row["field"] is not None):
            raise ValueError("Execution/field disagreement")
        result = trial.copy()
        if row["field"] is not None:
            metrics = _verified(family, queries[case], ds.obj(row["field"]))
            result["metrics"] = metrics
            result["relative_error"] = metrics["primary"]
            result["validation"] = (
                "PASS" if ds.number(metrics["primary"]) <= 0.05 else "FAIL"
            )
        results.append(result)
    if expected or not results:
        raise ValueError("Incomplete paired validation")
    summary: ds.Record = {}
    for method in routes:
        records = [r for r in results if r["route"] == method]
        passed = sum(r["validation"] == "PASS" for r in records)
        costs = sorted(ds.number(r["wall_seconds"]) for r in records)
        errors = [
            ds.number(r["relative_error"])
            for r in records
            if r["relative_error"] is not None
        ]
        summary[method] = {
            "attempts": len(records),
            "passed": passed,
            "pass_interval": wilson(passed, len(records)),
            "unverified": len(records) - len(errors),
            "mean": math.fsum(errors) / len(errors) if errors else None,
            "worst": max(errors, default=None),
            "median_seconds": median(costs),
            "p95_seconds": costs[math.ceil(0.95 * len(records)) - 1],
            "total_seconds": math.fsum(costs),
        }
    report: ds.Record = {
        "summary": summary,
        "pairs": results,
        "load_seconds": data["load_seconds"],
    }
    if family == "poisson":
        forced = ds.obj(data["forced"]).copy()
        if (
            forced["forced"] is not True
            or forced["case"] != next(iter(queries))
            or forced["action"] != "CORRECT"
        ):
            raise ValueError("Unexpected forced case")
        for key in ("proposal", "corrected"):
            if forced[key] is not None:
                forced[key] = _verified(
                    family, queries[ds.text(forced["case"])], ds.obj(forced[key])
                )
        report["forced"] = forced
    return report
