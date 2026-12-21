"""Component-wise physical errors for continuous piecewise-linear field samples."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..mesh import Array, Mesh, real
from ..neural.field import _quadrature

METRICS = (
    "relative_l2",
    "rmse",
    "mae",
    "max_abs",
    "mean_bias",
    "integral_error",
    "gradient_rmse",
)


def _square(mesh: Mesh, x: Array) -> Array:
    """Domain average of the exact P1 mass quadratic form per time and field."""
    k = mesh.dimension + 1
    out = np.empty((len(x), x.shape[-1]), dtype=np.float64)
    weights = mesh.volumes / (mesh.volumes.sum() * k * (k + 1))
    for t, y in enumerate(x):
        z = y[mesh.cells]
        out[t] = weights @ ((z * z).sum(axis=1) + z.sum(axis=1) ** 2)
    return out


def moments(
    mesh: Mesh,
    prediction: Array,
    reference: Array,
    *,
    transient: bool,
    gradient: bool = True,
) -> Array:
    """Keep sufficient statistics per time and channel. Omit the supplied initial state."""
    a, b = real(prediction, "prediction"), real(reference, "reference")
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[1] != len(mesh.points)
        or len(a) <= int(transient)
    ):
        raise ValueError("Compare fields on a shared time, vertex and component grid.")
    a, b = a[int(transient) :], b[int(transient) :]
    with np.errstate(over="raise", invalid="raise"):
        w = _quadrature(mesh)
        diff = a - b
        abs_error = np.abs(diff)
        bias = np.einsum("v,tvc->tc", w, diff)
        grad2 = np.zeros_like(bias)
        if gradient:
            for t, field in enumerate(diff):
                grad = np.einsum("ekc,ekd->ecd", field[mesh.cells], mesh.gradients)
                grad2[t] = mesh.volumes @ (grad * grad).sum(axis=2) / mesh.volumes.sum()
        return np.stack(
            (
                _square(mesh, diff),
                _square(mesh, b),
                np.einsum("v,tvc->tc", w, abs_error),
                abs_error.max(axis=1),
                bias,
                np.abs(bias) * mesh.volumes.sum(),
                grad2,
            ),
            axis=-1,
        )


def summarize(
    rows: Sequence[Array],
    fields: Sequence[str],
    times: Array,
    metrics: Sequence[str] = METRICS,
) -> dict[str, Any]:
    """Pool squared norms before ratios. A zero denominator has no relative error."""
    values = np.stack(rows)
    if (
        values.shape != (len(rows), len(times), len(fields), 7)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid evaluation moments.")

    def reduce(a: Array) -> dict[str, Any]:
        result = {}
        for i, name in enumerate(fields):
            group = a[..., i, :].reshape(-1, 7)
            error, scale, mae, _, bias, integral, grad = group.mean(axis=0)
            aggregate = {
                "relative_l2": float(np.sqrt(error / scale)) if scale > 0 else None,
                "rmse": float(np.sqrt(error)),
                "mae": float(mae),
                "max_abs": float(group[:, 3].max()),
                "mean_bias": float(bias),
                "integral_error": float(integral),
                "gradient_rmse": float(np.sqrt(grad)),
            }
            result[name] = {k: aggregate[k] for k in metrics}
        return result

    return {
        "count": len(rows),
        "overall": reduce(values),
        "by_time": [
            {"time": float(t), "fields": reduce(values[:, i])}
            for i, t in enumerate(times)
        ],
        "by_sample": [reduce(a) for a in values],
    }


def assess_limits(
    distributions: dict[str, Any], criterion: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate user limits on pooled fields, preserving undefined relative errors."""
    rows = {}
    for part, scores in distributions.items():
        key = part.removeprefix("final_")
        if key not in criterion["limits"]:
            continue
        value = scores["overall"][criterion["field"]][criterion["metric"]]
        limit = criterion["limits"][key]
        status = (
            "undefined"
            if value is None
            else ("met" if abs(value) <= limit else "exceeded")
        )
        rows[key] = {"value": value, "limit": limit, "status": status}
    return {
        "field": criterion["field"],
        "metric": criterion["metric"],
        "partitions": rows,
    }
