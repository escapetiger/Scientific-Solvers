"""Offline analytic projection for the smooth periodic transport benchmark."""

import math

from scientific_solvers import dataset as ds


def projected_transport(
    parameters: dict[str, float], n: int = 512
) -> tuple[ds.Record, ds.Record]:
    """Project the exact translated profile into uniform physical cell averages.

    The output contains four snapshots of N cell averages and N+1 edges.
    Compute all fields on CPU in binary64. The reference assessment compares
    the P0 representation with the continuous profile using two Gauss rules.
    This offline path never selects a runtime method.
    """
    import numpy as np

    if type(n) is not int or not 32 <= n <= 2048:
        raise ValueError("Reference projection requires 32 to 2048 cells")
    p = ds.parameters({"benchmark": "transport", "parameters": parameters})
    length = p["L"]
    if min(length, p["A"]) <= 0 or p["c"] == 0:
        raise ValueError("Positive length, amplitude and nonzero speed required")
    h = length / n
    centers = (np.arange(n, dtype=np.float64) + 0.5) / n
    modes = (p["A"], p["A"] * p["beta"], p["gamma"])
    rules = [np.polynomial.legendre.leggauss(degree) for degree in (8, 12)]
    snapshots = []
    measurements: list[ds.Record] = []
    for t in ds.TIMES:
        phase = centers - p["phase"] - p["c"] * t / length
        averages = modes[0] * np.sinc(1 / n) * np.sin(math.tau * phase)
        for m, a in enumerate(modes[1:], 2):
            averages += a * np.sinc(m / n) * np.sin(math.tau * m * phase)
        errors = []
        for points, weights in rules:
            theta = math.tau * (phase[:, None] + points / (2 * n))
            exact = p["A"] * (np.sin(theta) + p["beta"] * np.sin(2 * theta))
            exact += p["gamma"] * np.sin(3 * theta)
            norm2 = h / 2 * float(np.sum(weights * exact**2))
            if not math.isclose(
                norm2, length * math.hypot(*modes) ** 2 / 2, rel_tol=1e-12
            ):
                raise ArithmeticError("Transport projection norm mismatch")
            norm = math.sqrt(norm2)
            if norm <= 1e-12:
                raise ValueError("Reference below the norm floor")
            absolute = math.sqrt(
                h / 2 * float(np.sum(weights * (averages[:, None] - exact) ** 2))
            )
            errors.append(absolute / norm)
        if not all(map(math.isfinite, errors)) or abs(errors[0] - errors[1]) > 1e-10:
            raise ArithmeticError("Invalid transport quadrature")
        snapshots.append(averages.tolist())
        measurements.append(
            {
                "time": t,
                "relative_l2": errors[-1],
                "absolute_l2": absolute,
                "reference_norm": norm,
                "quadrature_difference": abs(errors[0] - errors[1]),
            }
        )
    return (
        {"status": "SUCCESS", "checkpoints": measurements},
        {
            "representation": "FV-piecewise-constant",
            "dtype": "float64",
            "edges": np.linspace(0, length, n + 1).tolist(),
            "times": list(ds.TIMES),
            "values": snapshots,
        },
    )
