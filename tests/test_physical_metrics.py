"""Known norms and integrals in physical, shifted and near-zero cases."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.physical_metrics import grade, measure_physical


def test_grade_precedence_and_exact_threshold() -> None:
    assert grade("poisson", None, 0.05) == "UNVERIFIED"
    assert grade("poisson", {"relative": [0.05]}, 0.05) == "PASS"
    assert grade("heat", {"relative": [0.4, 0.02, None, 0.05000001]}, 0.05) == "FAIL"
    assert grade("heat", {"relative": [0.4, 0.02, None, 0.05]}, 0.05) == "UNVERIFIED"
    assert grade("heat", {"relative": [0.4, 0.02, 0.01, 0.05]}, 0.05) == "PASS"
    with pytest.raises(ValueError):
        grade("heat", {"relative": [0.01, 0.02]}, 0.05)
    with pytest.raises(ValueError):
        grade("poisson", {"relative": [-1.0]}, 0.05)


def constant(transient: bool, value: float) -> ds.Record:
    xy, cells = canonical_grid(32)
    return {
        "coordinates": [list(x) for x in xy],
        "triangles": [list(x) for x in cells],
        "values": [[value] * len(xy) for _ in range(4 if transient else 1)],
        "times": list(ds.TIMES) if transient else [],
    }


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("family", ["poisson", "heat"])
def test_shifted_physical_norm_and_time_aggregation(family: str) -> None:
    # Constant ambient prediction removes exactly the offset from the error.
    p = dict(A=1.3, beta=0.23, L=1.4, b=0.38, kappa=0.15)
    heat = family == "heat"
    result = measure_physical(family, p, constant(heat, p["b"]))
    error = []
    norm = []
    for t in ds.TIMES if heat else [0.0]:
        a, b = [
            p["A"]
            * scale
            * (
                math.exp(-p["kappa"] * math.pi**2 * (1 + (m / p["L"]) ** 2) * t)
                if heat
                else 1 / p["kappa"]
            )
            for m, scale in ((1, 1.0), (2, p["beta"]))
        ]
        variance = (a * a + b * b) / 4
        error.append(math.sqrt(p["L"] * variance))
        norm.append(
            math.sqrt(
                p["L"] * (variance + p["b"] ** 2 + 2 * p["b"] * a * (2 / math.pi) ** 2)
            )
        )
    assert result["absolute"] == pytest.approx(error, abs=1e-12)
    assert result["norm"] == pytest.approx(norm, abs=1e-12)
    assert result["fluctuation_relative"] == pytest.approx([1.0] * len(norm))
    if heat:

        def weighted(series: list[float]) -> float:
            return sum(w * x * x for w, x in zip([1, 2, 3, 2], series, strict=True))

        assert result["weighted_ratio"] == pytest.approx(
            math.sqrt(weighted(error) / weighted(norm)), abs=1e-12
        )
        assert result["primary"] == pytest.approx(
            max(x / y for x, y in zip(error[1:], norm[1:], strict=True))
        )


@pytest.mark.integration
@pytest.mark.numerical
def test_physical_period_and_additive_third_mode() -> None:
    n = 512
    p = dict(A=0.5, beta=0.25, phase=0.81, gamma=0.5, c=-1.9, L=1.5)
    field: ds.Record = {
        "edges": [p["L"] * i / n for i in range(n + 1)],
        "times": list(ds.TIMES),
    }
    # Integrate each initial mode between displaced physical cell edges.
    amps = [0.5, 0.125, 0.5]
    frames: list[list[float]] = []
    for t in ds.TIMES:

        def antiderivative(i: int) -> float:
            x = i / n - p["phase"] - t * p["c"] / p["L"]
            return sum(
                -a * math.cos(m * math.tau * x) / (m * math.tau)
                for m, a in enumerate(amps, 1)
            )

        frames.append(
            [n * (antiderivative(i + 1) - antiderivative(i)) for i in range(n)]
        )
    field["values"] = frames
    metric = measure_physical("transport", p, field)
    projection = math.sqrt(
        sum(
            a * a * (1 - (math.sin(m * math.pi / n) / (m * math.pi / n)) ** 2)
            for m, a in enumerate(amps, 1)
        )
        / sum(a * a for a in amps)
    )
    assert metric["primary"] == pytest.approx(projection, abs=1e-11)
    assert metric["norm"] == pytest.approx([math.sqrt(1.5 / 2) * math.hypot(*amps)] * 4)
    for replacement in (
        {"times": ds.TIMES[:3]},
        {"edges": [i / n for i in range(n + 1)]},
        {"values": frames[:3]},
        {"values": [[True] * n for _ in range(4)]},
    ):
        with pytest.raises(ValueError):
            measure_physical("transport", p, field | replacement)


@pytest.mark.integration
@pytest.mark.numerical
def test_small_norm_preserves_absolute_error_and_missing_ratio() -> None:
    p = dict(A=1e-13, L=1.0, kappa=1.0, beta=0.1, b=0.0)
    field = constant(False, 0.0)
    metrics = measure_physical("poisson", p, field)
    assert metrics["primary"] is None and metrics["weighted_ratio"] is None
    assert ds.number(ds.items(metrics["absolute"])[0]) > 0
    assert grade("poisson", metrics, 0.05) == "UNVERIFIED"
    ds.items(ds.items(field["triangles"])[0])[0] = True
    with pytest.raises(ValueError):
        measure_physical("poisson", p, field)
