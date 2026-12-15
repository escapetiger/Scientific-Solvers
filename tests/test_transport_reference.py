"""Independent projection checks for the additive periodic transport profile."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.transport_reference import projected_transport

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


@pytest.mark.parametrize("speed", [-1.25, 1.25])
@pytest.mark.parametrize(("length", "gamma"), [(1.0, 0.0), (1.0, 0.5), (1.5, 0.0)])
def test_projection_agrees_with_cell_primitives(
    speed: float, length: float, gamma: float
) -> None:
    p = dict(A=0.5, beta=-0.25, phase=0.125, c=speed, L=length, gamma=gamma)
    report, field = projected_transport(p)
    n = 512
    h = length / n
    for t, snapshot, check in zip(
        ds.TIMES, ds.items(field["values"]), ds.rows(report["checkpoints"]), strict=True
    ):

        def primitive(x: float, time: float = t) -> float:
            theta = math.tau * ((x - speed * time) / length - 0.125)
            return (
                -length
                / math.tau
                * (
                    0.5 * math.cos(theta)
                    - 0.125 * math.cos(2 * theta) / 2
                    + gamma * math.cos(3 * theta) / 3
                )
            )

        averages = [(primitive((i + 1) * h) - primitive(i * h)) / h for i in range(n)]
        assert snapshot == pytest.approx(averages, abs=2e-13)
        assert abs(h * math.fsum(averages)) < 1e-13
        norm2 = length / 2 * (0.5**2 + 0.125**2 + gamma**2)
        error = math.sqrt(1 - h * math.fsum(x * x for x in averages) / norm2)
        assert ds.number(check["relative_l2"]) == pytest.approx(error, abs=1e-11)
        assert error <= (0.008 if gamma else 0.004)


def test_pilot_projection_and_invalid_geometry() -> None:
    row = next(r for r in ds.small_plan() if r["benchmark"] == "transport")
    p = ds.parameters(row)
    report, _ = projected_transport(p)
    assert (
        max(ds.number(c["relative_l2"]) for c in ds.rows(report["checkpoints"])) < 0.005
    )
    with pytest.raises(ValueError):
        projected_transport({**p, "L": 0.0})
    with pytest.raises(ValueError):
        projected_transport(p, n=0)
