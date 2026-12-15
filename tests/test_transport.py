"""Independent cell integrals, propagation and signed face balances."""

import math
from importlib import import_module
from pathlib import Path

import pytest

from scientific_solvers.transport import advance_upwind


@pytest.mark.core
@pytest.mark.parametrize(
    ("speed", "result", "flux"),
    [
        (1.0, (0.5, 0.5, 0.0), (0.5, 0.0, 0.0)),
        (-1.0, (0.5, 0.0, 0.5), (0.0, 0.0, -0.5)),
    ],
)
def test_signed_face_and_periodic_wrap(
    speed: float, result: tuple[float, ...], flux: tuple[float, ...]
) -> None:
    initial = (1.0, 0.0, 0.0)
    assert advance_upwind(initial, speed=speed, cell_width=1.0, dt=0.5, steps=1) == (
        result,
        flux,
    )


@pytest.mark.core
def test_invalid_window_and_arithmetic_failure() -> None:
    for c, h, dt in [
        (0.0, 1.0, 0.1),
        (1.0, 0.0, 0.1),
        (1.0, 1.0, -0.1),
        (-1.0, 1.0, 0.51),
        (math.nan, 1.0, 1.0),
    ]:
        with pytest.raises(ValueError):
            advance_upwind((0.0, 1.0), speed=c, cell_width=h, dt=dt, steps=1)
    for values, steps in [((), 1), ((math.inf,), 1), ((1.0,), False), ((1.0,), 0)]:
        with pytest.raises(ValueError):
            advance_upwind(values, speed=1.0, cell_width=1.0, dt=0.25, steps=steps)
    with pytest.raises(ArithmeticError):
        advance_upwind((1e308,), speed=1.0, cell_width=4.0, dt=2.0, steps=1)


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("speed", [-1.0, 1.0])
@pytest.mark.parametrize("length", [1.0, 1.5])
def test_three_windows_against_generator_and_exact_cell_averages(
    speed: float, length: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    generate = import_module("t004_reference_solvers").transport_case
    p = dict(A=1.0, beta=0.25, phase=0.125, c=speed, L=length)
    errors: list[list[float]] = [[], [], []]
    for n in (64, 128, 256, 512):
        h = length / n
        steps = n // 2
        dt = 0.25 / steps
        report, field = generate(p, n=n, steps=steps)
        assert report["status"] == "SUCCESS"
        assert field["times"] == [0.0, 0.0625, 0.125, 0.25]

        def exact(t: float, h: float, n: int) -> tuple[float, ...]:
            theta = [
                math.tau * ((i * h - speed * t) / length - 0.125) for i in range(n + 1)
            ]
            primitive = [
                -length / math.tau * (math.cos(a) + 0.125 * math.cos(2 * a))
                for a in theta
            ]
            return tuple((b - a) / h for a, b in zip(primitive, primitive[1:]))

        state = exact(0.0, h, n)
        assert state == pytest.approx(field["values"][0], abs=2e-13)
        for k, count in enumerate([steps // 4, steps // 4, steps // 2]):
            old = state
            state, flux = advance_upwind(
                old, speed=speed, cell_width=h, dt=dt, steps=count
            )
            assert state == pytest.approx(field["values"][k + 1], abs=2e-13)
            assert abs(h * math.fsum(state)) < 1e-12
            for i, u in enumerate(state):
                assert abs(h * (u - old[i]) + flux[i] - flux[i - 1]) < 1e-13
            target = exact(field["times"][k + 1], h, n)
            errors[k].append(math.dist(state, target) / math.hypot(*target))
    for row in errors:
        rates = [math.log2(x / y) for x, y in zip(row, row[1:])]
        assert all(x > 0 for x in rates)
        assert all(0.8 <= x <= 1.2 for x in rates[-2:])
