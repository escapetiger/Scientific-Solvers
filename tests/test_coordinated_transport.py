"""Old-state conservation, signed propagation, calibration and rollback."""

from typing import Any

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_transport import (
    N,
    _advance,
    _filtered_flux,
    initial_averages,
    solve_transport,
    step_count,
)
from scientific_solvers.trajectory import TrajectoryGate
from scientific_solvers.transport import advance_upwind

P = dict(c=-0.75, A=1.0, beta=0.15, gamma=0.0, phase=0.1, L=1.0)
GATE = TrajectoryGate("transport", 0.05)


def provider(
    j: int, edges: tuple[float, ...], ids: tuple[int, ...], times: tuple[float, ...]
) -> Any:
    import numpy as np

    # Deliberately crude midpoint forecast for exercising the limiter.
    x = (np.array(ids) + 0.5) / N
    return np.sin(2 * np.pi * (x[None, :] - 0.1 + 0.75 * np.array(times)[:, None]))


def test_cfl_and_stops_before_provider() -> None:
    assert step_count(P) == 192
    assert step_count(P | {"c": 1.25}) == 320
    assert step_count(P | {"c": 1.250001}) == 324
    for invalid in (False, -4, 188, 193, 9000):
        with pytest.raises(ValueError):
            solve_transport(P, "classical", steps=invalid)
    with pytest.raises(ValueError):
        solve_transport(P | {"c": 0.0}, "classical")
    with pytest.raises(ValueError):
        solve_transport(P, "hybrid", predict=provider, gate=GATE, steps=196)
    with pytest.raises(ValueError):
        solve_transport(
            P, "hybrid", predict=provider, gate=GATE, fail_correction_step=0
        )
    field, r = solve_transport(P, "classical", cancel=lambda: True)
    assert field is None and r["status"] == "CANCELLED"
    field, r = solve_transport(P, "classical", seconds=1e-30)
    assert field is None and r["status"] == "TIMED_OUT"


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("speed", [-1.0, 1.0])
def test_upwind_is_same_old_state_for_every_face(speed: float) -> None:
    import numpy as np

    p = P | {"c": speed, "gamma": 0.4, "L": 1.4}
    frames, execution = solve_transport(p, "classical")
    assert frames is not None
    facts = ds.obj(execution["details"]["evidence"])
    dt = ds.number(facts["dt"])
    h = p["L"] / N
    previous = tuple(initial_averages(p).tolist())
    exact, transfers = advance_upwind(
        previous, speed=speed, dt=dt, cell_width=h, steps=step_count(p)
    )
    assert np.max(np.abs(np.asarray(ds.items(frames["values"])[-1]) - exact)) < 1e-13
    assert (
        np.max(
            np.abs(
                np.asarray(facts["interface_transfers"])
                - [transfers[N // 2 - 1], transfers[-1]]
            )
        )
        < 1e-13
    )
    assert frames["times"] == ds.TIMES
    assert ds.number(facts["max_mass_drift"]) < 1e-12
    assert ds.number(facts["cell_balance"]) < 1e-12
    assert ds.number(ds.items(facts["energy_ratios"])[-1]) < 1


@pytest.mark.integration
@pytest.mark.numerical
def test_energy_filter_and_split_are_conservative() -> None:
    import numpy as np

    rng = np.random.default_rng(20261214)
    for c in (-1.0, 1.0):
        for size in (1e-8, 1.0, 1e3):
            old = rng.normal(size=N)
            untouched = old.copy()
            upwind = c * (old if c > 0 else np.roll(old, -1))
            proposed = size * rng.normal(size=N)
            for ratio in (0.1, 0.5):
                limited, weight, score = _filtered_flux(old, upwind, proposed, ratio)
                assert 0 <= weight <= 1 and score > 0
                next_state = _advance(old, limited, ratio, True)
                assert np.array_equal(next_state, _advance(old, limited, ratio, False))
                assert np.array_equal(old, untouched)
                assert next_state @ next_state <= old @ old + 1e-12
                assert abs(float((next_state - old).sum())) < 1e-12
                assert (
                    np.max(
                        np.abs(
                            next_state - old + ratio * (limited - np.roll(limited, 1))
                        )
                    )
                    < 1e-13
                )


@pytest.mark.integration
@pytest.mark.numerical
def test_corrupt_pair_same_interval_and_exhaustion() -> None:
    import numpy as np

    # Use a pure first harmonic for this independent provider.
    p = P | {"beta": 0.0}
    step = step_count(p) // 2 + 1

    def corrupt(
        j: int, edges: tuple[float, ...], ids: tuple[int, ...], t: tuple[float, ...]
    ) -> object:
        values = provider(j, edges, ids, t)
        if j == 1:
            values[step - 1, -1] += 0.25
        return values

    recovered, r = solve_transport(
        p, "hybrid", predict=corrupt, gate=GATE, fail_correction_step=step
    )
    assert recovered is not None
    facts = ds.obj(r["details"]["evidence"])
    assert facts["invalid_pairs"] == 1
    assert ds.number(facts["max_face_jump"]) == pytest.approx(0.125 * abs(p["c"]))
    assert [a["step"] for a in ds.rows(r["details"]["actions"])] == [
        step,
        step,
        step_count(p),
    ]
    values = ds.items(recovered["values"])
    target, _ = advance_upwind(
        tuple(ds.number(v) for v in ds.items(values[-2])),
        speed=p["c"],
        cell_width=1.0 / N,
        dt=ds.number(facts["dt"]),
        steps=step_count(p) // 2,
    )
    assert np.max(np.abs(np.asarray(values[-1]) - target)) < 1e-13
    for method in ("no_fallback", "hybrid"):
        failed, report = solve_transport(
            p,
            method,
            predict=corrupt,
            gate=GATE,
            fail_correction_step=step,
            fail_fallback_step=step,
        )
        assert failed is None and report["status"] == "FAILED"
        details = report["details"]
        failure = ds.obj(details["evidence"])
        assert failure["committed"] == step - 1
        assert failure["partial_values"] == values[:3]
        assert details["reference_validation"] == "UNVERIFIED"
        ds.encode(report)


@pytest.mark.integration
@pytest.mark.numerical
def test_invalid_providers_and_off_support_correction() -> None:
    def bad(
        j: int, edges: tuple[float, ...], ids: tuple[int, ...], t: tuple[float, ...]
    ) -> object:
        return provider(j, edges, ids, t).astype("float32")

    field, execution = solve_transport(P, "neural", predict=bad)
    assert field is None and execution["status"] == "FAILED"
    field, execution = solve_transport(P, "hybrid", predict=bad, gate=GATE)
    assert field is not None and execution["status"] == "SUCCESS"
    assert ds.rows(execution["details"]["actions"])[0]["step"] == 1
    for change in ({"L": 1.5}, {"gamma": 0.5}, {"c": -2.0}):
        f, r = solve_transport(P | change, "hybrid", predict=provider, gate=GATE)
        assert f is not None and r["status"] == "SUCCESS"
        assert ds.rows(r["details"]["actions"])[0]["action"] == "CORRECT"
        assert ds.obj(r["details"]["evidence"])["in_domain"] is False
        ds.encode(r)
