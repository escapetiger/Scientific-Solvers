"""Direct contracts, shifted P1 integration, and transactional heat failures."""

from typing import Any

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_heat import probe_heat, solve_heat
from scientific_solvers.p1 import Coordinates
from scientific_solvers.trajectory import TrajectoryGate

P = dict(A=1.0, beta=0.0, L=1.0, kappa=0.01, b=0.0)
GATE = TrajectoryGate("heat", 0.045)


def forecast(j: int, xy: Coordinates, times: tuple[float, ...]) -> Any:
    import numpy as np

    # A deliberately approximate evolving direction, independent of stored weights.
    x, y = np.array(xy).T
    return np.outer(
        1.0 - 0.2 * np.asarray(times), np.sin(np.pi * x) * np.sin(np.pi * y)
    )


def test_heat_bad_inputs_and_cancel_without_backend() -> None:
    with pytest.raises(ValueError):
        solve_heat(P, "neural")
    with pytest.raises(ValueError):
        solve_heat(P, "hybrid", predict=forecast)
    with pytest.raises(ValueError):
        solve_heat(P, "classical", fail_block_step=True)
    with pytest.raises(ValueError):
        solve_heat(P, "classical", fallback_iterations=0)
    with pytest.raises(ValueError):
        probe_heat(P | {"b": 0.25}, forecast)
    result, report = solve_heat(P, "classical", cancel=lambda: True)
    assert result is None and report["status"] == "CANCELLED"
    result, report = solve_heat(P, "classical", seconds=1e-30)
    assert result is None and report["status"] == "TIMED_OUT"


@pytest.mark.integration
@pytest.mark.numerical
def test_neural_axes_device_and_ownership() -> None:
    result, execution = solve_heat(P, "neural", predict=forecast)
    assert result is not None
    assert result["times"] == ds.TIMES
    assert len(ds.items(ds.items(result["values"])[-1])) == 1089
    assert execution["details"]["runtime_validation"] == "UNVERIFIED"
    for transform in ("astype", "view", "nan", "wrong_time"):

        def bad(j: int, xy: Coordinates, t: tuple[float, ...]) -> object:
            values = forecast(j, xy, t)
            if transform == "astype":
                return values.astype("float32")
            if transform == "view":
                return values.view()
            if transform == "wrong_time":
                return values[:1].copy()
            values[0, 0] = float("nan")
            return values

        field, r = solve_heat(P, "neural", predict=bad)
        assert field is None and r["status"] == "FAILED"


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("changes", [{"kappa": 0.18}, {"b": 0.4}, {"L": 1.4}])
def test_shifted_energy_and_reused_strips(changes: dict[str, float]) -> None:
    import numpy as np

    p = P | changes

    def physical(j: int, xy: Coordinates, t: tuple[float, ...]) -> object:
        return p["b"] + forecast(j, tuple((x / p["L"], y) for x, y in xy), t)

    full, _ = solve_heat(p, "classical")
    strip, r = solve_heat(p, "hybrid", predict=physical, gate=GATE)
    assert full is not None and strip is not None
    assert (
        np.max(np.abs(np.asarray(full["values"]) - np.asarray(strip["values"]))) < 1e-9
    )
    assert [a["action"] for a in ds.rows(r["details"]["actions"])] == [
        "CORRECT",
        "ACCEPT",
    ]
    facts = ds.obj(r["details"]["evidence"])
    assert facts["in_domain"] is False
    energy = ds.number(facts["initial_energy"])
    for step, a in enumerate(ds.rows(facts["attempts"])[1:], 1):
        m = ds.obj(a["metrics"])
        assert a["step"] == step and a["committed"]
        assert ds.number(m["energy"]) <= energy + 1e-12
        assert abs(ds.number(m["balance"])) < 1e-10
        assert ds.integer(ds.obj(a["strip"])["min_reason"]) > 0
        energy = ds.number(m["energy"])


@pytest.mark.integration
@pytest.mark.numerical
def test_late_interface_rejection_preserves_trusted_prefix() -> None:
    import numpy as np

    def broken(j: int, xy: Coordinates, t: tuple[float, ...]) -> object:
        values = forecast(j, xy, t)
        if j == 1:
            i = next(
                i for i, (x, y) in enumerate(xy) if abs(x - 0.5) + abs(y - 0.5) < 1e-10
            )
            values[32, i] += 1.0
        return values

    fixed, r = solve_heat(P, "hybrid", predict=broken, gate=GATE)
    rescued, s = solve_heat(P, "hybrid", predict=broken, gate=GATE, fail_block_step=33)
    assert fixed is not None and rescued is not None
    assert fixed["values"] != []
    assert (
        np.max(np.abs(np.asarray(fixed["values"]) - np.asarray(rescued["values"])))
        < 1e-9
    )
    assert [a["action"] for a in ds.rows(r["details"]["actions"])] == [
        "CORRECT",
        "ACCEPT",
    ]
    assert [a["step"] for a in ds.rows(s["details"]["actions"])] == [33, 33, 64]
    for method in ("hybrid", "no_fallback"):
        field, bad = solve_heat(
            P,
            method,
            predict=broken,
            gate=GATE,
            fail_block_step=33,
            fallback_iterations=1,
        )
        assert field is None and bad["status"] == "FAILED"
        facts = ds.obj(bad["details"]["evidence"])
        assert facts["checkpoint_times"] == ds.TIMES[:3]
        assert facts["partial_values"] == ds.items(fixed["values"])[:3]
        assert facts["committed"] == 32
        assert ds.rows(facts["attempts"])[-1]["step"] == 33
        assert bad["details"]["reference_validation"] == "UNVERIFIED"
        ds.encode(bad)
