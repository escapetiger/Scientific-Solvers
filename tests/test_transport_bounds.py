"""An independent physical check of periodic recovery and its bandwidth assumptions."""

import numpy as np
import pytest

from scientific_solvers import guard_transport, transport_bounds
from scientific_solvers.mesh import Array
from scientific_solvers.orchestrators import CheckedTransport


@pytest.mark.numerical
@pytest.mark.parametrize("n", [47, 64, 512])
@pytest.mark.parametrize("c", [0.0, -1.73, 2.0])
def test_nonzero_mean_signed_and_contaminated_trajectories(n: int, c: float) -> None:
    length = 1.37
    t = np.array([0.0, 0.02, 0.13, 0.25, 4.2])
    modes = np.arange(1, 5)
    rng = np.random.default_rng(576)
    amplitude = rng.normal(size=4)
    phases = rng.normal(size=4)
    points, weights = np.polynomial.legendre.leggauss(16)
    x = (np.arange(n)[:, None] + (1 + points) / 2) / n
    angle = 2 * np.pi * (x - c * t[:, None, None] / length)
    truth = 0.4 + np.sin(angle[..., None] * modes + phases) @ amplitude
    averages = truth @ (weights / 2)
    norm2 = (truth**2 @ weights).sum(axis=1)
    # The last mode includes Nyquist on even grids. The continuous reference
    # carries no such component, so its full energy must count towards error.
    contamination = np.cos(2 * np.pi * (n // 2) * np.arange(n) / n)
    for proposal in (
        averages,
        0.75 * averages,
        averages + 0.2 * contamination,
        averages[::-1],
    ):
        err = ((proposal[..., None] - truth) ** 2 @ weights).sum(axis=1)
        actual = np.sqrt(err / norm2)
        estimate = transport_bounds(
            averages[0],
            proposal,
            speed=c,
            length=length,
            times=t,
            max_mode=4,
        )
        assert np.all(estimate + 1e-12 >= actual)
        assert np.max(estimate - actual) < 0.002


def test_transport_recovery_uses_the_worst_frame_and_detaches_arrays() -> None:
    n = 512
    initial = np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)
    exact = np.stack((initial, np.roll(initial, 64), np.roll(initial, 128)))
    late = exact.copy()
    late[2] *= -1
    calls: list[int] = []

    def recover() -> Array:
        calls.append(1)
        return exact

    def run(proposed: Array | None, limit: float = 0.005) -> CheckedTransport:
        return guard_transport(
            initial,
            proposed,
            speed=1.0,
            length=1.0,
            times=[0.0, 0.125, 0.25],
            max_mode=1,
            limit=limit,
            recover=recover,
        )

    good = run(exact)
    assert not calls and not good.recovered
    assert good.proposal_bounds is good.bounds
    assert not np.shares_memory(good.values, exact)
    assert not good.values.flags.writeable and not good.bounds.flags.writeable
    assert not run(exact, float(good.bounds.max())).recovered
    failed = run(late)
    assert calls == [1] and failed.recovered
    assert failed.proposal_bounds is not None
    assert failed.proposal_bounds[-1] > 1.99 and failed.bounds.max() < 0.005
    np.testing.assert_array_equal(failed.values, exact)
    missing = run(None)
    assert calls == [1, 1] and missing.recovered and missing.proposal_bounds is None
    with pytest.raises(ArithmeticError, match="recovery"):
        run(None, 1e-6)
    assert calls == [1, 1, 1]
    with pytest.raises(ValueError):
        run(exact[:2])
    assert calls == [1, 1, 1]


def test_transport_error_rejects_bad_evidence() -> None:
    u = np.ones(8)
    np.testing.assert_array_equal(
        transport_bounds(u, [u], speed=-2.0, length=1.0, times=[0.5], max_mode=0), [0.0]
    )
    for v in (u * 0, u * 1e-13, (-1.0) ** np.arange(8), np.arange(8), u * np.nan):
        with pytest.raises(ValueError):
            transport_bounds(v, [v], speed=1.0, length=1.0, times=[0.5], max_mode=3)
    for k in (-1, 4, True):
        with pytest.raises(ValueError):
            transport_bounds(u, [u], speed=1.0, length=1.0, times=[0.5], max_mode=k)
    for t in ([], [1, 1], [0.2, 0.1], [-1]):
        with pytest.raises(ValueError):
            transport_bounds(u, [u], speed=1.0, length=1.0, times=t, max_mode=1)
    with pytest.raises(ArithmeticError):
        transport_bounds(u, [u], speed=1e20, length=1.0, times=[1.0], max_mode=1)


@pytest.mark.numerical
def test_independent_dg_recovery_of_a_bad_proposal() -> None:
    from examples.parameterized import QUERIES, checked_transport, finite_elements

    p = QUERIES["transport"]
    reference, _ = finite_elements("transport", p)
    assert not checked_transport(p, reference).recovered
    for v in (None, -reference, 0.75 * reference):
        result = checked_transport(p, v)
        assert result.recovered and result.bounds.max() < 0.01
        np.testing.assert_array_equal(result.values, reference)
