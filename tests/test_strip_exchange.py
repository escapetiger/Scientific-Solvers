"""Measured overlap changes, pair refusals and native rescue accounting."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import Coordinates
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import propose_strips, solve_schwarz

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_exchange_counts_and_physical_strip_queries() -> None:
    p = dict(A=1.1, beta=0.1, b=0.25, kappa=0.65, L=1.5)
    with PoissonSystem(p, 16) as system:
        seen = []

        def local(j: int, xy: Coordinates) -> tuple[float, ...]:
            seen.append((j, min(x for x, _ in xy), max(x for x, _ in xy)))
            return tuple(
                0.25 + math.sin(math.pi * x / 1.5) * math.sin(math.pi * y)
                for x, y in xy
            )

        guess, exchange = propose_strips(system, local, layers=2)
        assert guess is not None and exchange["common_nodes"] == 5 * 17
        assert seen[0] == pytest.approx((0, 0.0, 0.9375), abs=1e-14)
        assert seen[1] == pytest.approx((1, 0.5625, 1.5), abs=1e-14)
        assert exchange["jump"] == 0 and exchange["discarded"] == 0
        result, execution, report = solve_schwarz(
            system, guess, layers=2, interface_tolerance=1e-12
        )
        expected, _ = system.solve()
        assert (
            result is not None
            and expected is not None
            and execution["status"] == "SUCCESS"
        )
        assert result.values == pytest.approx(expected.values, abs=1e-9)
        assert report["local_successes"] == [report["sweeps"]] * 2
        changes = ds.items(report["exchange_max_update"])
        assert len(changes) == report["sweeps"]
        assert ds.number(changes[0]) > 1e-3 and ds.number(changes[-1]) <= 1e-12
        assert ds.number(ds.items(report["overlap_relative_residual"])[-1]) <= 1e-9


def test_rejected_strip_pair_and_native_failure_are_visible() -> None:
    p = dict(A=0.7, beta=-0.2, b=0.0, kappa=0.6, L=1.0)
    with PoissonSystem(p, 16) as system:

        def mismatched(j: int, xy: Coordinates) -> tuple[float, ...]:
            return tuple(
                1e-6 if j and (round(x * 16), round(y * 16)) == (8, 8) else 0.0
                for x, y in xy
            )

        assert propose_strips(system, mismatched, jump_tolerance=1e-5)[0] is not None
        rejected, exchange = propose_strips(system, mismatched, jump_tolerance=1e-8)
        assert (
            rejected is None and exchange["jump"] == 1e-6 and exchange["discarded"] == 2
        )
        assert all(not e["used"] for e in ds.rows(exchange["strips"]))
        for bad in (math.inf, math.nan, 0.5):

            def broken(
                j: int, xy: Coordinates, value: float = bad
            ) -> tuple[float, ...]:
                return (value if j else 0.0,) * len(xy)

            candidate, failed = propose_strips(system, broken)
            assert candidate is None and not ds.rows(failed["strips"])[1]["valid"]
        solution, status, report = solve_schwarz(system, layers=2, fail_block=1)
        assert solution is None and status["status"] == "FAILED"
        assert report["local_attempts"] == [1, 1] and report["local_successes"] == [
            1,
            0,
        ]
        assert report["sweeps"] == 0
        for layers in (0, -1, 8, True):
            with pytest.raises(ValueError):
                solve_schwarz(system, layers=layers)
        with pytest.raises(ValueError):
            solve_schwarz(system, interface_tolerance=math.nan)
        with pytest.raises(ValueError):
            propose_strips(system, mismatched, jump_tolerance=-1.0)
    with pytest.raises(RuntimeError):
        propose_strips(system, mismatched)
