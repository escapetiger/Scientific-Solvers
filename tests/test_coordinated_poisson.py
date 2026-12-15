"""Cross-route contract and live failure isolation, independent of stored weights."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_poisson import _passes, solve_poisson
from scientific_solvers.hybrid import Criterion
from scientific_solvers.p1 import Coordinates
from scientific_solvers.poisson import Solution
from scientific_solvers.strategy import Trace, in_domain

P = dict(A=1.0, beta=0.1, L=1.0, kappa=1.0, b=0.0)
BOUND = Criterion(0.045, 64)


def zero(strip: int, xy: Coordinates) -> tuple[float, ...]:
    return (0.0,) * len(xy)


def test_trace_rejects_bad_query_and_malformed_criterion() -> None:
    with pytest.raises(ValueError):
        Trace("poisson", "hybrid", seconds=float("nan"))
    with pytest.raises(ValueError):
        solve_poisson(P, "reliable")
    with pytest.raises(ValueError):
        solve_poisson(P, "hybrid", predict=zero, criterion=Criterion(0.045, 4))
    with pytest.raises(ValueError):
        solve_poisson(P | {"kappa": 0.0}, "neural", predict=zero)
    with pytest.raises(ValueError):
        solve_poisson(P, "neural", predict=zero, fail_block=True)
    for k, v in (
        ("kappa", 3.0),
        ("A", 1.501),
        ("beta", -0.26),
        ("L", 1.25),
        ("b", 0.25),
    ):
        assert not in_domain("poisson", P | {k: v})
    assert in_domain("poisson", P)


def test_invalid_diagnostic_and_aborted_neural_query() -> None:
    good: ds.Record = {"relative_residual": 0.02, "boundary": 1e-10}
    assert _passes(good, 0.02)
    assert not _passes({}, 0.05)
    for k in good:
        for v in (None, float("nan"), -1.0, True, 1.0):
            assert not _passes(good | {k: v}, 0.05)
    value, report = solve_poisson(P, "neural", predict=zero, cancel=lambda: True)
    assert value is None and report["status"] == "CANCELLED"
    assert report["details"]["stages"] == {}
    value, report = solve_poisson(P, "neural", predict=zero, seconds=1e-30)
    assert value is None and report["status"] == "TIMED_OUT"
    value, report = solve_poisson(
        P, "neural", predict=lambda j, xy: (float("inf"),) * len(xy)
    )
    assert value is None and report["status"] == "FAILED"


def test_neural_reference_grid_and_physical_queries() -> None:
    field, execution = solve_poisson(
        P | {"L": 1.5}, "neural", predict=lambda j, xy: tuple(x for x, y in xy)
    )
    assert isinstance(field, Solution) and max(field.values) == 1.5
    assert max(x for x, y in field.coordinates) == 1.0
    assert execution["details"]["reference_validation"] == "UNVERIFIED"
    assert execution["details"]["runtime_validation"] == "UNVERIFIED"
    assert execution["details"]["actions"] == []
    assert set(ds.obj(execution["details"]["stages"])) == {"inference"}


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize(
    "route,expected",
    [
        ("hybrid", ["CORRECT", "ACCEPT"]),
        ("no_partition", ["CORRECT", "ACCEPT"]),
        ("no_gate", ["CORRECT", "ACCEPT"]),
        ("no_correction", ["FALLBACK", "ACCEPT"]),
        ("cold_correction", ["CORRECT", "ACCEPT"]),
        ("no_fallback", ["CORRECT"]),
    ],
)
def test_bounded_recovery_routes(route: str, expected: list[str]) -> None:
    field, report = solve_poisson(
        P,
        route,
        predict=zero,
        criterion=BOUND,
        fail_block=0 if route == "no_fallback" else None,
    )
    detail = report["details"]
    assert [a["action"] for a in ds.rows(detail["actions"])] == expected
    assert (field is None) == (route == "no_fallback")
    assert report["status"] == ("FAILED" if field is None else "SUCCESS")
    assert detail["reference_validation"] == "UNVERIFIED"
    assert ("exchange" in ds.obj(detail["evidence"])) == (route != "no_partition")
    assert detail["runtime_validation"] == ("UNVERIFIED" if field is None else "PASS")
    assert ds.number(detail["other_seconds"]) >= 0
    ds.encode(report)


@pytest.mark.integration
@pytest.mark.numerical
def test_shift_never_accepts_unchecked_and_exhaustion_is_retained() -> None:
    p = P | {"L": 1.25}

    def accurate(j: int, xy: Coordinates) -> tuple[float, ...]:
        return tuple(
            (math.sin(math.pi * x / 1.25) + 0.1 * math.sin(2 * math.pi * x / 1.25))
            * math.sin(math.pi * y)
            for x, y in xy
        )

    field, report = solve_poisson(p, "hybrid", predict=accurate, criterion=BOUND)
    assert field is not None
    facts = ds.obj(report["details"]["evidence"])
    assert ds.number(ds.obj(facts["prediction"])["relative_residual"]) < BOUND.threshold
    assert not facts["in_domain"]
    assert ds.rows(report["details"]["actions"])[0]["action"] == "CORRECT"

    def missing(j: int, xy: Coordinates) -> tuple[float, ...]:
        raise RuntimeError("Unavailable provider")

    field, report = solve_poisson(
        P, "hybrid", predict=missing, criterion=BOUND, sweeps=1, fallback_iterations=1
    )
    assert field is None and report["status"] == "FAILED"
    details = report["details"]
    assert [a["action"] for a in ds.rows(details["actions"])] == [
        "ADAPT",
        "CORRECT",
        "FALLBACK",
    ]
    assert ds.obj(ds.obj(details["evidence"])["fallback"])["status"] == "FAILED"
