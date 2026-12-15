"""Configuration and cooperative stop behavior for the N32 Poisson path."""

from typing import Never

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.hybrid import Criterion
from scientific_solvers.poisson_recovery import calibrated_criterion, recover_poisson

P = dict(A=1.0, beta=0.1, b=0.0, L=1.0, kappa=1.0)


def forbidden() -> Never:
    raise AssertionError("The provider must not run")


def test_check_calibration_before_use() -> None:
    args = {
        "model_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "assembled_sha256": "c" * 64,
    }
    record: ds.Record = {
        **args,
        "family": "poisson",
        "mesh": 32,
        "primary": "assembled",
        "rank": 62,
        "methods": {"assembled": {"cutoff": 0.04, "calibration": {"n": 64}}},
        "target": 0.05,
    }
    criterion = calibrated_criterion(record, **args)
    assert criterion == Criterion(0.04, 64)
    for key in args:
        with pytest.raises(ValueError):
            calibrated_criterion({**record, key: "d" * 64}, **args)
    with pytest.raises(ValueError):
        calibrated_criterion({**record, "mesh": 64}, **args)
    with pytest.raises(ValueError):
        calibrated_criterion({**record, "primary": "stencil"}, **args)


def test_cooperative_halt_returns_no_field() -> None:
    for cancel, status in ((True, "CANCELLED"), (False, "TIMED_OUT")):
        result = recover_poisson(
            P,
            forbidden,
            Criterion(0.01, 64),
            seconds=1e-12,
            cancel=lambda: cancel,
        )
        assert not result.accepted and result.solution is None and not result.trace
        assert result.execution["status"] == status
        assert result.reference_validation == result.runtime_validation == "UNVERIFIED"


def test_invalid_scope_and_unbounded_attempts() -> None:
    criterion = Criterion(0.01, 64)
    with pytest.raises(ValueError):
        recover_poisson(P, forbidden, Criterion(0.01, 4))
    with pytest.raises(ValueError):
        recover_poisson(P, forbidden, criterion, correction_iterations=257)
    with pytest.raises(ValueError):
        recover_poisson(P, forbidden, criterion, fallback_iterations=0)
    for shifted in ({"L": 1.25}, {"b": 0.4}, {"kappa": 3.0}):
        with pytest.raises(ValueError):
            recover_poisson({**P, **shifted}, forbidden, criterion)


@pytest.mark.integration
@pytest.mark.numerical
def test_unusable_prediction_runs_native_fallback_only() -> None:
    from scientific_solvers.contracts import Execution

    def missing() -> tuple[None, Execution]:
        return None, {
            "status": "FAILED",
            "elapsed_seconds": 0.0,
            "producer_id": "fixture",
            "timing_scope": "fixture",
            "message": "injected failure",
            "details": {},
        }

    out = recover_poisson(P, missing, Criterion(0.01, 64))
    assert out.accepted and out.solution is not None
    assert [row["action"] for row in out.trace] == ["PREDICT", "FALLBACK", "ACCEPT"]
    assert out.runtime_validation == "PASS" and out.reference_validation == "UNVERIFIED"
