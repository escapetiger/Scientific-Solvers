"""Exercise the independent review and archived assessment on adversarial records."""

from copy import deepcopy
from math import nextafter

import pytest
from calibrate import cutoff
from review import score
from score import assess
from summarize import stats, wilson


def physical(values, *, family="heat"):
    return dict(
        relative=values,
        norm=[1e-12 if v is None else 1.0 for v in values],
        absolute=[1e-14 if v is None else v for v in values],
        primary=(None if None in values[-3:] else max(values[-3:])),
        degree=12,
        quadrature_difference=1e-15,
        times=[] if family == "poisson" else [0.0, 0.0625, 0.125, 0.25],
        floor=1e-12,
    )


@pytest.mark.parametrize(
    "values,result",
    [
        ([0.01, 0.05, 0.05, 0.05], "PASS"),
        ([0.01, 0.04, nextafter(0.05, 1.0), 0.03], "FAIL"),
        ([0.01, 0.03, 0.06, 0.04], "FAIL"),
        ([0.01, 0.03, None, 0.04], "UNVERIFIED"),
        ([None, 0.03, 0.01, 0.04], "UNVERIFIED"),
        ([None, 0.06, None, 0.04], "FAIL"),
    ],
)
def test_worst_checkpoint_and_unrounded_limit(values, result):
    record = dict(family="heat", profile="id", execution="SUCCESS", field="test")
    row = assess(record, physical(values))
    assert row["validation"] == result
    assert row["passed"] == (result == "PASS")
    score(row)
    row["passed"] = not row["passed"]
    with pytest.raises(ValueError):
        score(row)


def test_invalid_measurement_or_execution():
    record = dict(
        family="poisson", profile="ood_condition", execution="SUCCESS", field="test"
    )
    measurement = physical([0.1], family="poisson")
    row = assess(record, measurement)
    assert row["passed"]
    score(row)
    missing = assess(record, None)
    assert not missing["passed"]
    score(missing)
    for k, v in (
        ("norm", [0.0]),
        ("times", [0.0]),
        ("absolute", [0.09]),
        ("relative", []),
        ("primary", 0.0),
        ("quadrature_difference", 1.01e-10),
    ):
        changed = deepcopy(row)
        changed["metrics"][k] = v
        with pytest.raises(ValueError):
            score(changed)
    for execution in ("FAILED", "TIMED_OUT", "CANCELLED"):
        failed = dict(record, execution=execution, field=None)
        with pytest.raises(ValueError):
            assess(failed, measurement)
        row = assess(failed, None)
        assert not row["passed"] and row["validation"] == "UNVERIFIED"
        score(row)


def test_calibration_rejects_repeated_members_and_bad_acceptance():
    pairs = [dict(group=i, score=0.005, error=0.002) for i in range(64)]
    assert cutoff(pairs) == dict(margin=0.0, cutoff=0.01, accepted=64)
    with pytest.raises(ValueError):
        cutoff(pairs[:-1])
    with pytest.raises(ValueError):
        cutoff(pairs[:-1] + [pairs[0]])
    pairs[-1]["error"] = 0.09
    with pytest.raises(ValueError):
        cutoff(pairs)


def test_schedule_denominators():
    assert wilson(0, 0) == (None, None)
    assert wilson(64, 64)[0] == pytest.approx(0.94337594, abs=1e-6)
    with pytest.raises(ValueError):
        stats([{"group": "duplicate"}] * 2)
