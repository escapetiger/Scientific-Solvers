"""Checks for post-execution validation and separate intervention records."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.validation import assess_batch, measure, wilson


def test_descriptive_intervals() -> None:
    assert wilson(32, 32) == pytest.approx([0.8928208017449293, 1])
    assert wilson(31, 32) == pytest.approx([0.8425573617998744, 0.9944621398359969])
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_refuse_prescored_or_missing_execution() -> None:
    record: ds.Record = {
        "case": "one",
        "route": "neural",
        "repeat": 0,
        "validation": "PASS",
        "relative_error": 0.0,
        "execution": "SUCCESS",
        "wall_seconds": 0.01,
    }
    data: ds.Record = {
        "load_seconds": 0.0,
        "records": [{"trial": record, "field": None}],
    }
    queries = {"one": {"L": 1.0}}
    with pytest.raises(ValueError, match="pre-scored"):
        assess_batch("heat", queries, data)
    record.update(validation="UNVERIFIED", relative_error=None)
    with pytest.raises(ValueError, match="disagreement"):
        assess_batch("heat", queries, data)
    record["execution"] = "TIMED_OUT"
    with pytest.raises(ValueError, match="Incomplete"):
        assess_batch("heat", queries, data)
    ds.items(data["records"]).append(
        {"trial": dict(record, route="classical"), "field": None}
    )
    result = assess_batch("heat", queries, data)
    assert all(r["validation"] == "UNVERIFIED" for r in ds.rows(result["pairs"]))


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("family", ["poisson", "heat"])
def test_reference_norm_on_zero_candidate(family: str) -> None:
    p = dict(A=1.5, beta=-0.2, kappa=0.1, L=1.0, b=0.0)
    xy, cells = canonical_grid(16)
    field: ds.Record = {
        "coordinates": xy,
        "triangles": cells,
        "values": [[0.0] * len(xy)] * (1 if family == "poisson" else 4),
    }
    result = measure(family, p, field)
    assert result["primary"] == pytest.approx(1.0, abs=1e-12)
    assert result["weighted_ratio"] == pytest.approx(1.0, abs=1e-12)
    norms = ds.items(result["norm"])
    if family == "poisson":
        assert norms[0] == pytest.approx(7.5 * math.hypot(1, 0.2))
    else:
        assert ds.number(norms[-1]) < ds.number(norms[0])
    with pytest.raises(ValueError):
        measure(family, {**p, "L": 1.4}, field)


@pytest.mark.integration
@pytest.mark.numerical
def test_positive_checkpoint_gate_and_immutable_execution() -> None:
    from copy import deepcopy

    from scientific_solvers.transport_reference import projected_transport

    p = dict(A=0.9, beta=0.1, L=1.0, c=-1.2, phase=0.15, gamma=0.0)
    _, field = projected_transport(p)
    before = deepcopy(field)
    nominal = measure("transport", p, field)
    assert field == before
    assert ds.number(nominal["primary"]) < 0.005
    changed = ds.items(field["values"])
    changed[-1] = [ds.number(v) * 0.92 for v in ds.items(changed[-1])]
    result = measure("transport", p, field)
    assert ds.number(result["weighted_ratio"]) < 0.05 < ds.number(result["primary"])
    changed.pop()
    with pytest.raises(ValueError, match="checkpoints"):
        measure("transport", p, field)
