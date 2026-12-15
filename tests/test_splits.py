"""Stage 1 metadata checks without reference access or numeric backends."""

from collections import Counter

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups

pytestmark = pytest.mark.core


@pytest.mark.parametrize("family", ["poisson", "heat", "transport"])
def test_split_design_excludes_pilots_and_balances_shifts(family: str) -> None:
    plan = proposed_groups(family)
    assert plan == proposed_groups(family)
    assert len({r["base_id"] for r in plan}) == 480
    pilot = {r["group_id"] for r in ds.sample_pool(family)}
    physical = [ds.physical_id(family, ds.parameters(r)) for r in plan]
    assert physical == [r["group_id"] for r in plan]
    assert len(set(physical)) == 480
    assert not pilot.intersection(physical)
    with pytest.raises(ValueError, match="exposed"):
        proposed_groups(family, excluded=frozenset({physical[0]}))
    counts = Counter(ds.text(row["role"]) for row in plan)
    assert counts == {
        "train": 128,
        "validation": 32,
        "calibration": 64,
        "final_id": 64,
        "final_ood_parameter": 64,
        "final_ood_condition": 64,
        "final_ood_geometry": 64,
    }

    signs: Counter[str] = Counter()
    for row in plan:
        p = ds.parameters(row)
        role = ds.text(row["role"])
        assert 0.5 <= p["A"] <= 1.5 and -0.25 <= p["beta"] <= 0.25
        if role == "final_ood_geometry":
            assert 1.25 <= p["L"] <= 1.5
        else:
            assert p["L"] == 1
        offset = p["gamma"] if family == "transport" else p["b"]
        if role == "final_ood_condition":
            assert 0.25 <= offset <= 0.5
        else:
            assert offset == 0
        extrapolate = role == "final_ood_parameter"
        if family == "transport":
            assert 0 <= p["phase"] < 1
            speed = abs(p["c"])
            assert (1.5 <= speed <= 2) if extrapolate else (0.5 <= speed <= 1.25)
            signs[role] += 1 if p["c"] > 0 else -1
        elif family == "heat":
            k = p["kappa"]
            assert (0.15 <= k <= 0.2) if extrapolate else (0.01 <= k <= 0.1)
        elif extrapolate:
            assert 0.25 <= p["kappa"] <= 0.4 or 2.5 <= p["kappa"] <= 3
            signs[role] += 1 if p["kappa"] > 2 else -1
        else:
            assert 0.5 <= p["kappa"] <= 2
    assert all(v == 0 for v in signs.values())


def test_no_implicit_family_fallback() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        proposed_groups("other")
