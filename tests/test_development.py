from collections import Counter

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.development import (
    PROFILES,
    allocation,
    assignments,
    groups,
    require_development,
    sequence,
)
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import in_domain


def test_rehearsal_never_reuses_a_group() -> None:
    historical = {
        r["group_id"]
        for f in ds.BENCHMARKS
        for r in ds.sample_pool(f) + proposed_groups(f)
    }
    small = groups("integration")
    large = groups("rehearsal")
    actual = {r["group_id"] for r in small + large}
    assert len(small) == 24 and len(large) == 768 and len(actual) == 792
    assert not actual & historical
    for g in small + large:
        p = ds.parameters(g)
        assert in_domain(ds.text(g["benchmark"]), p) == (g["profile"] == "id")
    with pytest.raises(ValueError):
        groups("rehearsal", excluded=frozenset({ds.text(small[0]["group_id"])}))
    with pytest.raises(PermissionError):
        groups("final_id")
    for profile in PROFILES:
        previous = next(
            g for g in proposed_groups("heat") if g["role"] == "final_" + profile
        )
        with pytest.raises(PermissionError):
            require_development(
                small[1]
                | {
                    "parameters": previous["parameters"],
                    "group_id": previous["group_id"],
                }
            )
        with pytest.raises(PermissionError):
            require_development(small[1] | {"parameters": previous["parameters"]})


def test_balanced_sequence_and_labeled_stress() -> None:
    roster = groups("rehearsal")
    for profile in PROFILES:
        for positive in (True, False):
            block = [
                g
                for g in roster
                if g["benchmark"] == "transport"
                and g["profile"] == profile
                and (ds.parameters(g)["c"] > 0) == positive
            ]
            assert len(block) == 32
            assert Counter(sequence(g)[0] for g in block) == {
                m: 4 for m in sequence(block[0])
            }
    assert allocation("rehearsal")["method_groups"] == 6144
    faults = list(assignments("integration", stress=True))
    assert len(faults) == 36
    assert all(
        f and g["profile"] == "id" and m in ("hybrid", "no_fallback")
        for g, m, f in faults
    )
