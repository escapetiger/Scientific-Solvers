import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import Trace
from scientific_solvers.trajectory import (
    Suffix,
    TrajectoryGate,
    fit_trajectory,
    restore_gate,
)

ARTIFACTS = dict(model_sha256="1" * 64, dataset_sha256="2" * 64, source_sha256="3" * 64)


def test_allocation_and_rank() -> None:
    groups = proposed_groups("heat")
    ids = [ds.text(g["group_id"]) for g in groups if g["role"] == "calibration"]
    samples = {k: (0.001, i / 10000) for i, k in enumerate(ids)}
    record = fit_trajectory("heat", samples, **ARTIFACTS)
    gate = restore_gate("heat", record, **ARTIFACTS)
    assert record["rank"] == 62 and gate.cutoff == pytest.approx(
        0.05 - (0.0061 - 0.001)
    )
    assert gate.allows(gate.cutoff, supported=True)
    assert not gate.allows(None, supported=True)
    assert not gate.allows(0.001, supported=False)
    assert not gate.allows(float("nan"), supported=True)
    assert not gate.allows(-0.001, supported=True)
    for k in ARTIFACTS:
        with pytest.raises(ValueError):
            restore_gate("heat", record | {k: "4" * 64}, **ARTIFACTS)
    for k in ("family", "policy", "count", "allocation_sha256", "cutoff", "rank"):
        with pytest.raises(ValueError):
            restore_gate("heat", record | {k: 0}, **ARTIFACTS)
    for invalid in (
        samples | {ids[1]: (float("inf"), 0.01)},
        samples | {"unknown": (0.001, 0.001)},
        {k: v for k, v in samples.items() if k != ids[3]},
    ):
        with pytest.raises(ValueError):
            fit_trajectory("heat", invalid, **ARTIFACTS)
    unsafe = fit_trajectory("heat", {k: (0.001, 0.1) for k in ids}, **ARTIFACTS)
    assert not restore_gate("heat", unsafe, **ARTIFACTS).allows(0.0, supported=True)
    assert unsafe["accepted"] == 0


def test_bounded_suffix_retries() -> None:
    gate = TrajectoryGate("heat", 0.01)
    trace = Trace("heat", "hybrid")
    policy = Suffix(trace, gate, True)
    assert policy.reliable(0.005)
    assert policy.reject(7, "Bad proposal")
    assert policy.mode == "correction"
    assert policy.reject(9, "Lost block")
    assert policy.mode == "fallback"
    assert not policy.reject(9, "Global failure")
    assert [a["action"] for a in trace.decisions] == ["CORRECT", "FALLBACK"]
    assert [a["restart_from"] for a in trace.decisions] == [6, 8]
    assert not Suffix(Trace("heat", "no_gate"), gate, True).reliable(0.0)
    assert not Suffix(Trace("heat", "hybrid"), gate, False).reliable(0.0)
    with pytest.raises(ValueError):
        Suffix(trace, TrajectoryGate("transport", 0.01), True)
    with pytest.raises(ValueError):
        TrajectoryGate("heat", 0.06)
