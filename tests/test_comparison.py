"""Controlled clocks and synthetic error fixtures for paired comparisons."""

from collections.abc import Callable

import pytest

from scientific_solvers.comparison import StageTimer, run_paired, summarize
from scientific_solvers.contracts import Execution, ExecutionStatus

pytestmark = pytest.mark.core


def report(status: ExecutionStatus = "SUCCESS") -> Execution:
    return {
        "status": status,
        "producer_id": "fixture",
        "elapsed_seconds": 99.0,
        "timing_scope": "deliberately different internal timer",
        "message": "synthetic",
        "details": {},
    }


def test_paired_ledger_with_asynchronous_work_and_failures() -> None:
    now = 0.0
    pending = 0.0

    def flush(route: str) -> None:
        nonlocal pending, now
        now += pending
        pending = 0.0

    def score(case: str, value: float) -> float | None:
        nonlocal now
        now += 1000  # Offline work is outside query timing.
        return abs(value - 1.0) if case == "a" else None

    def classical(query: int, timer: StageTimer) -> tuple[float, Execution]:
        nonlocal now
        now += 1
        with timer.stage("assembly"):
            now += 2
        with timer.stage("solve"):
            now += 3
        return 1.0, report()

    def neural(query: int, timer: StageTimer) -> tuple[float, Execution]:
        nonlocal pending
        with timer.stage("inference"):
            pending = 2.0
        if query == 2:
            with timer.stage("retry"):
                pending = 4.0
                raise TimeoutError("deadline")
        pending = 1.0
        return 1.5, report()

    def memory(route: str) -> Callable[[], int]:
        return lambda: 10 if route == "classical" else 20

    cases = {"a": 1, "b": 2}
    rows = run_paired(
        cases,
        {"classical": classical, "neural": neural},
        score=score,
        tolerance=0.05,
        repeats=2,
        synchronize=flush,
        memory_probe=memory,
        clock=lambda: now,
    )
    assert len(rows) == 8
    assert [t.route for t in rows if t.position == 0] == [
        "classical",
        "neural",
        "neural",
        "classical",
    ]
    assert rows[0].stages == (("assembly", 2.0), ("solve", 3.0))
    assert rows[1].stages == (("inference", 2.0),)
    assert rows[1].wall_seconds == 3.0 and rows[1].relative_error == 0.5
    assert rows[4].execution == "TIMED_OUT" and rows[4].relative_error is None
    assert rows[4].stages == (("inference", 2.0), ("retry", 4.0))
    assert rows[5].execution == "SUCCESS" and rows[5].validation == "UNVERIFIED"

    tuning = {"classical": 7.0, "neural": 0.0}
    table = summarize(rows, cases=set(cases), repeats=2, tuning_seconds=tuning)
    assert table["classical"]["wall_seconds"] == 24
    assert table["classical"]["including_tuning_seconds"] == 31
    assert table["classical"]["passed"] == 2
    assert table["neural"]["wall_seconds"] == 18
    assert table["neural"]["peak_bytes"] == 20
    assert table["neural"]["unsuccessful"] == table["neural"]["failed_accuracy"] == 2
    assert table["neural"]["p95_seconds"] == 6.0
    assert table["neural"]["cases"] == 2 and table["neural"]["attempts"] == 4
    for corrupted in (rows[:-1], rows[:-2], rows + [rows[0]]):
        with pytest.raises(ValueError, match="Unpaired"):
            summarize(corrupted, cases=set(cases), repeats=2, tuning_seconds=tuning)
    with pytest.raises(ValueError, match="tuning"):
        summarize(rows, cases=set(cases), repeats=2, tuning_seconds={"neural": 0.0})


def test_stage_overlap_cancellation_and_unmeasured_memory() -> None:
    def cancelled(query: int, timer: StageTimer) -> tuple[None, Execution]:
        return None, report("CANCELLED")

    def overlapping(query: int, timer: StageTimer) -> tuple[float, Execution]:
        with timer.stage("outer"), timer.stage("inner"):
            raise AssertionError("Overlapping timers should not execute")

    def forbidden(case: str, value: float) -> float:
        raise AssertionError("Cannot score failed or cancelled executions")

    trials = run_paired(
        {"a": 0},
        {"cancel": cancelled, "nested": overlapping},
        score=forbidden,
        tolerance=0.0,
        repeats=1,
        synchronize=lambda route: None,
    )
    assert [row.execution for row in trials] == ["CANCELLED", "FAILED"]
    assert "overlap" in trials[1].message
    assert all(row.peak_bytes is None and row.relative_error is None for row in trials)
