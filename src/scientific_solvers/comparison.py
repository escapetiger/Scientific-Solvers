"""Paired development measurements with disjoint stage and whole-query clocks."""

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from statistics import median
from time import perf_counter

from scientific_solvers.contracts import (
    Execution,
    ExecutionStatus,
    ValidationStatus,
    finite_number,
)


@dataclass(frozen=True)
class Trial:
    case: str
    route: str
    repeat: int
    position: int
    execution: ExecutionStatus
    validation: ValidationStatus
    relative_error: float | None
    wall_seconds: float
    stages: tuple[tuple[str, float], ...]
    peak_bytes: int | None
    message: str


class StageTimer:
    """Time disjoint provider stages, synchronizing pending work at their ends."""

    def __init__(self, clock: Callable[[], float], sync: Callable[[], None]) -> None:
        self._clock = clock
        self._sync = sync
        self._active = False
        self.seconds: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if not name or self._active:
            raise ValueError("Stages must be named and cannot overlap")
        self._sync()
        start = self._clock()
        self._active = True
        try:
            yield
        finally:
            self._active = False
            self._sync()
            duration = self._clock() - start
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("Invalid stage duration")
            self.seconds[name] = self.seconds.get(name, 0.0) + duration


def run_paired[Q, T](
    cases: Mapping[str, Q],
    routes: Mapping[str, Callable[[Q, StageTimer], tuple[T | None, Execution]]],
    *,
    score: Callable[[str, T], float | None],
    tolerance: float,
    repeats: int,
    synchronize: Callable[[str], None],
    memory_probe: Callable[[str], Callable[[], int]] | None = None,
    clock: Callable[[], float] = perf_counter,
) -> list[Trial]:
    """Run every route on each read-only query, rotating the first route.

    Pass an explicit no-op synchronizer for synchronous CPU routes. A memory
    probe starts a fresh measurement per route call and returns a peak-byte
    reader. A missing probe or reference leaves that measurement absent.
    The score receives the case ID and successful candidate after the clock
    stops. The route never receives the scoring callback or hidden label.
    """
    if not cases or len(routes) < 2 or not all((*cases, *routes)):
        raise ValueError("Need named cases and at least two named routes")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("Positive repeat count required")
    if not finite_number(tolerance) or tolerance < 0:
        raise ValueError("Invalid error tolerance")
    trials = []
    names = list(routes)
    for k, (case, query) in enumerate(cases.items()):
        for repeat in range(repeats):
            offset = (k + repeat) % len(names)
            for position, name in enumerate(names[offset:] + names[:offset]):
                timer = StageTimer(clock, partial(synchronize, name))
                synchronize(name)
                peak = memory_probe(name) if memory_probe else None
                start = clock()
                try:
                    candidate, execution = routes[name](query, timer)
                    status = execution["status"]
                    message = execution["message"]
                except (TimeoutError, RuntimeError, ArithmeticError, ValueError) as exc:
                    candidate = None
                    status = "TIMED_OUT" if isinstance(exc, TimeoutError) else "FAILED"
                    message = f"{type(exc).__name__}: {exc}"
                synchronize(name)
                wall = clock() - start
                memory = peak() if peak else None
                if memory is not None and (type(memory) is not int or memory < 0):
                    raise ValueError("Invalid peak byte count")
                if not math.isfinite(wall) or wall < math.fsum(timer.seconds.values()):
                    raise ValueError("Invalid whole-query time or overlapping stages")
                if status not in ("SUCCESS", "FAILED", "CANCELLED", "TIMED_OUT"):
                    raise ValueError("Unknown provider status")
                if (candidate is not None) != (status == "SUCCESS"):
                    raise ValueError("Candidate and execution status disagree")
                error = score(case, candidate) if candidate is not None else None
                validation: ValidationStatus = "UNVERIFIED"
                if error is not None:
                    if not finite_number(error) or error < 0:
                        raise ValueError("Invalid offline error")
                    validation = "PASS" if error <= tolerance else "FAIL"
                trials.append(
                    Trial(
                        case,
                        name,
                        repeat,
                        position,
                        status,
                        validation,
                        error,
                        wall,
                        tuple(timer.seconds.items()),
                        memory,
                        message,
                    )
                )
    return trials


def summarize(
    trials: list[Trial],
    *,
    cases: set[str],
    repeats: int,
    tuning_seconds: Mapping[str, float],
) -> dict[str, dict[str, int | float | None]]:
    """Aggregate paired trials, charging each route's tuning cost once.

    Retry stages are included in wall time. Failed and cancelled attempts are
    retained. Repetitions are timing samples, not independent problem instances.
    """
    if not trials or {t.route for t in trials} != tuning_seconds.keys():
        raise ValueError("Record tuning time for every route")
    if not cases or type(repeats) is not int or repeats <= 0:
        raise ValueError("Missing or invalid planned workload")
    pairs = {(case, repeat) for case in cases for repeat in range(repeats)}
    results: dict[str, dict[str, int | float | None]] = {}
    for route in sorted(tuning_seconds):
        tuning = tuning_seconds[route]
        if not finite_number(tuning) or tuning < 0:
            raise ValueError("Invalid tuning cost")
        rows = [t for t in trials if t.route == route]
        if len(rows) != len(pairs) or {(t.case, t.repeat) for t in rows} != pairs:
            raise ValueError("Unpaired cases or duplicate attempts")
        times = sorted(t.wall_seconds for t in rows)
        peaks = [t.peak_bytes for t in rows if t.peak_bytes is not None]
        errors = [t.relative_error for t in rows if t.relative_error is not None]
        results[route] = {
            "cases": len({t.case for t in rows}),
            "attempts": len(rows),
            "unsuccessful": sum(t.execution != "SUCCESS" for t in rows),
            "passed": sum(t.validation == "PASS" for t in rows),
            "failed_accuracy": sum(t.validation == "FAIL" for t in rows),
            "unverified": sum(t.validation == "UNVERIFIED" for t in rows),
            "median_error": median(errors) if errors else None,
            "median_seconds": median(times),
            "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
            "wall_seconds": math.fsum(times),
            "peak_bytes": max(peaks) if len(peaks) == len(rows) else None,
            "tuning_seconds": tuning,
            "including_tuning_seconds": math.fsum(times) + tuning,
        }
    return results
