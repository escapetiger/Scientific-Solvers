"""Bounded CPU work traces for the four comparison routes and ablations."""

from collections.abc import Callable
from time import perf_counter
from typing import Literal, cast

from scientific_solvers import dataset as ds
from scientific_solvers.comparison import StageTimer
from scientific_solvers.contracts import (
    Action,
    Execution,
    ExecutionStatus,
    JSONValue,
    ValidationStatus,
    finite_number,
)

METHODS = ("classical", "neural", "corrected", "hybrid")
VARIANTS = (
    "no_partition",
    "no_gate",
    "no_correction",
    "cold_correction",
    "no_fallback",
)


def physical(family: str, p: dict[str, float]) -> dict[str, float]:
    """Copy the physical query. Shift detection uses only its supplied inputs."""
    params = ds.parameters({"benchmark": family, "parameters": p})
    if min(params["A"], params["L"]) <= 0 or (
        params["c"] == 0 if family == "transport" else params["kappa"] <= 0
    ):
        raise ValueError("Invalid physical scales")
    return params


def in_domain(family: str, p: dict[str, float]) -> bool:
    """Membership of the calibration support, independent of any role or label."""
    if p["L"] != 1 or not 0.5 <= p["A"] <= 1.5 or abs(p["beta"]) > 0.25:
        return False
    if family == "transport":
        return p["gamma"] == 0 and 0 <= p["phase"] < 1 and 0.5 <= abs(p["c"]) <= 1.25
    low, high = (0.5, 2.0) if family == "poisson" else (0.01, 0.1)
    return p["b"] == 0 and low <= p["kappa"] <= high


class InterruptedQuery(Exception):
    """Cooperative stop at a provider boundary."""

    def __init__(self, status: Literal["TIMED_OUT", "CANCELLED"]) -> None:
        super().__init__(status)
        self.status = status


class Trace:
    """One synchronous query. All top-level stages are exclusive wall intervals."""

    def __init__(
        self,
        family: str,
        method: str,
        *,
        seconds: float = 30.0,
        cancel: Callable[[], bool] = lambda: False,
    ) -> None:
        self.start = perf_counter()
        if family not in ds.BENCHMARKS or method not in METHODS + VARIANTS:
            raise ValueError("Unknown family or route")
        if not finite_number(seconds) or not 0 < seconds <= 60:
            raise ValueError("Query limit must be in (0,60]")
        self.family = family
        self.method = method
        self.limit = seconds
        self.cancel = cancel
        self.stages = StageTimer(perf_counter, lambda: None)
        self.decisions: list[ds.Record] = []
        self.evidence: ds.Record = {}
        self.validation: ValidationStatus = "UNVERIFIED"

    def check(self) -> None:
        if self.cancel():
            raise InterruptedQuery("CANCELLED")
        if perf_counter() - self.start >= self.limit:
            raise InterruptedQuery("TIMED_OUT")

    def decide(self, action: Action, reason: str, **facts: object) -> None:
        self.decisions.append({"action": action, "reason": reason, **facts})

    def finish(self, status: ExecutionStatus, message: str) -> Execution:
        elapsed = perf_counter() - self.start
        details: ds.Record = {
            "method": self.method,
            "seconds_limit": self.limit,
            "stages": self.stages.seconds,
            "other_seconds": elapsed - sum(self.stages.seconds.values()),
            "actions": self.decisions,
            "runtime_validation": self.validation,
            "reference_validation": "UNVERIFIED",
            "evidence": self.evidence,
        }
        return {
            "status": status,
            "producer_id": f"{self.family}-{self.method}",
            "elapsed_seconds": elapsed,
            "timing_scope": "synchronous CPU query after provider load through detached field and native teardown",
            "message": message,
            "details": cast(dict[str, JSONValue], details),
        }
