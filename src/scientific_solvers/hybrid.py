"""Small bounded control function: query-only evidence, never a reference oracle."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, cast

from scientific_solvers.contracts import Execution, finite_number
from scientific_solvers.p1 import validate_field
from scientific_solvers.poisson import Solution

type Producer = Callable[[], tuple[Solution | None, Execution]]
type Correction = Callable[[Solution], tuple[Solution | None, Execution]]
type Diagnostic = Callable[[Solution | None], dict[str, object]]


@dataclass(frozen=True)
class Criterion:
    threshold: float
    calibration_count: int
    target: float = 0.05
    version: str = "poisson-relative-algebraic-residual-v1"
    boundary_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.version != "poisson-relative-algebraic-residual-v1":
            raise ValueError("Unsupported criterion version")
        if not finite_number(self.threshold) or self.threshold < 1e-9:
            raise ValueError("Invalid calibrated threshold")
        if type(self.calibration_count) is not int or self.calibration_count < 1:
            raise ValueError("Calibration count must be positive")
        if self.target != 0.05 or self.boundary_tolerance != 1e-10:
            raise ValueError("This criterion preserves the declared pilot tolerances")


@dataclass(frozen=True)
class Budget:
    corrections: int = 1
    adaptations: int = 0
    seconds: float = 10.0

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or not 0 <= v <= 3
            for v in (self.corrections, self.adaptations)
        ):
            raise ValueError("At most three adaptation/correction attempts")
        if not finite_number(self.seconds) or not 0 < self.seconds <= 60:
            raise ValueError("Wall budget must be in (0,60]")


@dataclass
class Outcome:
    solution: Solution | None
    execution: Execution
    accepted: bool
    runtime_validation: Literal["PASS", "FAIL", "UNVERIFIED"]
    trace: list[dict[str, object]]
    elapsed_seconds: float
    reference_validation: str = "UNVERIFIED"


def calibrate(samples: list[tuple[str, float, float]]) -> Criterion:
    """Largest observed safe threshold with zero empirical calibration false accepts.

    Four calibration instances cannot certify a population risk bound. Criterion
    is valid only for the frozen model, mesh, diagnostic and problem scope bound
    externally in its hashed calibration record. Numerical floor is predeclared.
    """
    if not samples or len({s[0] for s in samples}) != len(samples):
        raise ValueError("Distinct designated calibration instances required")
    if any(
        not sid or not finite_number(r) or not finite_number(e) or min(r, e) < 0
        for sid, r, e in samples
    ):
        raise ValueError("Invalid calibration observations")
    candidates = [1e-9] + [r for _, r, e in samples if e <= 0.05 and r >= 1e-9]
    feasible = [
        t for t in candidates if not any(r <= t and e > 0.05 for _, r, e in samples)
    ]
    if not feasible:
        raise ValueError("Calibration contradicts the numerical residual floor")
    return Criterion(max(feasible), len(samples))


def run_hybrid(
    predict: Producer,
    diagnose: Diagnostic,
    correct: Correction,
    fallback: Producer,
    criterion: Criterion,
    *,
    budget: Budget = Budget(),
    adapt: Correction | None = None,
    cancel: Callable[[], bool] = lambda: False,
    direct_classical: bool = False,
) -> Outcome:
    """No references accepted. Providers must honor their own native budgets.

    Wall/cancellation checks are cooperative around providers, not preemption of
    a blocked native call. Use a separate process timeout for a hard wall cap.
    A successful field failing the runtime criterion remains SUCCESS/FAIL, not a
    false numerical failure; accepted fields still have unknown reference error.
    """
    if not finite_number(criterion.threshold) or criterion.threshold < 1e-9:
        raise ValueError("Invalid calibrated threshold")
    start = perf_counter()
    trace: list[dict[str, object]] = []

    def halted() -> Literal["TIMED_OUT", "CANCELLED"] | None:
        if cancel():
            return "CANCELLED"
        return "TIMED_OUT" if perf_counter() - start >= budget.seconds else None

    def finish(
        field: Solution | None,
        execution: Execution,
        accepted: bool,
        validation: Literal["PASS", "FAIL", "UNVERIFIED"],
    ) -> Outcome:
        return Outcome(
            field, execution, accepted, validation, trace, perf_counter() - start
        )

    def stopped(status: Literal["TIMED_OUT", "CANCELLED"]) -> Outcome:
        return finish(
            None,
            {
                "status": status,
                "producer_id": "hybrid-controller",
                "elapsed_seconds": perf_counter() - start,
                "timing_scope": "controller whole query",
                "message": status,
                "details": {},
            },
            False,
            "UNVERIFIED",
        )

    def attempt(
        action: str, producer: Producer
    ) -> tuple[Solution | None, Execution, bool]:
        stage = perf_counter()
        try:
            field, execution = producer()
            if execution["status"] not in (
                "SUCCESS",
                "FAILED",
                "TIMED_OUT",
                "CANCELLED",
            ):
                raise ValueError("Unknown provider execution status")
            if (
                not finite_number(execution["elapsed_seconds"])
                or execution["elapsed_seconds"] < 0
            ):
                raise ValueError("Invalid provider cost")
            if execution["status"] != "SUCCESS":
                field = None
            if field is None and execution["status"] == "SUCCESS":
                raise ValueError("Successful execution needs usable candidate")
            if field is not None:
                validate_field(field)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            field = None
            execution = {
                "status": "FAILED",
                "producer_id": "hybrid-provider",
                "elapsed_seconds": perf_counter() - stage,
                "timing_scope": "failed provider",
                "message": str(exc),
                "details": {},
            }
        evidence: dict[str, object] = {}
        valid = False
        if field is not None:
            try:
                evidence = diagnose(field)
            except ValueError, RuntimeError, ArithmeticError:
                evidence = {}
            residual = evidence.get("relative_residual")
            boundary = evidence.get("boundary")
            valid = finite_number(residual) and finite_number(boundary)
            if valid:
                valid = (
                    0 <= float(cast(float, residual)) <= criterion.threshold
                    and 0
                    <= float(cast(float, boundary))
                    <= criterion.boundary_tolerance
                )
            else:
                evidence = {
                    "relative_residual": None,
                    "boundary": None,
                    "invalid_diagnostic": "Missing or non-finite runtime measurements",
                }
        trace.append(
            {
                "action": action,
                "execution": execution,
                "indicator": evidence,
                "runtime_pass": valid,
                "seconds": perf_counter() - stage,
            }
        )
        return field, execution, valid

    status = halted()
    if status:
        return stopped(status)
    field, execution, ok = attempt(
        "DIRECT_CLASSICAL" if direct_classical else "PREDICT",
        fallback if direct_classical else predict,
    )
    if execution["status"] == "CANCELLED":
        return stopped("CANCELLED")
    status = halted()
    if status:
        return stopped(status)
    if not direct_classical:
        for action, provider, limit in [
            ("ADAPT", adapt, budget.adaptations),
            ("CORRECT", correct, budget.corrections),
        ]:
            for _ in range(limit):
                if ok or field is None or provider is None:
                    break
                previous = field
                field, execution, ok = attempt(action, lambda: provider(previous))
                if execution["status"] == "CANCELLED":
                    return stopped("CANCELLED")
                status = halted()
                if status:
                    return stopped(status)
        if not ok:
            field, execution, ok = attempt("FALLBACK", fallback)
            status = halted()
            if status:
                return stopped(status)
    if ok:
        trace.append(
            {"action": "ACCEPT", "scope": "runtime calibrated residual/boundary only"}
        )
    return finish(
        field,
        execution,
        ok,
        "PASS" if ok else ("FAIL" if field is not None else "UNVERIFIED"),
    )
