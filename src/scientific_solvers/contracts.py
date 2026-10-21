"""Small interchange mappings; legacy Poisson dataclasses stay unchanged."""

import math
from typing import Literal, TypedDict

from scientific_solvers.poisson import BOUNDARY_TOLERANCE, SolveReport, ValidationReport

type Action = Literal["ACCEPT", "ADAPT", "CORRECT", "FALLBACK"]
type ExecutionStatus = Literal["SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"]
type ValidationStatus = Literal["PASS", "FAIL", "UNVERIFIED"]
type JSONValue = (
    None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
)


class Execution(TypedDict):
    status: ExecutionStatus
    producer_id: str
    elapsed_seconds: float
    timing_scope: str
    message: str
    details: dict[str, JSONValue]


class Assessment(TypedDict):
    status: ValidationStatus
    scope: str
    metric: str
    value: float | None
    threshold: float
    reference_id: str | None
    reference_l2_norm: float | None
    absolute_l2_error: float | None
    quadrature_degree: int
    reference_norm_floor: float
    reason: str


def finite_number(value: object) -> bool:
    """Reject booleans, non-numbers and float-overflowing numeric quantities."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)  # type: ignore[arg-type]
    except OverflowError:
        return False


def execution_from_report(report: SolveReport, *, timing_scope: str) -> Execution:
    """Project a report with explicit timing scope; never infer generation timing."""
    if not isinstance(timing_scope, str) or not timing_scope:
        raise ValueError("An explicit nonempty timing scope is required.")
    return {
        "status": report.status,
        "producer_id": "fenicsx-poisson",
        "elapsed_seconds": report.elapsed_seconds,
        "timing_scope": timing_scope,
        "message": report.message,
        "details": {
            "ksp_reason": report.ksp_reason,
            "iterations": report.iterations,
            "options_prefix": report.options_prefix,
            "ksp_type": report.ksp_type,
            "pc_type": report.pc_type,
            "relative_tolerance": report.relative_tolerance,
            "absolute_tolerance": report.absolute_tolerance,
            "max_iterations": report.max_iterations,
        },
    }


def assessment_from_report(report: ValidationReport) -> Assessment:
    """Project legacy boundary-only PASS without rebranding it as L2 PASS."""
    return {
        "status": report.status,
        "scope": "legacy boundary criterion with reference measurement",
        "metric": "boundary_max_abs",
        "value": report.boundary_max_abs,
        "threshold": BOUNDARY_TOLERANCE,
        "reference_id": report.reference,
        "reference_l2_norm": report.reference_l2_norm,
        "absolute_l2_error": report.relative_l2_error * report.reference_l2_norm,
        "quadrature_degree": report.quadrature_degree,
        "reference_norm_floor": 1e-12,
        "reason": report.criterion,
    }
