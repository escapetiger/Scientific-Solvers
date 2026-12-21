"""Explicit offline evaluation. These observations never change a solver's output."""

from dataclasses import dataclass
from math import isfinite
from typing import Any

from ._checks import number
from .basics import has_reference
from .catalog import BASIC_EQUATIONS
from .comparison import MatchedFields, compare_analytic, matches_preset, result_series
from .discretizations import methods_for
from .mesh import Indices
from .problems import Problem
from .solution import Solution

type Record = dict[str, Any]
type Metrics = dict[str, dict[str, float | None]]


def case_kind(p: Problem, sample: int | None) -> str:
    """A generated initial state is never a published trajectory."""
    if p.family in BASIC_EQUATIONS:
        return "analytic" if has_reference(p) else "basic"
    if not p.preset:
        return "generated"
    if not matches_preset(p) or p.end != Problem.from_filename(p.preset).end:
        return "modified_file" if sample is not None else "modified"
    return "file" if sample is not None else "preset_generated"


@dataclass(frozen=True, slots=True)
class Protocol:
    """One final-frame spatial L² protocol shared by all participants.

    The CG control is a common numerical baseline. Its discrepancy is
    agreement with that scheme, never evidence of absolute accuracy.
    """

    reference: str
    metric: str = "relative_l2"
    component: str | None = None
    limit: float | None = None

    def __post_init__(self) -> None:
        if self.reference not in ("cg", "analytic", "none"):
            raise ValueError(
                "Select an analytic solution, a CG control or no reference."
            )
        if self.metric not in ("relative_l2", "l2"):
            raise ValueError("Choose relative L2 or absolute L2.")
        if self.component is not None and (
            type(self.component) is not str or not self.component
        ):
            raise ValueError("Select a physical field.")
        if self.limit is not None:
            object.__setattr__(self, "limit", number(self.limit, "evaluation limit"))
            if self.limit < 0 or self.reference == "none":
                raise ValueError("Use a nonnegative target with a reference.")

    @classmethod
    def from_dict(cls, p: Problem, raw: Record) -> "Protocol":
        if not isinstance(raw, dict) or not raw.keys() <= {
            "reference",
            "metric",
            "component",
            "limit",
        }:
            raise ValueError("Check the benchmark protocol settings.")
        default = (
            "analytic"
            if has_reference(p)
            else "cg"
            if "cg" in methods_for(p.family)
            else "none"
        )
        return cls(
            raw.get("reference", default),
            raw.get("metric", "relative_l2"),
            raw.get("component"),
            raw.get("limit"),
        ).check(p)

    def check(self, p: Problem) -> "Protocol":
        if self.component is not None and self.component not in p.equation.fields:
            raise ValueError("Choose a physical field of the benchmark.")
        if self.reference == "analytic" and not has_reference(p):
            raise ValueError(
                "Choose an equation and profile with an analytic solution."
            )
        if self.reference == "cg" and "cg" not in methods_for(p.family):
            raise ValueError("The CG control is unavailable for this problem.")
        return self

    def to_dict(self) -> Record:
        return {
            "reference": self.reference,
            "metric": self.metric,
            **({"component": self.component} if self.component is not None else {}),
            **({"limit": self.limit} if self.limit is not None else {}),
        }

    def summarize(self, fields: Metrics | None) -> Record:
        """Score the selected field or the worst of all fields, never a subset by availability."""
        if not fields or self.reference == "none":
            return {
                "value": None,
                "within": None,
                "fields": {},
                "reason": "no_reference",
            }
        values: Record = {}
        clean: Metrics = {}
        for key, row in fields.items():
            clean[key] = {
                k: v if v is not None and isfinite(v) else None for k, v in row.items()
            }
            norm = clean[key].get("reference_l2")
            if norm is None or norm <= 1e-12:
                clean[key]["relative_l2"] = None
            if self.component in (None, key):
                values[key] = clean[key].get(self.metric)
        if not values or None in values.values():
            return {
                "value": None,
                "within": None,
                "fields": clean,
                "reason": "unavailable",
            }
        worst = max(values, key=lambda key: values[key])
        value = values[worst]
        return {
            "value": value,
            "field": worst,
            "within": None if self.limit is None else value <= self.limit,
            "fields": clean,
        }

    def evaluate(
        self,
        result: Solution,
        *,
        control: Solution | None = None,
        elements: Indices | None = None,
    ) -> Record:
        """Evaluate already solved fields. Never fit weights or consume hidden labels."""
        self.check(result.problem)
        if self.reference == "analytic":
            return self.summarize(compare_analytic(result))
        if self.reference == "none":
            return self.summarize(None)
        if (
            control is None
            or control.method != "cg"
            or result_series(control) != "cg"
            or control.diagnostics.get("degree", 1) != 1
        ):
            raise ValueError("Use the common P1 CG control for this case.")
        matched = MatchedFields(
            (result, control),
            elements=elements if result.method == "noem" else None,
            names=(result_series(result), "cg_control"),
        )
        name, base = matched.names
        metrics: Metrics = {}
        for field in result.fields:
            norms, gaps = matched.metrics(field, -1)
            scale = norms[base]
            gap = gaps[name][base]
            metrics[field] = {
                "l2": gap,
                "reference_l2": scale,
                "relative_l2": gap / scale if scale > 1e-12 else None,
            }
        return self.summarize(metrics)
