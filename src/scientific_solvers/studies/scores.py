"""Summaries for a matched comparison. Count missing and failed runs explicitly."""

import csv
from io import StringIO
from statistics import fmean

from ..benchmarks import case_kind
from ..catalog import GATES, participant_method
from ..discretizations import series_method
from .specification import Record, Study


def evaluation(study: Study, request: Record) -> Record:
    if study.benchmark is None:
        return {}
    variation = request.get("sweep", {}).get("parameter")
    return {
        "benchmark": study.benchmark.to_dict(),
        "baselines": {},
        "case_details": [
            {
                "kind": case_kind(p, study.at_level(i).sample),
                "preset": p.preset,
                "seed": p.seed,
                "sample": study.at_level(i).sample,
                "end": p.end,
                **(
                    {"parameter": variation, "value": p.parameters[variation]}
                    if variation
                    else {}
                ),
            }
            for i, p in enumerate(study.cases)
        ],
    }


def _matched_cases(state: Record) -> set[int]:
    """Equal score counts can still represent disjoint subsets of cases."""
    scored = {
        (r["case"], r["method"])
        for r in state["results"]
        if r.get("score", {}).get("value") is not None
    }
    return {
        i
        for i in range(state["total"])
        if all((i, method) in scored for method in state["methods"])
    }


def _statistics(scores: list[Record], target: bool) -> Record:
    return {
        "mean": fmean(s["value"] for s in scores) if scores else None,
        "worst": max((s["value"] for s in scores), default=None),
        "within": sum(s["within"] is True for s in scores) if target else None,
    }


def totals(state: Record) -> Record:
    """Never let a missing observation silently improve a score."""
    summary = {}
    matched = _matched_cases(state)
    target = "limit" in state["benchmark"]
    for method in state["methods"]:
        rows = [row for row in state["results"] if row["method"] == method]
        scores = [
            row["score"]
            for row in rows
            if row.get("score", {}).get("value") is not None
        ]
        failed = sum(1 for row in state["failures"] if row["method"] == method)
        common = [r for r in rows if r["case"] in matched]
        summary[method] = {
            "attempts": state["total"],
            "completed": len(rows),
            "failed": failed,
            "scored": len(scores),
            "seconds": sum(row["seconds"] for row in rows),
            **_statistics(scores, target),
            "matched": {
                "count": len(common),
                "seconds": sum(row["seconds"] for row in common),
                **_statistics([row["score"] for row in common], target),
            },
        }
        if participant_method(method) in GATES:
            traces = [row["diagnostics"] for row in rows]
            summary[method]["routing"] = {
                "operator": sum(d["route_action"] == "predict" for d in traces),
                "scheme": sum(d["route_action"] == "scheme" for d in traces),
                "prediction_failures": sum(
                    d["route_reason"] == "prediction_failed" for d in traces
                ),
                "undefined": sum(
                    d["route_reason"] == "undefined_ratio" for d in traces
                ),
            }
    return summary


def scores_csv(state: Record) -> str:
    """One output row per participant, case and measured field."""
    if "benchmark" not in state:
        raise ValueError("Select a benchmark run to export scores.")
    results = {(r["case"], r["method"]): r for r in state["results"]}
    failed = {(r["case"], r["method"]) for r in state["failures"]}
    matched = _matched_cases(state)
    stream = StringIO()
    write = csv.writer(stream).writerow
    write(
        (
            "case",
            "family",
            "kind",
            "seed",
            "sample",
            "parameter",
            "parameter_value",
            "end",
            "participant",
            "status",
            "seconds",
            "returned",
            "decision",
            "operator_sha256",
            "route_limit",
            "route_score",
            "reference",
            "metric",
            "selected_field",
            "score",
            "target",
            "within",
            "field",
            "l2",
            "relative_l2",
            "reference_l2",
            "missing",
            "preset",
            "input_sha256",
            "degree",
            "route_action",
            "route_scheme",
            "route_degree",
            "route_field",
            "route_predict_seconds",
            "route_scheme_seconds",
            "route_check_seconds",
            "shared_control_seconds",
            "matched",
        )
    )
    protocol = state["benchmark"]
    family = state.get("family") or state["request"]["problem"]["family"]
    for index, case in enumerate(state["case_details"]):
        for name in state["methods"]:
            key = index, name
            entry = results.get(key, {})
            status = (
                "completed" if entry else "failed" if key in failed else "unfinished"
            )
            score = entry.get("score", {})
            trace = entry.get("diagnostics", {})
            metrics = score.get("fields") or {"": {}}
            for component, values in metrics.items():
                write(
                    (
                        index + 1,
                        family,
                        case["kind"],
                        case["seed"],
                        case["sample"],
                        case.get("parameter"),
                        case.get("value"),
                        case["end"],
                        name,
                        status,
                        entry.get("seconds"),
                        trace.get(
                            "route_method",
                            series_method(participant_method(name))[0] if entry else "",
                        ),
                        trace.get("route_reason"),
                        trace.get("route_operator", trace.get("operator")),
                        trace.get("route_limit"),
                        trace.get("route_score"),
                        protocol["reference"],
                        protocol["metric"],
                        protocol.get("component", "worst"),
                        score.get("value"),
                        protocol.get("limit"),
                        score.get("within"),
                        component,
                        values.get("l2"),
                        values.get("relative_l2"),
                        values.get("reference_l2"),
                        score.get("reason", "" if score else "unscored"),
                        case.get("preset"),
                        trace.get("input_sha256"),
                        trace.get("degree"),
                        trace.get("route_action"),
                        trace.get("route_scheme"),
                        trace.get("route_degree"),
                        trace.get("route_field"),
                        trace.get("route_predict_seconds"),
                        trace.get("route_scheme_seconds"),
                        trace.get("route_check_seconds"),
                        state["baselines"].get(str(index), {}).get("seconds"),
                        index in matched,
                    )
                )
    return stream.getvalue()
