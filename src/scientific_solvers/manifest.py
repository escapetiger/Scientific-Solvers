"""Strict version-1 run records with exclusive, non-crash-atomic publication."""

import json
import math
from pathlib import Path
from typing import NoReturn, cast

from scientific_solvers.contracts import JSONValue, finite_number


def _json_tree(value: object, ancestors: set[int]) -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number.")
        return
    if not isinstance(value, (dict, list)):
        raise ValueError(
            "Only JSON primitives, string-key objects and lists are supported."
        )
    if id(value) in ancestors:
        raise ValueError("Cyclic JSON data.")
    ancestors.add(id(value))
    try:
        if isinstance(value, dict):
            for key, child in value.items():
                if type(key) is not str:
                    raise ValueError("JSON object keys must be strings.")
                _json_tree(child, ancestors)
        else:
            for child in value:
                _json_tree(child, ancestors)
    finally:
        ancestors.remove(id(value))


def _object(value: object, keys: set[str] | None = None) -> dict[str, JSONValue]:
    if not isinstance(value, dict) or (keys is not None and set(value) != keys):
        raise ValueError("Object has missing or unexpected fields.")
    return cast(dict[str, JSONValue], value)


def _text(value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty string.")


def _nonnegative(value: object) -> None:
    if not finite_number(value) or cast(float, value) < 0:
        raise ValueError("Expected a finite nonnegative measurement.")


def validate_manifest(value: object) -> dict[str, JSONValue]:
    """Validate without coercion, mutation, I/O or automatic status selection."""
    _json_tree(value, set())
    data = _object(
        value,
        {
            "schema_version",
            "problem",
            "configuration",
            "source",
            "versions",
            "seed",
            "solution_artifact",
            "execution",
            "assessments",
            "actions",
        },
    )
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported schema_version; exact integer 1 required.")
    problem = _object(data["problem"])
    _text(problem.get("id"))
    _object(data["configuration"])
    source = _object(data["source"], {"revision", "dirty"})
    _text(source["revision"])
    if type(source["dirty"]) is not bool:
        raise ValueError("Source dirty flag must be boolean.")
    versions = _object(data["versions"])
    if not versions:
        raise ValueError("Relevant versions must be recorded.")
    for name, version in versions.items():
        _text(name)
        _text(version)
    seed = data["seed"]
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("Seed must be a nonnegative integer or null.")
    execution = _object(
        data["execution"],
        {
            "status",
            "producer_id",
            "elapsed_seconds",
            "timing_scope",
            "message",
            "details",
        },
    )
    if execution["status"] not in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"):
        raise ValueError("Unknown ExecutionStatus.")
    for key in ("producer_id", "timing_scope", "message"):
        _text(execution[key])
    _nonnegative(execution["elapsed_seconds"])
    _object(execution["details"])
    successful = execution["status"] == "SUCCESS"
    artifact = data["solution_artifact"]
    if successful:
        item = _object(artifact, {"id", "sha256"})
        _text(item["id"])
        digest = item["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Artifact SHA-256 must have 64 lowercase hex characters.")
    elif artifact is not None:
        raise ValueError(
            "Unsuccessful execution cannot have a final solution artifact."
        )
    assessments = data["assessments"]
    if not isinstance(assessments, list) or not assessments:
        raise ValueError(
            "Record at least one assessment, including UNVERIFIED if unknown."
        )
    for entry in assessments:
        report = _object(
            entry,
            {
                "status",
                "scope",
                "metric",
                "value",
                "threshold",
                "reference_id",
                "reference_l2_norm",
                "absolute_l2_error",
                "quadrature_degree",
                "reference_norm_floor",
                "reason",
            },
        )
        for key in ("scope", "metric", "reason"):
            _text(report[key])
        if report["metric"] not in ("relative_l2_error", "boundary_max_abs"):
            raise ValueError("Unsupported assessment metric.")
        if report["status"] not in ("PASS", "FAIL", "UNVERIFIED"):
            raise ValueError("Unknown ValidationStatus.")
        _nonnegative(report["threshold"])
        _nonnegative(report["reference_norm_floor"])
        if report["reference_norm_floor"] == 0:
            raise ValueError("Reference norm floor must be positive.")
        if type(report["quadrature_degree"]) is not int or report[
            "quadrature_degree"
        ] not in (8, 12):
            raise ValueError("Unsupported quadrature degree.")
        reference_id = report["reference_id"]
        if reference_id is not None:
            _text(reference_id)
        for key in ("value", "reference_l2_norm", "absolute_l2_error"):
            if report[key] is not None:
                _nonnegative(report[key])
        if reference_id is None and any(
            report[k] is not None for k in ("reference_l2_norm", "absolute_l2_error")
        ):
            raise ValueError("Unknown reference must not have fabricated measurements.")
        measured = report["value"]
        if report["status"] == "UNVERIFIED":
            if measured is not None:
                raise ValueError("UNVERIFIED metric must be absent.")
        else:
            if measured is None:
                raise ValueError("PASS/FAIL requires a measured value.")
            if report["metric"] == "relative_l2_error":
                norm = report["reference_l2_norm"]
                if (
                    reference_id is None
                    or norm is None
                    or cast(float, norm) <= cast(float, report["reference_norm_floor"])
                ):
                    raise ValueError(
                        "Relative-error PASS/FAIL requires a usable reference."
                    )
            passes = cast(float, measured) <= cast(float, report["threshold"])
            if passes != (report["status"] == "PASS"):
                raise ValueError("Assessment status contradicts its threshold.")
        if not successful and (
            report["status"] != "UNVERIFIED"
            or any(
                report[k] is not None
                for k in ("value", "reference_l2_norm", "absolute_l2_error")
            )
        ):
            raise ValueError("Failed execution cannot become validation success.")
    actions = data["actions"]
    if not isinstance(actions, list) or any(
        a not in ("ACCEPT", "ADAPT", "CORRECT", "FALLBACK") for a in actions
    ):
        raise ValueError("Unknown Action; FAIL is not an action.")
    if not successful and "ACCEPT" in actions:
        raise ValueError(
            "Unsuccessful execution cannot be accepted as a final solution."
        )
    return data


def write_manifest(path: Path, value: object) -> None:
    """Validate and serialize BEFORE exclusive creation; never overwrite.

    This is not crash-atomic publication. Interrupted I/O can leave a partial
    file; any write/close error propagates and must not be reported as success.
    Parent directories must already exist. No recovery/durability protocol is added.
    """
    text = (
        json.dumps(validate_manifest(value), allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def _reject_constant(token: str) -> NoReturn:
    raise ValueError(f"Nonstandard JSON number: {token}")


def _unique_object(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_manifest(path: Path) -> dict[str, JSONValue]:
    """Reject constants AND decoded overflow (e.g. 1e999), then check schema."""
    value: object = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )
    return validate_manifest(value)
