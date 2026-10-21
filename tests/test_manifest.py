"""Strict JSON records and no-overwrite publication, requiring no native stack."""

import json
import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TextIO

import pytest

from scientific_solvers.manifest import read_manifest, validate_manifest, write_manifest

pytestmark = pytest.mark.core


def record() -> dict[str, object]:
    return {
        "schema_version": 1,
        "problem": {"id": "manufactured-unit-square-poisson"},
        "configuration": {"cells_per_axis": 8},
        "source": {"revision": "test-fixture", "dirty": True},
        "versions": {"python": "3.14.8"},
        "seed": None,
        "solution_artifact": {"id": "field-fixture", "sha256": "a" * 64},
        "execution": {
            "status": "SUCCESS",
            "producer_id": "fixture",
            "elapsed_seconds": 0.0,
            "timing_scope": "fixture",
            "message": "generated",
            "details": {},
        },
        "assessments": [
            {
                "status": "UNVERIFIED",
                "scope": "offline continuous-reference L2",
                "metric": "relative_l2_error",
                "value": None,
                "threshold": 0.01,
                "reference_id": None,
                "reference_l2_norm": None,
                "absolute_l2_error": None,
                "quadrature_degree": 8,
                "reference_norm_floor": 1e-12,
                "reason": "Reference unavailable",
            }
        ],
        "actions": [],
    }


def test_round_trip_and_existing_path_refusal(tmp_path: Path) -> None:
    value = record()
    output = tmp_path / "run.json"
    write_manifest(output, value)
    assert read_manifest(output) == value
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        write_manifest(output, value)
    assert output.read_bytes() == original


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_reject_nonfinite_before_creating_output(tmp_path: Path, number: float) -> None:
    value = record()
    value["configuration"] = {"nested": [{"bad": number}]}
    output = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        write_manifest(output, value)
    assert not output.exists()


@pytest.mark.parametrize("version", [True, 1.0, 2, "1"])
def test_unsupported_versions(version: object) -> None:
    value = record()
    value["schema_version"] = version
    with pytest.raises(ValueError):
        validate_manifest(value)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_nonfinite_and_overflowed_json_numbers(tmp_path: Path, token: str) -> None:
    output = tmp_path / "bad.json"
    text = json.dumps(record()).replace(
        '"cells_per_axis": 8', '"cells_per_axis": ' + token
    )
    output.write_text(text)
    with pytest.raises(ValueError):
        read_manifest(output)


@pytest.mark.parametrize("status", ["FAILED", "TIMED_OUT", "CANCELLED"])
def test_failed_execution_cannot_have_field_or_pass_or_accept(status: str) -> None:
    value = record()
    execution = value["execution"]
    assert isinstance(execution, dict)
    execution["status"] = status
    with pytest.raises(ValueError):
        validate_manifest(value)
    value["solution_artifact"] = None
    validate_manifest(value)
    value["actions"] = ["ACCEPT"]
    with pytest.raises(ValueError):
        validate_manifest(value)
    value["actions"] = []
    assessments = value["assessments"]
    assert isinstance(assessments, list)
    assessments[0]["status"] = "PASS"
    assessments[0]["value"] = 0.0
    with pytest.raises(ValueError):
        validate_manifest(value)


@pytest.mark.parametrize(
    "status,value", [("PASS", 0.001), ("FAIL", 0.1), ("UNVERIFIED", None)]
)
def test_successful_execution_with_independent_assessment(
    status: str, value: float | None
) -> None:
    data = record()
    assessments = data["assessments"]
    assert isinstance(assessments, list)
    assessment = assessments[0]
    assessment.update(status=status, value=value)
    if value is not None:
        assessment.update(
            reference_id="test-reference",
            reference_l2_norm=0.5,
            absolute_l2_error=value * 0.5,
        )
    # Runtime ACCEPT need not imply offline accuracy PASS.
    data["actions"] = ["ACCEPT"]
    validate_manifest(data)


def test_schema_and_status_conflicts() -> None:
    value = record()
    value["extra"] = 0
    with pytest.raises(ValueError):
        validate_manifest(value)
    value = record()
    value["actions"] = ["FAIL"]
    with pytest.raises(ValueError):
        validate_manifest(value)
    value = record()
    value["execution"] = {"status": "PASS"}
    with pytest.raises(ValueError):
        validate_manifest(value)


def test_competing_exclusive_creators(tmp_path: Path) -> None:
    output = tmp_path / "run.json"

    def attempt(_: int) -> bool:
        try:
            write_manifest(output, deepcopy(record()))
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(attempt, range(2))) == [False, True]
    assert read_manifest(output) == record()


@pytest.mark.parametrize(
    "execution_status", ["SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"]
)
@pytest.mark.parametrize("validation_status", ["PASS", "FAIL", "UNVERIFIED"])
def test_full_execution_validation_matrix(
    execution_status: str, validation_status: str
) -> None:
    data = record()
    execution = data["execution"]
    reports = data["assessments"]
    assert isinstance(execution, dict) and isinstance(reports, list)
    execution["status"] = execution_status
    if execution_status != "SUCCESS":
        data["solution_artifact"] = None
    reports[0]["status"] = validation_status
    if validation_status != "UNVERIFIED":
        measured = 0.001 if validation_status == "PASS" else 0.1
        reports[0].update(
            value=measured,
            reference_id="fixture-reference",
            reference_l2_norm=0.5,
            absolute_l2_error=measured * 0.5,
        )
    if execution_status == "SUCCESS" or validation_status == "UNVERIFIED":
        validate_manifest(data)
    else:
        with pytest.raises(ValueError):
            validate_manifest(data)


def test_interrupted_write_is_not_success_or_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "interrupted.json"
    original_open = Path.open

    @contextmanager
    def interrupted(path: Path, mode: str, *, encoding: str) -> Iterator[TextIO]:
        assert mode == "x"
        with original_open(path, "x", encoding=encoding) as stream:
            write = stream.write

            def partial(text: str) -> int:
                write(text[:10])
                raise OSError("simulated interrupted I/O")

            monkeypatch.setattr(stream, "write", partial)
            yield stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            write_manifest(output, record())
    assert output.exists()
    with pytest.raises(ValueError):
        read_manifest(output)


def test_duplicate_keys_and_incomplete_records(tmp_path: Path) -> None:
    output = tmp_path / "duplicate.json"
    output.write_text('{"schema_version":1,' + json.dumps(record())[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(output)
    data = record()
    del data["source"]
    with pytest.raises(ValueError):
        validate_manifest(data)
