"""Core-only policy tests: synthetic fields are not numerical evidence."""

import hashlib
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from time import sleep

import pytest

from scientific_solvers.contracts import Execution
from scientific_solvers.hybrid import Budget, calibrate, run_hybrid
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution

pytestmark = pytest.mark.core
XY, TRI = canonical_grid(2)
FIELD = Solution(XY, (0.0,) * len(XY), TRI)


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("schema_version", 2, "Unsupported hybrid criterion record"),
        ("mesh", 64, "32-by-32 pilot mesh"),
        ("mesh", None, "Expected bounded integer"),
        ("version", "unknown", "Unsupported criterion version"),
        ("target", 0.1, "declared pilot tolerances"),
        ("boundary_tolerance", 0.5, "declared pilot tolerances"),
    ],
)
def test_example_rejects_incompatible_criterion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: object,
    message: str,
) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    record = json.loads((examples / "poisson_criterion.json").read_bytes())
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fixture")
    record["model_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    section = record if key in ("schema_version", "mesh") else record["criterion"]
    if value is None:
        del section[key]
    else:
        section[key] = value
    criterion = tmp_path / "criterion.json"
    criterion.write_text(json.dumps(record))
    script = examples / "hybrid_poisson.py"
    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--criterion",
            str(criterion),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(ValueError, match=message):
        runpy.run_path(str(script), run_name="__main__")
    assert not output.exists()


def result(ok: bool = True) -> tuple[Solution | None, Execution]:
    return (FIELD if ok else None), {
        "status": "SUCCESS" if ok else "FAILED",
        "producer_id": "TEST_STUB",
        "elapsed_seconds": 0.0,
        "timing_scope": "test",
        "message": "test",
        "details": {},
    }


@pytest.mark.parametrize(
    "residual,accept",
    [
        (0.0, True),
        (0.5, False),
        (None, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_runtime_criterion_and_fallback(residual: float | None, accept: bool) -> None:
    criterion = calibrate([("cal0", 0.1, 0.01), ("cal1", 0.4, 0.2)])
    calls: list[int] = []

    def diagnose(field: Solution | None) -> dict[str, object]:
        return {"relative_residual": residual if not calls else 0.0, "boundary": 0.0}

    def fallback() -> tuple[Solution | None, Execution]:
        calls.append(1)
        return result()

    out = run_hybrid(result, diagnose, lambda field: result(False), fallback, criterion)
    assert out.accepted and out.execution["status"] == "SUCCESS"
    assert bool(calls) == (not accept)
    assert out.reference_validation == "UNVERIFIED"


def test_calibration_false_acceptance_and_validation() -> None:
    c = calibrate([("cal0", 0.1, 0.01), ("cal1", 0.2, 0.2), ("cal2", 0.4, 0.01)])
    assert c.threshold == 0.1 and c.calibration_count == 3
    with pytest.raises(ValueError):
        calibrate([("same", 0.1, 0.01), ("same", 0.2, 0.02)])
    with pytest.raises(ValueError):
        calibrate([("bad", float("nan"), 0.1)])
    with pytest.raises(ValueError):
        calibrate([("bad", 0.0, 0.1)])


def test_failures_limits_direct_and_cancellation() -> None:
    c = calibrate([("cal", 0.2, 0.2)])

    def diagnose(s: Solution | None) -> dict[str, object]:
        return {"relative_residual": 0.5, "boundary": 0.0}

    out = run_hybrid(
        lambda: result(False),
        diagnose,
        lambda s: result(False),
        lambda: result(False),
        c,
    )
    assert (
        not out.accepted
        and out.solution is None
        and out.execution["status"] == "FAILED"
    )
    assert [e["action"] for e in out.trace] == ["PREDICT", "FALLBACK"]
    out = run_hybrid(result, diagnose, lambda s: result(False), lambda: result(), c)
    assert (
        not out.accepted
        and out.runtime_validation == "FAIL"
        and out.execution["status"] == "SUCCESS"
    )
    out = run_hybrid(
        result, diagnose, lambda s: result(), lambda: result(), c, cancel=lambda: True
    )
    assert out.execution["status"] == "CANCELLED" and out.solution is None
    out = run_hybrid(
        result,
        lambda s: {"relative_residual": 0.0, "boundary": 0.0},
        lambda s: result(),
        lambda: result(),
        c,
        direct_classical=True,
    )
    assert out.accepted and out.trace[0]["action"] == "DIRECT_CLASSICAL"


def test_correction_adaptation_and_timeout() -> None:
    c = calibrate([("cal", 0.1, 0.01)])
    stages: list[int] = []

    def diagnose(s: Solution | None) -> dict[str, object]:
        return {"relative_residual": 0.0 if len(stages) == 2 else 1.0, "boundary": 0.0}

    def stage(s: Solution) -> tuple[Solution | None, Execution]:
        stages.append(1)
        return result()

    out = run_hybrid(
        result,
        diagnose,
        stage,
        lambda: result(False),
        c,
        adapt=stage,
        budget=Budget(adaptations=1, corrections=1),
    )
    assert out.accepted and [e["action"] for e in out.trace] == [
        "PREDICT",
        "ADAPT",
        "CORRECT",
        "ACCEPT",
    ]

    def slow() -> tuple[Solution | None, Execution]:
        sleep(0.01)
        return result()

    out = run_hybrid(
        slow,
        diagnose,
        stage,
        lambda: result(),
        c,
        budget=replace(Budget(), seconds=0.001),
    )
    assert out.execution["status"] == "TIMED_OUT" and out.solution is None


def test_nonfinite_prediction_reference_guard_and_provider_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scientific_solvers import assessment, dataset

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Reference store accessed")

    monkeypatch.setattr(assessment, "assess_relative_l2", forbidden)
    monkeypatch.setattr(dataset.DatasetReader, "label", forbidden)
    criterion = calibrate([("cal", 0.1, 0.01)])
    invalid = replace(FIELD, values=(float("nan"),) * len(FIELD.values))
    out = run_hybrid(
        lambda: (invalid, result()[1]),
        lambda s: {"relative_residual": 0.0, "boundary": 0.0},
        lambda s: result(),
        result,
        criterion,
    )
    assert out.accepted and out.trace[0]["execution"]["status"] == "FAILED"  # type: ignore[index]
    execution = result()[1]
    execution["status"] = "CANCELLED"
    out = run_hybrid(
        lambda: (None, execution), lambda s: {}, lambda s: result(), result, criterion
    )
    assert out.execution["status"] == "CANCELLED" and len(out.trace) == 1


def test_hidden_label_perturbation_and_invalid_provider_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scientific_solvers import dataset

    hidden = {"mock-final": 0.001}

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"Hidden reference accessed: {hidden}")

    monkeypatch.setattr(dataset.DatasetReader, "label", denied)
    criterion = calibrate([("cal", 0.1, 0.01)])

    def diagnose(s: Solution | None) -> dict[str, object]:
        return {"relative_residual": 0.05, "boundary": 0.0}

    one = run_hybrid(result, diagnose, lambda s: result(), result, criterion)
    hidden["mock-final"] = 1e100
    two = run_hybrid(result, diagnose, lambda s: result(), result, criterion)
    assert [x["action"] for x in one.trace] == [x["action"] for x in two.trace]
    bad = result()[1]
    bad["elapsed_seconds"] = float("nan")
    out = run_hybrid(
        lambda: (FIELD, bad), diagnose, lambda s: result(), result, criterion
    )
    assert out.accepted and out.trace[0]["execution"]["status"] == "FAILED"  # type: ignore[index]
    with pytest.raises(ValueError):
        replace(criterion, version="unknown")
