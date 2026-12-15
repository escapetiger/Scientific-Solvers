"""End-to-end boundaries without depending on private trained weights."""

import subprocess
import sys
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import run_case, verify_binding
from scientific_solvers.development import groups
from scientific_solvers.outcomes import observe, table


def test_core_query_imports_are_separate_from_scoring() -> None:
    program = """import sys
sys.path.insert(0,"src")
from scientific_solvers.benchmark import run_case
assert all(m not in sys.modules for m in ['numpy','torch','dolfinx','petsc4py','scientific_solvers.validation','scientific_solvers.physical_metrics','scientific_solvers.assessment'])
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program], check=True)
    for family in ds.BENCHMARKS:
        with pytest.raises(ValueError):
            run_case(family, {}, "full_hybrid")
    with pytest.raises(ValueError):
        run_case("transport", ds.parameters(groups("integration")[2]), "hybrid")


def test_mutated_calibration_is_detected_before_loading(tmp_path: Path) -> None:
    source = Path("research/contracts")
    original = verify_binding(source)
    for f in (
        "hybrid-policy",
        "stage1-models",
        "poisson-calibration",
        "heat-calibration",
        "transport-calibration",
    ):
        (tmp_path / (f + ".json")).write_bytes((source / (f + ".json")).read_bytes())
    assert verify_binding(tmp_path) == original
    path = tmp_path / "transport-calibration.json"
    changed = ds.obj(ds.decode(path.read_bytes())) | {"cutoff": 0.01}
    path.write_bytes(ds.encode(changed))
    with pytest.raises(ValueError):
        verify_binding(tmp_path)


def test_failed_case_table_and_missing_rows() -> None:
    common: ds.Record = {
        "accepted": False,
        "direct": False,
        "corrected": False,
        "fallback": False,
        "error": None,
        "seconds": 0.01,
        "validation": "UNVERIFIED",
        "execution": "FAILED",
    }
    rows = [
        common,
        common | {"execution": "CANCELLED"},
        common | {"execution": "TIMED_OUT", "seconds": 30.0},
        common
        | {
            "execution": "SUCCESS",
            "error": 0.1,
            "validation": "FAIL",
            "accepted": True,
            "direct": True,
        },
        common
        | {
            "execution": "SUCCESS",
            "error": 0.049,
            "validation": "PASS",
            "accepted": True,
            "corrected": True,
        },
    ]
    out = table(rows, scheduled=5)
    assert out["pass"] == 1 and out["fraction"] == 0.2 and out["measured"] == 2
    assert (
        out["miss"] == 1 and out["execution_failures"] == 3 and out["unverified"] == 3
    )
    assert out["false_per_accepted"] == 0.5 and out["false_per_query"] == 0.2
    assert table(rows[:3], scheduled=3)["false_per_accepted"] is None
    with pytest.raises(ValueError):
        table(rows, scheduled=6)
    with pytest.raises(ValueError):
        table([common | {"validation": "PASS"}], scheduled=1)


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("family", ds.BENCHMARKS)
def test_complete_classical_query_and_trace_tamper(family: str) -> None:
    g = next(
        g
        for g in groups("integration")
        if g["benchmark"] == family and g["profile"] == "ood_geometry"
    )
    raw = run_case(family, ds.parameters(g), "classical")
    measured = observe(g, "classical", raw)
    assert measured["execution"] == "SUCCESS" and measured["validation"] == "PASS"
    assert ds.number(measured["error"]) < 0.05
    assert measured["runtime"] == "UNVERIFIED" and not measured["accepted"]
    with pytest.raises(ValueError):
        observe(g, "classical", raw | {"field": None})
    with pytest.raises(ValueError):
        observe(g, "classical", raw | {"wall_seconds": -0.1})
    execution = ds.obj(raw["execution"])
    details = ds.obj(execution["details"])
    for patch in (
        {"reference_validation": "PASS"},
        {"other_seconds": -1.0},
        {"actions": [{"action": "ACCEPT"}]},
        {"actions": [{"action": "FAIL"}]},
    ):
        mutated = raw | {"execution": execution | {"details": details | patch}}
        with pytest.raises(ValueError):
            observe(g, "classical", mutated)
