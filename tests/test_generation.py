"""Backend-required regression and reference-isolation tests for generation."""

import math

import pytest

import scientific_solvers.fenicsx as adapter
from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.contracts import assessment_from_report
from scientific_solvers.poisson import PoissonProblem

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_generation_does_not_call_legacy_or_reference_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dolfinx import fem

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Reference or combined solver was accessed")

    monkeypatch.setattr(adapter, "solve_poisson", forbidden)
    monkeypatch.setattr(fem, "assemble_scalar", forbidden)
    solution, execution = adapter.generate_poisson(PoissonProblem(8))
    assert solution is not None
    assert execution["status"] == "SUCCESS"
    reason = execution["details"]["ksp_reason"]
    assert isinstance(reason, int) and reason > 0
    assert execution["timing_scope"] == "generation including setup/JIT and field copy"


def test_generation_preserves_legacy_field() -> None:
    legacy, report, assessment = adapter.solve_poisson(PoissonProblem(8))
    candidate, execution = adapter.generate_poisson(PoissonProblem(8))
    assert legacy == candidate
    assert report.status == execution["status"] == "SUCCESS"
    assert assessment is not None and assessment.status == "PASS"
    projected = assessment_from_report(assessment)
    assert projected["metric"] == "boundary_max_abs"
    assert projected["status"] == "PASS" and projected["threshold"] == 1e-10


def test_generation_reports_real_nonconvergence() -> None:
    candidate, execution = adapter.generate_poisson(
        PoissonProblem(16), max_iterations=1
    )
    assert candidate is None
    assert execution["status"] == "FAILED"
    assert execution["details"]["ksp_reason"] == -3


def test_generation_rejects_nonfinite_native_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dolfinx.fem.petsc import LinearProblem

    original = LinearProblem.solve

    def corrupt(native: object) -> object:
        field = original(native)
        field.x.array[0] = math.inf
        return field

    monkeypatch.setattr(LinearProblem, "solve", corrupt)
    candidate, execution = adapter.generate_poisson(PoissonProblem(8))
    assert candidate is None and execution["status"] == "FAILED"


def test_offline_label_changes_do_not_change_generation() -> None:
    candidate, execution = adapter.generate_poisson(PoissonProblem(8))
    status = execution["status"]
    actions: list[str] = []  # No policy is implemented or run.
    reports = []
    for label in (1.0, 100.0):
        reports.append(
            assess_relative_l2(
                candidate,
                execution,
                reference=lambda x, y: label,
                reference_id=f"held-out-{label}",
                tolerance=0.01,
            )
        )
    again, later = adapter.generate_poisson(PoissonProblem(8))
    assert candidate == again and later["status"] == status == "SUCCESS"
    assert reports[0]["value"] != reports[1]["value"]
    assert actions == []


def test_continuous_assessment_matches_ufl_and_higher_quadrature() -> None:
    def reference(x: float, y: float) -> float:
        return math.sin(math.pi * x) * math.sin(math.pi * y)

    for n in (8, 16, 32, 64):
        candidate, execution = adapter.generate_poisson(PoissonProblem(n))
        _, _, ufl_report = adapter.solve_poisson(PoissonProblem(n))
        assert candidate is not None and ufl_report is not None
        lower = assess_relative_l2(
            candidate,
            execution,
            reference=reference,
            reference_id="manufactured-sine-v1",
            tolerance=0.05,
            quadrature_degree=8,
        )
        higher = assess_relative_l2(
            candidate,
            execution,
            reference=reference,
            reference_id="manufactured-sine-v1",
            tolerance=0.05,
            quadrature_degree=12,
        )
        lo, hi = lower["value"], higher["value"]
        assert lo is not None and hi is not None
        assert abs(lo - hi) <= 1e-10
        assert abs(lo - ufl_report.relative_l2_error) <= 1e-10
        assert lower["reference_l2_norm"] == pytest.approx(0.5, abs=1e-12)
        print(
            f"n={n} degree8={lo:.17g} degree12={hi:.17g} "
            f"UFL={ufl_report.relative_l2_error:.17g} "
            f"delta_high={abs(lo - hi):.3e} delta_ufl={abs(lo - ufl_report.relative_l2_error):.3e}"
        )
