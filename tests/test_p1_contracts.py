"""Core-only geometry, quadrature, status and deterministic-producer contracts."""

import inspect
import math
from dataclasses import fields, replace

import pytest

from scientific_solvers.assessment import assess_relative_l2, triangle_rule
from scientific_solvers.contracts import Execution, ExecutionStatus
from scientific_solvers.p1 import canonical_grid, validate_field, validate_stub_grid
from scientific_solvers.poisson import Solution, SolveReport, ValidationReport
from scientific_solvers.stub import generate_polynomial_stub

pytestmark = pytest.mark.core


def test_legacy_signature_and_observable_fields_are_preserved() -> None:
    from scientific_solvers.fenicsx import solve_poisson

    signature = inspect.signature(solve_poisson)
    assert list(signature.parameters) == ["problem", "max_iterations"]
    limit = signature.parameters["max_iterations"]
    assert limit.default == 1000 and limit.kind == inspect.Parameter.KEYWORD_ONLY
    assert [f.name for f in fields(SolveReport)] == [
        "status",
        "ksp_reason",
        "iterations",
        "elapsed_seconds",
        "message",
        "options_prefix",
        "ksp_type",
        "pc_type",
        "relative_tolerance",
        "absolute_tolerance",
        "max_iterations",
    ]
    assert [f.name for f in fields(ValidationReport)] == [
        "status",
        "relative_l2_error",
        "reference_l2_norm",
        "boundary_max_abs",
        "quadrature_degree",
        "reference",
        "criterion",
    ]


def test_canonical_stub_and_affine_l2() -> None:
    coordinates, triangles = canonical_grid(4)
    candidate, execution = generate_polynomial_stub(4, coordinates, triangles)
    assert candidate is not None and execution["status"] == "SUCCESS"
    assert execution["producer_id"] == "deterministic-polynomial-stub"
    assert execution["details"] == {}
    assert validate_field(candidate) == 4
    affine = replace(candidate, values=tuple(x + 2 * y for x, y in coordinates))
    result = assess_relative_l2(
        affine,
        execution,
        reference=lambda x, y: x + 2 * y,
        reference_id="affine-fixture",
        tolerance=1e-12,
    )
    assert result["status"] == "PASS"
    assert result["value"] == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("degree", [8, 12])
def test_reference_triangle_rule_polynomial_exactness(degree: int) -> None:
    rule = triangle_rule(degree)
    assert sum(w for _, _, w in rule) == pytest.approx(0.5, abs=1e-14)
    for p in range(degree + 1):
        for q in range(degree + 1 - p):
            integral = sum(w * x**p * y**q for x, y, w in rule)
            exact = math.factorial(p) * math.factorial(q) / math.factorial(p + q + 2)
            assert integral == pytest.approx(exact, abs=2e-14)


def test_orientation_and_node_order_do_not_change_l2() -> None:
    coords, triangles = canonical_grid(2)
    field = Solution(coords, tuple(1.0 for _ in coords), triangles)
    _, execution = generate_polynomial_stub(2, coords, triangles)
    reversed_field = replace(field, triangles=tuple((c, b, a) for a, b, c in triangles))
    a = assess_relative_l2(
        field,
        execution,
        reference=lambda x, y: 2.0,
        reference_id="constant",
        tolerance=0.6,
    )
    b = assess_relative_l2(
        reversed_field,
        execution,
        reference=lambda x, y: 2.0,
        reference_id="constant",
        tolerance=0.6,
    )
    assert a["value"] == pytest.approx(0.5, abs=1e-14)
    assert a == b
    remapped = Solution(
        tuple(reversed(coords)),
        field.values,
        tuple(
            (len(coords) - 1 - a, len(coords) - 1 - b, len(coords) - 1 - c)
            for a, b, c in triangles
        ),
    )
    assert validate_field(remapped) == 2


@pytest.mark.parametrize(
    "case", ["nan", "shape", "index", "duplicate", "degenerate", "gap", "coordinate"]
)
def test_malformed_fields(case: str) -> None:
    coords, triangles = canonical_grid(2)
    field = Solution(coords, tuple(0.0 for _ in coords), triangles)
    if case == "nan":
        field = replace(field, values=(math.nan,) + field.values[1:])
    if case == "shape":
        field = replace(field, values=field.values[:-1])
    if case == "index":
        field = replace(field, triangles=((0, 1, 999),) + triangles[1:])
    if case == "duplicate":
        field = replace(field, triangles=(triangles[1],) + triangles[1:])
    if case == "degenerate":
        field = replace(field, triangles=((0, 0, 1),) + triangles[1:])
    if case == "gap":
        field = replace(field, triangles=triangles[:-1])
    if case == "coordinate":
        field = replace(field, coordinates=((0.1, 0.0),) + coords[1:])
    with pytest.raises(ValueError):
        validate_field(field)


def test_stub_rejects_noncanonical_geometry() -> None:
    coords, triangles = canonical_grid(2)
    with pytest.raises(ValueError):
        validate_stub_grid(2, coords, tuple((c, b, a) for a, b, c in triangles))
    with pytest.raises(ValueError):
        validate_stub_grid(2, tuple(reversed(coords)), triangles)
    with pytest.raises(ValueError):
        validate_stub_grid(2, coords, (triangles[1],) + triangles[1:])


def test_assessment_statuses_and_reference_isolation() -> None:
    coords, triangles = canonical_grid(2)
    candidate, execution = generate_polynomial_stub(2, coords, triangles)
    assert candidate is not None

    def forbidden(x: float, y: float) -> float:
        raise AssertionError("Reference accessed during unsuccessful execution")

    statuses: tuple[ExecutionStatus, ...] = ("FAILED", "TIMED_OUT", "CANCELLED")
    for status in statuses:
        failed: Execution = {**execution, "status": status}
        assessment = assess_relative_l2(
            None, failed, reference=forbidden, reference_id="guard", tolerance=0.1
        )
        assert assessment["status"] == "UNVERIFIED" and assessment["value"] is None
        with pytest.raises(ValueError):
            assess_relative_l2(candidate, failed, reference=None, tolerance=0.1)
    unknown = assess_relative_l2(candidate, execution, reference=None, tolerance=0.1)
    assert unknown["status"] == "UNVERIFIED" and unknown["reference_l2_norm"] is None
    for ref in (None, forbidden, lambda x, y: 100.0):
        # Reference objects are never producer inputs; changing them leaves the field fixed.
        again, _ = generate_polynomial_stub(2, coords, triangles)
        assert again == candidate
    low = assess_relative_l2(
        candidate,
        execution,
        reference=lambda x, y: 100.0,
        reference_id="held-out-altered",
        tolerance=0.01,
    )
    assert low["status"] == "FAIL" and execution["status"] == "SUCCESS"
    zero = assess_relative_l2(
        candidate,
        execution,
        reference=lambda x, y: 0.0,
        reference_id="zero",
        tolerance=0.1,
    )
    assert zero["status"] == "UNVERIFIED" and zero["value"] is None
    with pytest.raises(ValueError):
        assess_relative_l2(
            candidate,
            execution,
            reference=lambda x, y: math.nan,
            reference_id="invalid",
            tolerance=0.1,
        )


def test_stub_never_invokes_offline_assessment(monkeypatch: pytest.MonkeyPatch) -> None:
    import scientific_solvers.assessment as offline

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Offline reference path accessed")

    coords, triangles = canonical_grid(4)
    monkeypatch.setattr(offline, "assess_relative_l2", forbidden)
    first, _ = generate_polynomial_stub(4, coords, triangles)
    second, _ = generate_polynomial_stub(4, coords, triangles)
    assert first == second


def test_near_zero_floor_and_nonfinite_integration() -> None:
    coords, triangles = canonical_grid(2)
    candidate, execution = generate_polynomial_stub(2, coords, triangles)
    small = assess_relative_l2(
        candidate,
        execution,
        reference=lambda x, y: 1e-13,
        reference_id="small-reference",
        tolerance=0.1,
    )
    assert small["status"] == "UNVERIFIED" and small["value"] is None
    assert small["absolute_l2_error"] is not None
    with pytest.raises(ValueError):
        assess_relative_l2(
            candidate,
            execution,
            reference=lambda x, y: 1e308,
            reference_id="overflowed-integrand",
            tolerance=0.1,
        )


def test_finite_candidate_fsum_overflow_is_value_error() -> None:
    coords, triangles = canonical_grid(2)
    candidate, execution = generate_polynomial_stub(2, coords, triangles)
    candidate = replace(candidate, values=(1.7e154,) * len(coords))
    with pytest.raises(ValueError, match="integrated measurement") as caught:
        assess_relative_l2(
            candidate,
            execution,
            reference=lambda x, y: 1.0,
            reference_id="constant-one",
            tolerance=0.1,
        )
    assert isinstance(caught.value.__cause__, OverflowError)


def test_native_coordinate_roundoff_and_invalid_quadrature() -> None:
    coords, triangles = canonical_grid(2)
    field = Solution(((-1e-18, 0.0),) + coords[1:], (0.0,) * len(coords), triangles)
    assert validate_field(field) == 2
    with pytest.raises(ValueError):
        validate_stub_grid(2, field.coordinates, triangles)
    with pytest.raises(ValueError):
        triangle_rule(4)
