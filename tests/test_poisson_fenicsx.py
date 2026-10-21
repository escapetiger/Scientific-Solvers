"""Backend-required serial tests: missing native dependencies are errors, not skips."""

import math

import pytest

from scientific_solvers.fenicsx import solve_poisson
from scientific_solvers.poisson import MESHES, PoissonProblem, refinement_rates

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_manufactured_poisson_refinement() -> None:
    errors = []
    prefixes = []
    for n in MESHES:
        solution, execution, validation = solve_poisson(PoissonProblem(n))
        assert execution.status == "SUCCESS", execution
        assert execution.ksp_reason > 0
        assert execution.ksp_type == "cg" and execution.pc_type == "jacobi"
        assert execution.iterations > 0
        assert execution.relative_tolerance == 1e-12
        assert execution.absolute_tolerance == 1e-14
        assert execution.max_iterations == 1000
        assert solution is not None and validation is not None
        assert validation.status == "PASS"
        assert validation.boundary_max_abs <= 1e-10
        assert validation.reference_l2_norm == pytest.approx(0.5, abs=1e-12)
        assert validation.quadrature_degree == 8
        assert len(solution.coordinates) == len(solution.values) == (n + 1) ** 2
        assert len(solution.triangles) == 2 * n**2
        assert all(math.isfinite(value) for value in solution.values)
        assert all(
            0 <= i < len(solution.values) for tri in solution.triangles for i in tri
        )
        area = 0.0
        for a, b, c in solution.triangles:
            ax, ay = solution.coordinates[a]
            bx, by = solution.coordinates[b]
            cx, cy = solution.coordinates[c]
            area += abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
        assert area == pytest.approx(1.0, abs=1e-12)
        for (x, y), value in zip(solution.coordinates, solution.values):
            if x in (0.0, 1.0) or y in (0.0, 1.0):
                assert abs(value) <= 1e-10
        errors.append(validation.relative_l2_error)
        prefixes.append(execution.options_prefix)
    assert len(set(prefixes)) == len(MESHES)
    rates = refinement_rates(MESHES, tuple(errors))
    print(f"Adapter relative L2 errors: {errors}; rates: {rates}")


def test_real_petsc_nonconvergence_returns_no_solution() -> None:
    solution, execution, validation = solve_poisson(
        PoissonProblem(16), max_iterations=1
    )
    assert execution.status == "FAILED"
    assert execution.ksp_reason < 0
    assert execution.iterations == 1
    assert solution is None and validation is None


def test_nonfinite_field_is_execution_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from dolfinx.fem.petsc import LinearProblem

    original = LinearProblem.solve

    def corrupt_field(native: object) -> object:
        field = original(native)
        field.x.array[0] = float("nan")
        return field

    monkeypatch.setattr(LinearProblem, "solve", corrupt_field)
    solution, execution, validation = solve_poisson(PoissonProblem())
    assert execution.status == "FAILED"
    assert execution.ksp_reason > 0
    assert "Non-finite" in execution.message
    assert solution is None and validation is None


def test_boundary_failure_does_not_relabel_ksp_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dolfinx.fem.petsc import LinearProblem

    original = LinearProblem.solve

    def corrupt_boundary(native: object) -> object:
        field = original(native)
        field.x.array[:] += 1.0
        return field

    monkeypatch.setattr(LinearProblem, "solve", corrupt_boundary)
    solution, execution, validation = solve_poisson(PoissonProblem())
    assert solution is not None and execution.status == "SUCCESS"
    assert execution.ksp_reason > 0
    assert validation is not None and validation.status == "FAIL"
    assert validation.boundary_max_abs > 0.9


def test_petsc_exception_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from dolfinx.fem.petsc import LinearProblem
    from petsc4py import PETSc

    def fail(native: object) -> object:
        raise PETSc.Error(91)

    monkeypatch.setattr(LinearProblem, "solve", fail)
    solution, execution, validation = solve_poisson(PoissonProblem())
    assert execution.status == "FAILED"
    assert "PETSc error" in execution.message
    assert solution is None and validation is None


def test_zero_reference_norm_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from dolfinx import fem

    original = fem.assemble_scalar
    calls = 0

    def zero_reference(form: object) -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 2 else float(original(form))

    monkeypatch.setattr(fem, "assemble_scalar", zero_reference)
    with pytest.raises(RuntimeError, match="Reference L2 norm"):
        solve_poisson(PoissonProblem())


@pytest.mark.parametrize("bad_error", [float("nan"), -1.0])
def test_invalid_error_measurement_is_rejected(
    monkeypatch: pytest.MonkeyPatch, bad_error: float
) -> None:
    from dolfinx import fem

    original = fem.assemble_scalar
    calls = 0

    def invalid_error(form: object) -> float:
        nonlocal calls
        calls += 1
        return bad_error if calls == 1 else float(original(form))

    monkeypatch.setattr(fem, "assemble_scalar", invalid_error)
    with pytest.raises(RuntimeError, match="Squared error"):
        solve_poisson(PoissonProblem())


def test_complex_scalar_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from petsc4py import PETSc

    monkeypatch.setattr(PETSc, "ScalarType", np.complex128)
    with pytest.raises(RuntimeError, match="real float64"):
        solve_poisson(PoissonProblem())
