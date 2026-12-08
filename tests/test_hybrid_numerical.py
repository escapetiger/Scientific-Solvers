"""Actual serial FEniCSx correction/fallback; references used offline only."""

from typing import cast

import pytest

from scientific_solvers.hybrid import Criterion, run_hybrid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


@pytest.mark.parametrize("length,boundary", [(1.0, 0.0), (1.5, 0.5)])
def test_parameterized_runtime_and_correction(
    length: float, boundary: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scientific_solvers import assessment, dataset
    from scientific_solvers.deeponet_assessment import assess_prediction

    p = dict(A=1.0, beta=0.2, kappa=0.7, L=length, b=boundary)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Runtime reference access")

    with PoissonSystem(p, 16) as system:
        with monkeypatch.context() as guard:
            guard.setattr(assessment, "assess_relative_l2", forbidden)
            guard.setattr(dataset.DatasetReader, "label", forbidden)
            field, execution = system.solve()
            assert field is not None and execution["status"] == "SUCCESS"
            assert (
                float(cast(float, system.indicator(field)["relative_residual"])) < 1e-9
            )
            bad = Solution(
                field.coordinates, tuple(v * 0.5 for v in field.values), field.triangles
            )
            out = run_hybrid(
                lambda: (bad, execution),
                system.indicator,
                lambda s: system.solve(s, iterations=200),
                system.solve,
                Criterion(1e-9, 4),
            )
            assert out.accepted and [s["action"] for s in out.trace] == [
                "PREDICT",
                "CORRECT",
                "ACCEPT",
            ]
            failed, report = system.solve(iterations=1)
            assert failed is None and report["status"] == "FAILED"
            out2 = run_hybrid(
                lambda: (bad, execution),
                system.indicator,
                lambda s: system.solve(s, iterations=1),
                system.solve,
                Criterion(1e-9, 4),
            )
            assert out2.accepted and any(s["action"] == "FALLBACK" for s in out2.trace)
        error = assess_prediction(out.solution, out.execution, p)[0]["value"]
        assert error is not None and error < 0.02


def test_native_owner_lifetime_and_closed_guard() -> None:
    import gc

    s = PoissonSystem(dict(A=1.0, beta=0.0, kappa=1.0, L=1.0, b=0.0), 8)
    gc.collect()
    f, e = s.solve()
    assert e["status"] == "SUCCESS" and f is not None
    s.close()
    s.close()
    with pytest.raises(RuntimeError):
        s.indicator(f)
    with pytest.raises(RuntimeError):
        s.solve()
