"""Native fixed-partition coupling and negative cases."""

from typing import cast

import pytest

from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import solve_schwarz

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_classical_global_interface_and_bad_local_recovery() -> None:
    import numpy as np

    p = dict(A=1.0, beta=0.2, kappa=0.7, L=1.0, b=0.0)
    with PoissonSystem(p, 16) as system:
        reference, global_report = system.solve()
        assert reference is not None and global_report["status"] == "SUCCESS"
        result, execution, report = solve_schwarz(system)
        assert result is not None and execution["status"] == "SUCCESS"
        assert np.max(np.abs(np.array(result.values) - reference.values)) < 1e-8
        assert report["interface_value_jump"] == 0.0
        # Labelled test-only conservative proposal, not a trained local model.
        small = Solution(
            reference.coordinates,
            tuple(0.0001 * v for v in reference.values),
            reference.triangles,
        )
        proposal_field, _, good_report = solve_schwarz(system, local_proposal=small)
        assert proposal_field is not None
        assert any(
            e["accepted"]
            for e in cast(
                list[dict[str, object]], good_report["neural_local_proposals"]
            )
        )
        wrong = Solution(
            reference.coordinates,
            tuple(-100 * v for v in reference.values),
            reference.triangles,
        )
        recovered, execution, proposal_report = solve_schwarz(
            system, local_proposal=wrong
        )
        assert recovered is not None and execution["status"] == "SUCCESS"
        assert not any(
            e["accepted"]
            for e in cast(
                list[dict[str, object]], proposal_report["neural_local_proposals"]
            )
        )
        bad = Solution(
            reference.coordinates,
            tuple(10.0 * v for v in reference.values),
            reference.triangles,
        )
        result, execution, _ = solve_schwarz(system, bad)
        assert result is not None and execution["status"] == "SUCCESS"
        failed, execution, _ = solve_schwarz(system, sweeps=1)
        assert failed is None and execution["status"] == "FAILED"
        failed, execution, _ = solve_schwarz(system, fail_block=0)
        assert failed is None and execution["status"] == "FAILED"
        fallback, report2 = system.solve()
        assert fallback is not None and report2["status"] == "SUCCESS"
        failed, execution, _ = solve_schwarz(system, seconds=1e-9)
        assert failed is None and execution["status"] == "TIMED_OUT"
