"""Predeclared calibration membership, boundary refusal and hidden-label isolation."""

import math

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_indicators import eligible, fit_cutoff, stencil
from scientific_solvers.splits import proposed_groups


def test_rank_membership_and_missing_statistics() -> None:
    groups = proposed_groups("poisson")
    ids = [ds.text(g["group_id"]) for g in groups if g["role"] == "calibration"]
    samples = {k: (0.0, 0.0001 * i) for i, k in enumerate(ids, 1)}
    assert fit_cutoff(samples) == pytest.approx(0.05 - 0.0062)
    assert fit_cutoff({k: (0.01, 0.0) for k in ids}) == 0.05
    assert fit_cutoff({k: (0.0, 0.06) for k in ids}) is None
    samples[ids[0]] = (0.0, math.nan)
    with pytest.raises(ValueError, match="invalid"):
        fit_cutoff(samples)
    samples.pop(ids[0])
    samples[ds.text(groups[0]["group_id"])] = (0.0, 0.02)
    with pytest.raises(ValueError, match="roster"):
        fit_cutoff(samples)


@pytest.mark.parametrize("bad", [None, math.inf, math.nan, -0.01, True, "0"])
def test_missing_or_invalid_evidence_never_eligible(bad: object) -> None:
    assert not eligible({}, 0.05)
    assert not eligible({"boundary": bad, "relative_residual": 0.0}, 0.05)
    assert not eligible({"boundary": 0.0, "relative_residual": bad}, 0.05)
    assert not eligible({"boundary": 0.0, "relative_residual": 0.0}, None)


def test_discrete_mode_and_wrong_trace() -> None:
    n = 16
    p = dict(A=1.0, beta=0.0, kappa=1.0, b=0.25, L=1.5)
    xy, cells = canonical_grid(n)
    v = tuple(0.25 + math.sin(math.pi * x) * math.sin(math.pi * y) for x, y in xy)
    diagnostic = stencil(p, Solution(xy, v, cells))
    ratio = (2 * n * math.sin(math.pi / (2 * n)) / math.pi) ** 2
    assert diagnostic["relative_residual"] == pytest.approx(1 - ratio, abs=1e-13)
    assert eligible(diagnostic, 0.05)
    # A corner perturbation bypasses the interior five-point equations.
    moved = stencil(p, Solution(xy, (0.35, *v[1:]), cells))
    assert moved["relative_residual"] == diagnostic["relative_residual"]
    assert not eligible(moved, 0.05)


def test_perturbing_hidden_labels_after_freeze_only_changes_assessment() -> None:
    sample: ds.Record = {"boundary": 1e-10, "relative_residual": 0.03}
    outcomes = []
    for hidden in [0.001, 0.75]:
        row = {**sample, "realized_error": hidden}
        decision = eligible(row, 0.03)
        outcomes.append((decision, decision and hidden > 0.05))
    assert outcomes == [(True, False), (True, True)]
    assert not eligible(sample, math.nextafter(0.03, 0.0))
