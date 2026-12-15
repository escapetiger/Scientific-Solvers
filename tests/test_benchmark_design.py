"""Independent checks of the physical problems in the development benchmark cards."""

import math
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.assessment import assess_relative_l2
from scientific_solvers.p1 import canonical_grid, validate_field
from scientific_solvers.stub import generate_polynomial_stub
from scientific_solvers.transient_partition import transport_partition


@pytest.mark.core
@pytest.mark.parametrize("family", ["poisson", "heat", "transport"])
def test_development_shifts_are_disjoint_and_single_axis(family: str) -> None:
    counts: Counter[str] = Counter()
    balance: Counter[str] = Counter()
    identities: set[tuple[tuple[str, float], ...]] = set()
    for row in ds.sample_pool(family):
        role = ds.text(row["role"])
        p = ds.parameters(row)
        identity = tuple(sorted(p.items()))
        assert identity not in identities
        identities.add(identity)
        counts[role] += 1
        parameter = role == "final_ood_parameter"
        condition = role == "final_ood_condition"
        geometry = role == "final_ood_geometry"
        assert 0.5 <= p["A"] <= 1.5 and -0.25 <= p["beta"] <= 0.25
        assert (1.25 <= p["L"] <= 1.5) if geometry else p["L"] == 1
        offset = p["gamma"] if family == "transport" else p["b"]
        assert (0.25 <= offset <= 0.5) if condition else offset == 0
        if family == "transport":
            assert 0 <= p["phase"] < 1
            speed = abs(p["c"])
            assert (1.5 <= speed <= 2) if parameter else (0.5 <= speed <= 1.25)
            balance[role] += 1 if p["c"] > 0 else -1
        elif family == "heat":
            k = p["kappa"]
            assert (0.15 <= k <= 0.2) if parameter else (0.01 <= k <= 0.1)
        elif parameter:
            k = p["kappa"]
            assert 0.25 <= k <= 0.4 or 2.5 <= k <= 3
            balance[role] += 1 if k > 2 else -1
        else:
            assert 0.5 <= p["kappa"] <= 2
    assert counts == {
        "train": 32,
        "validation": 8,
        "calibration": 8,
        "final_id": 8,
        "final_ood_parameter": 8,
        "final_ood_condition": 8,
        "final_ood_geometry": 8,
    }
    assert all(v == 0 for v in balance.values())


@pytest.mark.core
def test_unit_square_assessor_respects_geometry_and_reference_floor() -> None:
    grid, triangles = canonical_grid(4)
    field, execution = generate_polynomial_stub(4, grid, triangles)
    result = assess_relative_l2(
        field,
        execution,
        reference=lambda x, y: 5e-13,
        reference_id="tiny",
        tolerance=0.05,
    )
    assert result["status"] == "UNVERIFIED" and result["value"] is None
    assert result["absolute_l2_error"] is not None
    assert result["reference_l2_norm"] == pytest.approx(5e-13, abs=1e-25)
    rectangle = replace(field, coordinates=tuple((1.5 * x, y) for x, y in grid))
    with pytest.raises(ValueError, match="Coordinates"):
        validate_field(rectangle)


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("family", ["poisson", "heat"])
def test_rectangle_modes_and_physical_volume(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    solvers = import_module("t004_reference_solvers")
    length = 1.5
    p = dict(
        A=0.75, beta=-0.2, kappa=1.5 if family == "poisson" else 0.05, L=length, b=0.0
    )
    if family == "poisson":
        report, field = solvers.poisson_case(p, n=16)
        checks = [report]
        times = [0.0]
    else:
        report, field = solvers.heat_case(p, n=16, steps=16)
        checks = report["checkpoints"]
        times = [0.0, 0.0625, 0.125, 0.25]
    assert report["status"] == "SUCCESS"
    assert max(x for x, _ in field["coordinates"]) == pytest.approx(length)
    for t, check in zip(times, checks, strict=True):
        # Orthogonal sine modes each have squared norm L/4.
        if family == "poisson":
            coeffs = [0.5, -0.1]
        else:
            assert check["time"] == t
            coeffs = [
                a * math.exp(-0.05 * t * math.pi**2 * (1 + (m / length) ** 2))
                for m, a in [(1, 0.75), (2, -0.15)]
            ]
        norm = math.sqrt(length / 4) * math.hypot(*coeffs)
        assert check["reference_norm"] == pytest.approx(norm, rel=1e-11)
        assert check["reference_identity_error"] <= 1e-11


@pytest.mark.integration
@pytest.mark.numerical
@pytest.mark.parametrize("speed", [-1.0, 1.0])
@pytest.mark.parametrize(("length", "gamma"), [(1.0, 0.5), (1.5, 0.0)])
def test_transport_exact_averages_and_conserved_norm(
    length: float, gamma: float, speed: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    solvers = import_module("t004_reference_solvers")
    p = dict(A=0.5, beta=-0.25, c=speed, L=length, phase=0.125, gamma=gamma)
    n = 32
    report, field = solvers.transport_case(p, n=n)
    parts, _ = transport_partition(p, n=n)

    def primitive(x: float) -> float:
        # Integrate in physical coordinates. The third amplitude is additive.
        theta = math.tau * (x / length - 0.125)
        return (
            -length
            / math.tau
            * (
                0.5 * math.cos(theta)
                - 0.125 * math.cos(2 * theta) / 2
                + gamma * math.cos(3 * theta) / 3
            )
        )

    h = length / n
    averages = [(primitive((i + 1) * h) - primitive(i * h)) / h for i in range(n)]
    assert field["values"][0] == pytest.approx(averages, abs=1e-14)
    assert parts[0] == pytest.approx(averages, abs=1e-14)
    norm = math.sqrt(length / 2 * (0.5**2 + 0.125**2 + gamma**2))
    for t, check, global_state, local in zip(
        ds.TIMES, report["checkpoints"], field["values"], parts, strict=True
    ):
        assert check["time"] == t
        assert check["reference_norm"] == pytest.approx(norm, abs=1e-12)
        # Translate the integration limits along signed characteristics.
        integrals = [
            primitive((i + 1) * h - speed * t) - primitive(i * h - speed * t)
            for i in range(n)
        ]
        error2 = norm**2 + math.fsum(
            h * u**2 - 2 * u * integral
            for u, integral in zip(local, integrals, strict=True)
        )
        assert check["absolute_l2"] == pytest.approx(math.sqrt(error2), abs=1e-12)
        assert abs(h * math.fsum(local)) < 1e-14
        assert local == pytest.approx(global_state, abs=1e-14)
