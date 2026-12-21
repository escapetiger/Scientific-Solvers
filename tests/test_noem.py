"""Trace-conforming learned elements and stationarity of mixed energies."""

from dataclasses import replace
from hashlib import sha256
from math import exp, nan, pi, sqrt
from typing import Any

import pytest
from examples.noem import periodic, quadratic, rectangles, train_line

from scientific_solvers.diffusion import Heat, Poisson
from scientific_solvers.elements import EDGE, INSIDE, NODES, PatchResponse, material_id
from scientific_solvers.fields import P1Field, P1Mesh
from scientific_solvers.neural.elements import LineNetwork, fit_line
from scientific_solvers.neural.patch import PatchNetwork, fit_patch
from scientific_solvers.numerical.bar import Segment, line_samples, solve_bar
from scientific_solvers.numerical.darcy import solve_darcy
from scientific_solvers.numerical.noem import patch_samples, solve_heat, solve_poisson


def checksum(data: bytes) -> str:
    return sha256(data).hexdigest()


def test_contracts_and_line_restore_without_backends() -> None:
    assert (len(EDGE), len(INSIDE), NODES) == (32, 49, 81)
    assert sorted(EDGE + INSIDE) == list(range(81))
    with pytest.raises(ValueError):
        Segment(0.0)
    with pytest.raises(ValueError):
        PatchResponse(((0.0,) * 80 + (nan,),) * 49)
    values = (0.1,) * 4
    net = LineNetwork(material_id(quadratic), values, values, values, values)
    assert net(0.0)[:2] == (0.0, 0.0) and net(1.0)[:2] == (1.0, 0.0)
    data = net.to_bytes()
    assert LineNetwork.from_bytes(data, sha256=checksum(data)) == net
    with pytest.raises(ValueError):
        LineNetwork.from_bytes(data + b" ", sha256=checksum(data))
    with pytest.raises(ValueError):
        net(-1e-14)
    with pytest.raises(ValueError, match="material"):
        Segment(1.0, periodic, operator=net)
    with pytest.raises(ValueError):
        Segment(1.0).basis(nan)


@pytest.mark.numerical
def test_line_energy_and_traction() -> None:
    net = train_line(quadratic)
    mid = Segment(1, quadratic, operator=net)
    field, info = solve_bar((Segment(1), mid, Segment(1)), traction=0.1)
    end = 0.2 + 0.1 * 4 * pi / (3 * sqrt(3))
    assert field.values == pytest.approx((0, 0.1, end - 0.1, end), abs=1e-8)
    assert info.residual < 1e-12
    assert info.energy == pytest.approx(-0.05 * end, abs=1e-10)
    assert info.reactions == pytest.approx((-0.1, 0), abs=1e-12)
    for t in (0.0, 0.21, 0.5, 0.75, 1.0):
        assert field.sample(1, t)[1] == pytest.approx(0.1 / quadratic(t), abs=1e-6)
    with pytest.raises(ValueError):
        solve_bar((mid,), right=0.0, traction=1.0)
    with pytest.raises(ValueError):
        solve_bar((Segment(1, lambda t: -1.0),))
    bad = line_samples(quadratic, seed=3711, samples=2)
    with pytest.raises(ValueError, match="Independent"):
        fit_line(replace(bad, inputs=bad.inputs[:1] * 2), seed=3711)


@pytest.mark.numerical
def test_line_source_scale_and_slopes() -> None:
    net = train_line(periodic)
    tile = Segment(0.125, periodic, 0.5, net)
    sol, stats = solve_bar((tile,) * 8, right=0.0)
    assert stats.residual < 1e-12 and sum(stats.reactions) == pytest.approx(-0.5)
    assert all(sol.sample(i, 1.0)[0] == sol.sample(i + 1, 0.0)[0] for i in range(7))
    eps = 2e-5
    for t in (0.16, 0.29, 0.51, 0.73):
        local, slope = sol.sample(2, t)
        assert local > 0
        diff = (sol.sample(2, t + eps)[0] - sol.sample(2, t - eps)[0]) / (
            2 * eps * tile.length
        )
        assert diff == pytest.approx(slope, abs=2e-6)
    a, _ = solve_bar((tile,), right=0.0)
    b, _ = solve_bar((replace(tile, length=0.25),), right=0.0)
    assert b.sample(0, 0.39) == pytest.approx(
        (4 * a.sample(0, 0.39)[0], 2 * a.sample(0, 0.39)[1])
    )
    # A consistent source on one ordinary linear element has no interior bubble.
    c, info = solve_bar((Segment(2.0, source=1.0),), left=1.0, right=2.0)
    assert c.sample(0, 0.5) == (1.5, 0.5) and info.energy == pytest.approx(0.25 - 3.0)


@pytest.fixture(scope="module")
def network() -> PatchNetwork:
    seen: set[int] = set()
    progress = []

    def labels(x: float, z: float, seed: int) -> Any:
        assert seed not in seen and seed not in (3712, 3722)
        seen.add(seed)
        return patch_samples(x, z, seed)

    result = fit_patch(labels, seed=3702, progress=lambda i, n: progress.append((i, n)))
    assert len(seen) == 2176 and progress == [(i, 32) for i in range(1, 33)]
    return result


@pytest.mark.numerical
def test_patch_representation(network: PatchNetwork) -> None:
    raw = network.to_bytes()
    again = PatchNetwork.from_bytes(raw, sha256=checksum(raw))
    assert again.to_bytes() == raw
    for data in (raw[:-1], raw + b" ", raw.replace(b"noem-patch-1", b"unknown")):
        with pytest.raises(ValueError):
            PatchNetwork.from_bytes(data, sha256=checksum(data))
    with pytest.raises(ValueError, match="digest"):
        PatchNetwork.from_bytes(raw, sha256="0" * 64)
    with pytest.raises(ValueError):
        network(0.99, 0.0)
    with pytest.raises(ValueError):
        network(1.1, nan)
    for aspect, z in ((1.0, 0.0), (1.5, 1.0), (1.236, 0.731)):
        response = network(aspect, z)
        assert again(aspect, z) == response
        batch = patch_samples(aspect, z, 3712)
        q = batch.inputs[0]
        u = response.interior(q[:32], q[32:])
        assert u == pytest.approx(batch.values[0], abs=1e-5)
        assert response.interior((0.2,) * 32, (z * 0.2,) * 49) == pytest.approx(
            (0.2,) * 49, abs=1e-12
        )
        with pytest.raises(ValueError):
            response.interior(q[1:32], q[32:])


def load(x: float, y: float) -> float:
    return 2.0 + x * y


def trace(x: float, y: float) -> float:
    return x * x - 0.3 * y


@pytest.mark.numerical
@pytest.mark.parametrize("patches", [(0,), (1, 3), (0, 3), (0, 1, 2, 3)])
def test_variational_mixture(network: PatchNetwork, patches: tuple[int, ...]) -> None:
    problem = Poisson(1.2, 0.6, load, trace)
    mesh = P1Mesh(1.2, 16)
    factors = (1.0, 0.35, 12.0, 3.0)
    flux = (("bottom", -0.1), ("top", 0.25))
    p1, base = solve_poisson(problem, mesh, patches=(), materials=factors, fluxes=flux)
    result, stats = solve_poisson(
        problem, mesh, patches=patches, operator=network, materials=factors, fluxes=flux
    )
    assert stats.retained == 289 - len(patches) * 49
    assert stats.free == base.free - len(patches) * 49
    assert stats.finite_elements == (4 - len(patches)) * 128
    assert stats.network_calls == 1 and stats.discrete_pass and base.network_calls == 0
    assert result.values == pytest.approx(p1.values, abs=1e-6)
    assert all(
        result.values[i] == trace(*mesh.physical(i))
        for i in mesh.boundary
        if i % 17 in (0, 16)
    )
    assert result.at(0.6, 0.5) == pytest.approx(p1.at(0.6, 0.5), abs=1e-6)


@pytest.mark.numerical
def test_only_reduced_newton_solve(
    network: PatchNetwork, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from scipy.sparse import linalg

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("No local solve, inverse or fitting at inference")

    matrices = []
    factor = linalg.splu

    def spy(a: Any) -> Any:
        matrices.append(a.shape)
        return factor(a)

    for name in ("inv", "solve", "lstsq", "pinv", "svd"):
        monkeypatch.setattr(np.linalg, name, forbidden)
    monkeypatch.setattr(linalg, "splu", spy)
    mesh = P1Mesh(1.3, 16)
    field = P1Field(
        mesh, Heat(1.3, 0.2, lambda x, y: x * (1.3 - x) * y * (1 - y)).project(mesh)
    )
    calls = []
    u, stats = solve_heat(
        field,
        0.2,
        horizon=0.05,
        steps=24,
        intervals=4,
        patches=(0, 1, 2, 3),
        operator=network,
        progress=lambda *a: calls.append(a),
    )
    assert u.values[0] == field.values and len(u.times) == 5 and u.times[-1] == 0.05
    assert (
        matrices == [(29, 29)]
        and stats.free == 29
        and stats.network_calls == 1
        and stats.discrete_pass
    )
    assert calls[-1] == ("advancing", 3, 4)
    assert max(u.values[-1]) < max(field.values)
    one, sp = solve_poisson(
        Poisson(1.3, 0.2, load, trace), P1Mesh(1.3, 8), patches=(0,), operator=network
    )
    assert (
        sp.free == 0
        and sp.discrete_pass
        and matrices == [(29, 29)]
        and one.at(0.65, 0.5) > 0
    )


@pytest.mark.numerical
def test_natural_walls_and_gauge(network: PatchNetwork) -> None:
    mesh = P1Mesh(1.0, 16)
    flux = (("left", 0.1), ("right", -0.1), ("bottom", 0.0), ("top", 0.0))
    patches = (0, 1, 2, 3)
    p = Poisson(1.0, 0.5, lambda x, y: 0.0)
    u, s = solve_poisson(
        p, mesh, patches=patches, operator=network, fluxes=flux, mean=0.5
    )
    assert s.discrete_pass and s.free == 92 and s.load_shift == 0.0
    assert u.values == pytest.approx(
        tuple(0.4 + 0.2 * x for x, _ in mesh.vertices), abs=1e-11
    )
    bad = flux[:-1] + (("top", 0.03),)
    with pytest.raises(ValueError, match="incompatible"):
        solve_poisson(p, mesh, patches=(), fluxes=bad, mean=0.0)
    _, adjusted = solve_poisson(
        p,
        mesh,
        patches=patches,
        operator=network,
        fluxes=bad,
        mean=0.0,
        adjust_load=True,
    )
    assert adjusted.load_shift == pytest.approx(-0.03) and adjusted.discrete_pass
    a, control = solve_heat(
        u, 0.5, horizon=0.1, steps=40, intervals=4, patches=(), fluxes=bad
    )
    b, stats = solve_heat(
        u,
        0.5,
        horizon=0.1,
        steps=40,
        intervals=4,
        patches=patches,
        operator=network,
        fluxes=bad,
        materials=(1.0,) * 4,
    )
    assert a.times == b.times
    assert control.heat_balance is not None and control.heat_balance < 1e-12
    assert stats.heat_balance is not None and stats.heat_balance < 1e-12
    assert control.heat_unconstrained is None
    assert stats.heat_unconstrained is not None and stats.heat_unconstrained > 0
    assert stats.discrete_pass
    for expected, actual in zip(a.values, b.values, strict=True):
        assert actual == pytest.approx(expected, abs=1e-6)
    rectangles(network)


@pytest.mark.numerical
def test_nonstationary_field_is_reported(network: PatchNetwork) -> None:
    problem = Poisson(1.0, 1.0, load, trace)
    mesh = P1Mesh(1.0, 16)

    def broken(x: float, z: float) -> PatchResponse:
        return PatchResponse(((0.0,) * 81,) * 49)

    u, stats = solve_poisson(problem, mesh, patches=(0, 3), operator=broken)
    assert stats.projected_defect < 1e-10 and stats.full_defect > 1e-5
    assert u.values[18] == 0 and not stats.discrete_pass
    for patches in ((0, 0), (2, 0), (-1,), (4,), (True,)):
        with pytest.raises(ValueError):
            solve_poisson(problem, mesh, patches=patches, operator=network)
    with pytest.raises(ValueError):
        solve_poisson(problem, mesh, patches=(0,))
    with pytest.raises(ValueError):
        solve_poisson(problem, mesh, patches=(), operator=network)
    with pytest.raises(ValueError):
        solve_poisson(problem, mesh, patches=(), materials=(1.0, 1.0, 1.0, 0.0))
    for other in (P1Mesh(1.0, 15), P1Mesh(1.0, 16, "left")):
        with pytest.raises(ValueError):
            solve_poisson(problem, other, patches=(0,), operator=network)
    with pytest.raises(ValueError):
        solve_heat(u, 1.0, horizon=1.0, steps=7, intervals=2, patches=())
    with pytest.raises(ValueError):
        solve_poisson(problem, mesh, patches=(), fluxes=(("top", 0.0), ("top", 0.0)))


@pytest.mark.numerical
def test_darcy_serial_materials(network: PatchNetwork) -> None:
    mesh = P1Mesh(1.0, 32)
    nonlinear = tuple(i for i in range(16) if i % 4 in (1, 2))

    def exact(x: float, y: float) -> float:
        if x <= 0.25:
            return 1.2 - 0.8 * x
        return 1.1 * exp(-0.8 * (min(x, 0.75) - 0.25)) - 0.1 - 0.8 * max(0.0, x - 0.75)

    for tiles in ((), nonlinear, (0, 6, 9), tuple(range(16))):
        field, info = solve_darcy(
            exact,
            mesh,
            nonlinear=nonlinear,
            patches=tiles,
            operator=network if tiles else None,
        )
        assert info.elements.discrete_pass
        assert info.elements.network_calls == int(bool(tiles))
        assert info.outward_flux == pytest.approx((-0.8, 0.8), abs=1e-10)
        assert field.values == pytest.approx(
            [exact(x, y) for x, y in mesh.vertices], abs=1e-10
        )
        assert info.elements.free == 33 * 31 - 49 * len(tiles)


@pytest.mark.numerical
def test_darcy_damping_and_failure(network: PatchNetwork) -> None:
    mesh = P1Mesh(1.0, 32)
    center = (5, 6, 9, 10)

    def signed(x: float, y: float) -> float:
        return 2.5 - 5 * x

    events = []
    field, info = solve_darcy(
        signed,
        mesh,
        nonlinear=center,
        patches=center,
        operator=network,
        progress=lambda phase, i, total: events.append((phase, i)),
    )
    assert min(info.damping) < 1 and info.elements.discrete_pass
    assert events[0] == ("assembling", 0)
    assert events[-1] == ("newton", len(info.damping))
    assert abs(field.at(0.5, 0.5)) < 1e-8
    assert abs(sum(info.outward_flux)) < 1e-10
    with pytest.raises(ArithmeticError, match="iteration limit"):
        solve_darcy(
            signed,
            mesh,
            nonlinear=center,
            patches=center,
            operator=network,
            max_steps=1,
        )
    for invalid in ((0, 0), (5, 3), (16,), (-1,), (True,)):
        with pytest.raises(ValueError):
            solve_darcy(signed, mesh, nonlinear=invalid, patches=())
    zero, checks = solve_darcy(
        lambda x, y: 0.0,
        mesh,
        nonlinear=tuple(range(16)),
        patches=center,
        operator=network,
    )
    assert checks.residuals == (0.0,) and not any(zero.values)
    plain, checks = solve_darcy(signed, mesh, nonlinear=(), patches=())
    assert plain.at(0.7, 0.3) == pytest.approx(-1.0)
    assert checks.outward_flux == pytest.approx((-5.0, 5.0))
