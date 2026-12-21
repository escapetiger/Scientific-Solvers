"""Prediction accuracy, field ownership and failure cases for learned multipliers."""

from dataclasses import replace
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import Inputs, Problem, Solution, make_mesh, solve
from scientific_solvers.neural.propagation import (
    PeriodicP1,
    dirichlet,
    transport_cells,
    transport_p1,
)
from scientific_solvers.neural.response import SpectralResponse, fit_response


@cache
def learned(family: str) -> SpectralResponse:
    # Only train the short transfer. No weight file or experiment state is needed.
    if family == "poisson":
        x = np.linspace(13, 40, 257)
        return fit_response(family, x, 1 / x[:, None])
    if family == "heat":
        x = np.linspace(0.01, 0.5, 160)
        return fit_response(family, x, np.exp(-x)[:, None])
    phase = np.linspace(-0.25, 0.25, 256)
    angle = -2 * np.pi * phase
    return fit_response(family, phase, np.column_stack((np.cos(angle), np.sin(angle))))


@pytest.mark.parametrize("family", ["poisson", "heat", "transport"])
def test_response_has_numeric_detached_checkpoint(family: str) -> None:
    model = learned(family)
    data = model.to_bytes()
    restored = SpectralResponse.from_bytes(data, sha256=model.fingerprint)
    assert restored.fingerprint == sha256(data).hexdigest()
    for weights in (restored.slopes, restored.centers, restored.readout):
        assert weights.dtype == np.float64 and weights.flags.c_contiguous
        with pytest.raises(ValueError):
            weights.setflags(write=True)
    arg = np.linspace(0.125, 15.0, 66000).reshape(-1, 2)
    result = restored.gain(arg)
    assert result.shape == (*arg.shape, 2 if family == "transport" else 1)
    np.testing.assert_array_equal(result, model.gain(arg))
    assert not np.shares_memory(result, arg)
    with pytest.raises(ValueError):
        SpectralResponse.from_bytes(data, sha256="0" * 64)
    with pytest.raises(ValueError):
        SpectralResponse.from_bytes(data + b"x", sha256=sha256(data + b"x").hexdigest())
    with pytest.raises(ValueError):
        replace(model, readout=model.readout[:-1])
    with pytest.raises(ValueError):
        replace(model, centers=np.full_like(model.centers, np.nan))


def test_training_rejects_bad_data_and_preserves_input_pairs() -> None:
    z = np.linspace(0.025, 0.22, 34)
    y = np.column_stack((np.cos(2 * np.pi * z), -np.sin(2 * np.pi * z)))
    pairs = y.copy()
    model = fit_response("transport", z, y)
    assert np.array_equal(y, pairs)
    assert model.fingerprint == fit_response("transport", -z, y * [1, -1]).fingerprint
    assert model.fingerprint != fit_response("transport", z, y, seed=8).fingerprint
    with pytest.raises(ValueError):
        fit_response("transport", z, y[:, 0])
    with pytest.raises(ValueError):
        fit_response("transport", z * 2, y)
    with pytest.raises(ValueError):
        fit_response("poisson", -z, y[:, 0:1])
    with pytest.raises(ValueError):
        fit_response("heat", z * 3, y[:, 0:1])
    with pytest.raises(ValueError):
        fit_response("heat", np.ones_like(z) / 4, y[:, 0:1])
    with pytest.raises(ValueError):
        fit_response("unavailable", z, y)
    with pytest.raises(ValueError):
        fit_response("transport", z, y, width=True)
    with pytest.raises(ValueError):
        fit_response("transport", z, y, width=65)
    with pytest.raises(ValueError):
        model.gain([np.nan])
    with pytest.raises(ValueError):
        model.gain([1j])
    with pytest.raises(ValueError):
        model.gain([])
    w = np.zeros_like(model.readout)
    w[0, 0] = -4
    with pytest.raises(ArithmeticError, match="phase"):
        replace(model, readout=w).gain([0.25])


@pytest.mark.numerical
def test_multiplier_limits_and_composition_away_from_training() -> None:
    z = np.geomspace(1e-4, 2e5, 501)
    p = learned("poisson")
    assert np.max(np.abs(p.gain(z)[:, 0] * z - 1)) < 2e-6
    np.testing.assert_array_equal(p.gain(z * 8) * 8, p.gain(z))
    with pytest.raises(ValueError):
        p.gain(0.0)
    heat = learned("heat")
    hz = heat.gain(z)[:, 0]
    assert np.all((hz >= 0) & (hz <= 1))
    np.testing.assert_allclose(hz, np.exp(-z), atol=2e-7, rtol=0.0)
    assert heat.gain(0.0)[0] == 1
    with pytest.raises(ValueError):
        heat.gain(-1.0)
    phase = np.linspace(-10.5, 10.5, 3501)
    re, im = learned("transport").gain(phase).T
    np.testing.assert_allclose(re**2 + im**2, 1.0, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        re + 1j * im, np.exp(-2j * np.pi * phase), atol=1e-7, rtol=0
    )


@pytest.mark.numerical
@pytest.mark.parametrize("family", ["poisson", "heat"])
def test_unseen_rectangle_harmonics(family: str) -> None:
    # New aspect ratio and nontrivial modes on both axes with a nonzero trace.
    x = np.arange(48)[:, None] / 47
    y = np.arange(33)[None, :] / 32
    u = np.sin(3 * np.pi * x) * np.sin(4 * np.pi * y)
    u[[0, -1]] = 0
    u[:, [0, -1]] = 0
    lam = np.pi**2 * ((3 / 1.49) ** 2 + (4 / 0.85) ** 2)
    dims = (1.49, 0.85)
    times = np.array([0.0, 0.0625, 0.125, 0.25])
    model = learned(family)
    b = 0.47
    if family == "heat":
        result = dirichlet(
            model, u + b, kappa=0.193, lengths=dims, trace=b, times=times
        )
        np.testing.assert_array_equal(result[0], u + b)
        target = b + np.exp(-0.193 * times[:, None, None] * lam) * u
    else:
        result = dirichlet(model, u * lam, kappa=0.27, lengths=dims, trace=b)
        target = b + u[None, :, :] / 0.27
    assert np.max(np.abs(result - target)) < 2e-6
    assert np.all(result[:, [0, -1]] == b) and np.all(result[:, :, [0, -1]] == b)
    with pytest.raises(ValueError):
        dirichlet(model, u, kappa=0.0, lengths=dims)
    with pytest.raises(ValueError):
        dirichlet(model, u, kappa=1.0, lengths=dims, trace=b, times=[1.0])


@pytest.mark.numerical
@pytest.mark.parametrize("n", [63, 64])
def test_periodic_average_response_preserves_mass_and_direction(n: int) -> None:
    x = (np.arange(n) + 0.5) / n
    times = np.array([0.0, 0.0625, 0.125, 0.25, 3.2])
    for c in (-2.0, 0.0, 1.5):
        phase = 6 * np.pi * (x - c * times[:, None] / 1.3 - 0.17)
        exact = 0.36 + 1.23 * np.sinc(3 / n) * np.sin(phase)
        field = transport_cells(
            learned("transport"), exact[0], speed=c, length=1.3, times=times
        )
        np.testing.assert_array_equal(field[0], exact[0])
        np.testing.assert_allclose(field, exact, rtol=0, atol=2e-7)
        np.testing.assert_allclose(field.mean(axis=1), 0.36, rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        transport_cells(learned("poisson"), x, speed=1.0, length=1.0, times=times)
    with pytest.raises(ValueError):
        transport_cells(
            learned("transport"), x, speed=1.0, length=1.0, times=[1.0, 1.0]
        )


@pytest.mark.numerical
def test_p1_projection_against_exactly_integrated_time_shift() -> None:
    # Independently solve the dense P1 mass problem with quadrature split
    # at all shifted input corners. The model never reads these values.
    values = np.array([0.0, 1.0, -0.8, 0.1, -0.3, 1.3, 0.0])
    n = len(values) - 1
    t = 0.131
    inputs = np.linspace(0, 1, n + 1)
    for factor in (1, 4):
        grid = np.linspace(0, 1, n * factor + 1)
        edges = np.unique(np.r_[grid, (inputs + t) % 1])
        half = np.diff(edges) / 2
        q = (edges[:-1] + half)[:, None] + half[:, None] * np.array([-1, 1]) / np.sqrt(
            3.0
        )
        points = q.ravel()
        w = np.repeat(half, 2)
        reference = np.interp((points - t) % 1.0, inputs, values)
        eye = np.eye(len(grid) - 1)
        basis = np.column_stack(
            [np.interp(points, grid, np.r_[row, row[0]]) for row in eye]
        )
        best = np.linalg.solve((basis.T * w) @ basis, basis.T @ (w * reference))
        field = transport_p1(
            learned("transport"),
            values,
            speed=1.0,
            length=1.0,
            times=[0, t, 1],
            refinement=factor,
        )
        np.testing.assert_array_equal(field[0, ::factor], values)
        np.testing.assert_array_equal(field[0], field[-1])
        np.testing.assert_allclose(
            field[:, :-1].mean(axis=1), values[:-1].mean(), rtol=0, atol=1e-13
        )
        error = np.linalg.norm(np.sqrt(w) * (basis @ field[1, :-1] - reference))
        floor = np.linalg.norm(np.sqrt(w) * (basis @ best - reference))
        assert floor <= error + 1e-14 and error - floor < 2e-6
    with pytest.raises(ValueError):
        transport_p1(
            learned("transport"), values[:-1], speed=1.0, length=1.0, times=[0.1]
        )


def test_standard_solver_keeps_initial_and_metadata(tmp_path: Path) -> None:
    p = Problem("advection", parameters={"beta": -1.6}, bounds=((-1.0, 1.0),), end=0.25)
    mesh = make_mesh(p.bounds, 64)
    u = np.sin(np.pi * mesh.points[:, 0])
    provider = PeriodicP1(learned("transport"))
    result = solve(
        p, mesh, method="neural", inputs=Inputs(u[:, None]), operator=provider, frames=5
    )
    assert result.diagnostics["operator"] == provider.response.fingerprint
    np.testing.assert_array_equal(result.values[0, :, 0], u)
    np.testing.assert_allclose(
        result.values[-1, :, 0], np.sin(np.pi * (mesh.points[:, 0] + 0.4)), atol=0.002
    )
    dest = tmp_path / "field.npz"
    result.save(dest)
    restored = Solution.load(dest)
    np.testing.assert_array_equal(restored.values, result.values)
    with pytest.raises(ValueError, match="uniform"):
        solve(
            p,
            make_mesh(p.bounds, 32, kind="unstructured"),
            method="neural",
            operator=provider,
        )
    with pytest.raises(ValueError, match="periodic"):
        solve(replace(p, boundary="outflow"), mesh, method="neural", operator=provider)
    with pytest.raises(ValueError, match="endpoint"):
        solve(p, mesh, method="neural", operator=provider, inputs=Inputs(mesh.points))


@pytest.mark.numerical
def test_resolution_uses_jumps_and_rejects_an_inadequate_budget() -> None:
    from scientific_solvers.orchestrators import transport_resolution

    n = 64
    constant = np.ones(n + 1)
    assert transport_resolution(constant, length=1.0, limit=0.05, gain_error=0.001) == (
        1,
        0.001,
    )
    rough = (-1.0) ** np.arange(n + 1)
    factor, estimate = transport_resolution(
        rough, length=1.5, limit=0.05, gain_error=0.001
    )
    assert factor == 8 and estimate < 0.05
    assert (factor, estimate) == transport_resolution(
        3 * rough, length=1.0, limit=0.05, gain_error=0.001
    )
    with pytest.raises(ValueError, match="budget"):
        transport_resolution(
            rough, length=1.0, limit=0.05, gain_error=0.001, max_refinement=factor - 1
        )
    with pytest.raises(ValueError, match="budget"):
        transport_resolution(rough, length=1.0, limit=0.05, gain_error=0.06)
    for values in (np.zeros(n + 1), constant * 1e-13, constant[:-1] + np.arange(n)):
        with pytest.raises(ValueError):
            transport_resolution(values, length=1.0, limit=0.05, gain_error=0.001)
    with pytest.raises(ValueError, match="nonnegative"):
        transport_resolution(rough, length=1.0, limit=0.05, gain_error=-1.0)
    # Every translated interior corner is halfway through an output cell.
    offset = 0.5 / (n * factor)
    pred = transport_p1(
        learned("transport"),
        rough,
        speed=1.0,
        length=1.0,
        times=[offset],
        refinement=factor,
    )
    # A two-point Gauss rule on the twice finer grid integrates the squared difference.
    pts = (
        np.arange(2 * n * factor)[:, None]
        + 0.5
        + np.array([-1.0, 1.0]) / (2 * np.sqrt(3))
    ) / (2 * n * factor)
    actual = np.interp(pts, np.linspace(0, 1, n * factor + 1), pred[0])
    truth = np.interp((pts - offset) % 1, np.linspace(0, 1, n + 1), rough)
    assert np.linalg.norm(actual - truth) / np.linalg.norm(truth) <= estimate


def test_extreme_period_or_spectrum_fails_before_allocation() -> None:
    from scientific_solvers import transport_resolution

    model = learned("transport")
    v = [0.0, 1.0, 0.0]
    with pytest.raises(ArithmeticError, match="fractional phase"):
        transport_p1(model, v, speed=2**52, length=1.0, times=[1])
    with pytest.raises(ArithmeticError):
        transport_cells(model, v, speed=1e308, length=0.1, times=[2])
    with pytest.raises(ValueError, match="index range"):
        transport_p1(model, v, speed=1.0, length=1.0, times=[0], refinement=10**30)
    with pytest.raises(ValueError, match="index range"):
        transport_resolution(
            v, length=1.0, limit=0.05, gain_error=0, max_refinement=10**400
        )
    with np.errstate(over="raise"):
        assert transport_resolution(
            [1e308, 1e308, 1e308], length=1e308, limit=0.05, gain_error=0
        ) == (1, 0.0)


@pytest.mark.numerical
@pytest.mark.parametrize("family", ["poisson", "heat", "transport"])
def test_parameterized_product_examples(family: str) -> None:
    from examples.parameterized import QUERIES, TIMES, finite_elements, predict

    p = QUERIES[family]
    actual, steps = finite_elements(family, p)
    prediction = predict(learned(family), p)
    if family == "transport":
        assert steps >= 4 and steps % 4 == 0
        # Exact projection of each shifted sine onto the same P0 grid.
        t = np.array(TIMES)
        xi = (np.arange(512) + 0.5) / 512
        angle = 2 * np.pi * (xi - p["phase"] - t[:, None] * p["c"] / p["L"])
        target = p["A"] * (
            np.sinc(1 / 512) * np.sin(angle)
            + p["beta"] * np.sinc(2 / 512) * np.sin(2 * angle)
        ) + p["gamma"] * np.sinc(3 / 512) * np.sin(3 * angle)
        np.testing.assert_allclose(actual.mean(axis=1), 0, atol=1e-12)
    else:
        assert steps == (64 if family == "heat" else 0)
        x = np.pi * np.arange(33) / 32
        modes = np.arange(1, 3)
        waves = np.sin(np.outer(modes, x))[:, :, None] * np.sin(x)
        coeff = p["A"] * np.array([[1.0, p["beta"]]])
        if family == "poisson":
            coeff /= p["kappa"]
        else:
            lam = np.pi**2 * (1 + (modes / p["L"]) ** 2)
            coeff = coeff * np.exp(-p["kappa"] * np.outer(TIMES, lam))
        target = p["b"] + coeff @ waves.reshape(2, -1)
    np.testing.assert_allclose(prediction, target, rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(
        actual, target, rtol=0.0, atol=5e-6 if family == "transport" else 0.003
    )


def test_parameterized_example_rejects_untrusted_model(tmp_path: Path) -> None:
    from examples.parameterized import FINGERPRINTS, checkpoint

    uid = FINGERPRINTS["transport"]
    (tmp_path / f"{uid}.json").write_bytes(learned("transport").to_bytes())
    with pytest.raises(ValueError):
        checkpoint(tmp_path, "transport")
