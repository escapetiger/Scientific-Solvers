"""Run the new operator inside the archived partition solvers without modifying them.

Load the archive as scientific_solvers and the product as src.scientific_solvers.
The public package itself never imports the archive. No evaluation data or
analytic solution evaluator participates in this adapter.
"""

import json
from time import perf_counter

import numpy as np
from scientific_solvers.coordinated_heat import solve_heat
from scientific_solvers.coordinated_poisson import solve_poisson
from scientific_solvers.coordinated_transport import initial_averages, solve_transport
from scientific_solvers.hybrid import Criterion
from scientific_solvers.strategy import physical
from scientific_solvers.trajectory import TrajectoryGate
from src.scientific_solvers.neural.response import SpectralResponse


def selected(root, family):
    desc = json.loads((root / "fit.json").read_text())[family]
    uid = desc["selected"]
    data = (root / f"{uid}.json").read_bytes()
    model = SpectralResponse.from_bytes(data, sha256=uid)
    if model.family != family or not any(
        t["seed"] == 1702 and t["width"] == desc["width"] and t["model"] == uid
        for t in desc["trials"]
    ):
        raise ValueError("Selected model has the wrong family, width or seed")
    return model


def provider(model, p, *, unavailable=False):
    """Use only the supplied physical input modes, local sites and requested times."""

    def available():
        if unavailable:
            raise RuntimeError("Injected unavailable neural proposal")

    def rectangle(_region, points, times=None):
        available()
        xy = np.asarray(points) / [p["L"], 1.0]
        m = np.arange(1, 3)
        basis = np.sin(np.pi * xy[:, :1] * m) * np.sin(np.pi * xy[:, 1:])
        boundary = np.any((xy <= 2e-14) | (xy >= 1 - 2e-14), axis=1)
        basis[boundary] = 0.0
        lam = np.pi**2 * (1 + (m / p["L"]) ** 2)
        weight = p["A"] * np.array([1.0, p["beta"]])
        frequency = lam * p["kappa"]
        if times is None:
            force = weight * lam
            values = basis @ (force * model.gain(frequency)[:, 0]) + p["b"]
            return tuple(values.tolist())
        gain = model.gain(np.outer(times, frequency))[:, :, 0]
        return ((gain * weight) @ basis.T + p["b"]).copy(order="C")

    def transport(_region, edges, ids, times):
        available()
        # The input profile is exactly band-limited to three harmonics.
        # The extra condition amplitude is additive and is never scaled by A.
        v = initial_averages(p)
        n = len(v)
        if len(edges) != n + 1 or edges[-1] != p["L"]:
            raise ValueError("Incompatible transport grid")
        m = np.arange(1, 4)
        spectrum = np.fft.rfft(v, norm="forward")
        if np.max(np.abs(spectrum[4:])) > 1e-12:
            raise ValueError("Unexpected input outside benchmark spectrum")
        angle = np.outer(m, ids) * (2 * np.pi / n)
        gain = model.gain(np.outer(times, m) * (p["c"] / p["L"]))
        factors = (gain[..., 0] + 1j * gain[..., 1]) * spectrum[1:4]
        values = spectrum[0].real + 2 * (
            factors.real @ np.cos(angle) - factors.imag @ np.sin(angle)
        )
        return values.copy(order="C")

    return transport if model.family == "transport" else rectangle


def pack(field):
    if field is None:
        return None
    return dict(
        times=[],
        coordinates=list(map(list, field.coordinates)),
        triangles=list(map(list, field.triangles)),
        values=[list(field.values)],
    )


def run(family, parameters, method, model, cutoff, *, intervention=None):
    """Execute one query. No cohort label, reference, error or membership is an argument."""
    start = perf_counter()
    p = physical(family, parameters)
    if intervention not in (None, "reject", "recover", "exhaust", "cancel", "timeout"):
        raise ValueError("Invalid intervention")
    classical = method == "classical"
    if not classical and model.family != family:
        raise ValueError("Wrong predictor family")
    unavailable = intervention in ("reject", "recover", "exhaust")
    loss = intervention in ("recover", "exhaust")
    exhaust = intervention == "exhaust"
    options = dict(
        predict=None if classical else provider(model, p, unavailable=unavailable),
        seconds=1e-30 if intervention == "timeout" else 30.0,
        cancel=lambda: intervention == "cancel",
    )
    if family == "poisson":
        result, status = solve_poisson(
            p,
            method,
            **options,
            criterion=Criterion(cutoff, 64) if cutoff is not None else None,
            fail_block=1 if loss else None,
            fallback_iterations=1 if exhaust else 1000,
        )
        field = pack(result)
    else:
        gate = TrajectoryGate(family, cutoff) if cutoff is not None else None
        if family == "heat":
            field, status = solve_heat(
                p,
                method,
                **options,
                gate=gate,
                fail_block_step=1 if loss else None,
                fallback_iterations=1 if exhaust else 1000,
            )
        else:
            field, status = solve_transport(
                p,
                method,
                **options,
                gate=gate,
                fail_correction_step=1 if loss else None,
                fail_fallback_step=1 if exhaust else None,
            )
    elapsed = perf_counter() - start
    return dict(
        family=family,
        method=method,
        intervention=intervention,
        execution=status,
        wall_seconds=elapsed,
        field=field,
        model_sha256=None if classical else model.fingerprint,
    )
