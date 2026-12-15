"""Signed periodic finite-volume control with duplicated neural halo checks."""

import math
from collections.abc import Callable
from typing import Any

from scientific_solvers import dataset as ds
from scientific_solvers.contracts import Execution
from scientific_solvers.strategy import InterruptedQuery, Trace, in_domain, physical
from scientific_solvers.trajectory import Suffix, TrajectoryGate

type TransportPredictor = Callable[
    [int, tuple[float, ...], tuple[int, ...], tuple[float, ...]], object
]
N = 512
HALF = N // 2
_END = 0.25
_ALL = tuple(range(N))
_HALOS = ((N - 1, *range(HALF + 1)), (*range(HALF - 1, N), 0))


def step_count(p: dict[str, float], steps: int | None = None) -> int:
    """Round upward in multiples of four and check the actual floating CFL."""
    h = p["L"] / N
    scale = abs(p["c"]) * _END / h if h > 0 else math.inf
    if not math.isfinite(scale) or scale <= 0 or scale > 4096:
        raise ValueError("Invalid transport scales")
    minimum = max(4, 4 * math.ceil(scale / 2))
    while abs(p["c"]) * (_END / minimum) / h > 0.5:
        minimum += 4
    if steps is None:
        steps = minimum
    if (
        type(steps) is not int
        or steps < minimum
        or steps % 4
        or steps > 8192
        or not 0 < abs(p["c"]) * (_END / steps) / h <= 0.5
    ):
        raise ValueError("Need aligned steps with CFL in (0,0.5]")
    return steps


def initial_averages(p: dict[str, float]) -> Any:
    """Project the supplied initial waveform on uniform P0 cells."""
    import numpy as np

    theta = math.tau * ((np.arange(N) + 0.5) / N - p["phase"])
    return p["A"] * (
        np.sinc(1 / N) * np.sin(theta) + p["beta"] * np.sinc(2 / N) * np.sin(2 * theta)
    ) + p["gamma"] * np.sinc(3 / N) * np.sin(3 * theta)


def _query(
    predict: TransportPredictor,
    j: int,
    edges: tuple[float, ...],
    ids: tuple[int, ...],
    times: tuple[float, ...],
) -> Any:
    import numpy as np

    values = predict(j, edges, ids, times)
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or (
            values.shape != (len(times), len(ids))
            or not values.flags.owndata
            or not values.flags.c_contiguous
        )
    ):
        raise ValueError("Need owned contiguous CPU float64 cell averages [time,cell]")
    return values


def _forecast(
    predict: TransportPredictor,
    edges: tuple[float, ...],
    steps: int,
    c: float,
    trace: Trace,
    partitioned: bool,
) -> tuple[Any, Any, Any]:
    import numpy as np

    with trace.stages.stage("inference"):
        times = tuple((j + 0.5) * (_END / steps) for j in range(steps))
        if partitioned:
            a, b = (
                _query(predict, j, edges, ids, times) for j, ids in enumerate(_HALOS)
            )
        else:
            global_values = _query(predict, 0, edges, _ALL, times)
    with trace.stages.stage("exchange"), np.errstate(over="ignore", invalid="ignore"):
        if partitioned:
            # Both regions predict the two interface faces independently.
            left = 0.5 * c * (a[:, :-1] + a[:, 1:])
            right = 0.5 * c * (b[:, :-1] + b[:, 1:])
            jump = np.maximum(
                np.abs(left[:, -1] - right[:, 0]), np.abs(right[:, -1] - left[:, 0])
            )
            halo = np.maximum(
                np.max(np.abs(a[:, -2:] - b[:, :2]), axis=1),
                np.max(np.abs(b[:, -2:] - a[:, :2]), axis=1),
            )
            faces = np.concatenate((left[:, 1:], right[:, 1:]), axis=1)
            faces[:, HALF - 1] = 0.5 * (left[:, -1] + right[:, 0])
            faces[:, -1] = 0.5 * (right[:, -1] + left[:, 0])
        else:
            faces = 0.5 * c * (global_values + np.roll(global_values, -1, axis=1))
            jump = np.zeros(steps)
            halo = np.zeros(steps)
        valid = np.isfinite(faces).all(axis=1) & (jump <= 1e-10) & (halo <= 1e-10)
        trace.evidence.update(
            partitioned=partitioned,
            invalid_pairs=int((~valid).sum()),
            max_face_jump=float(jump.max()) if np.isfinite(jump).all() else None,
            max_halo_jump=float(halo.max()) if np.isfinite(halo).all() else None,
        )
    return faces, valid, jump


def _change(flux: Any, ratio: float) -> Any:
    import numpy as np

    # Positive face orientation points to the right for either sign of c.
    return ratio * (np.roll(flux, 1) - flux)


def _filtered_flux(
    old: Any, upwind: Any, proposal: Any, ratio: float
) -> tuple[Any, float, float]:
    """Bound discrete energy by scaling the flux deviation from upwind."""
    import numpy as np

    low = old + _change(upwind, ratio)
    diff = proposal - upwind
    delta = _change(diff, ratio)
    energy = float(old @ old)
    if energy <= 1e-24 or not np.isfinite(delta).all():
        raise ArithmeticError("Invalid transport flux or norm")
    aa = float(delta @ delta)
    ab = float(low @ delta)
    spare = max(0.0, energy - float(low @ low))
    if not all(map(math.isfinite, (aa, ab, spare))):
        raise ArithmeticError("Non-finite flux filter")
    theta = 1.0
    if aa > 0.0 and aa + 2 * ab > spare:
        discriminant = math.hypot(ab, math.sqrt(aa) * math.sqrt(spare))
        root = spare / (ab + discriminant) if ab > 0 else (discriminant - ab) / aa
        theta = max(0.0, min(1.0, root))
    return upwind + theta * diff, theta, math.sqrt(aa / energy)


def _bounded_flux(
    old: Any, right: Any, c: float, ratio: float, upwind: Any, neural: Any
) -> Any:
    """One local Lax-Wendroff flux correction with a bounded neural remainder."""
    import numpy as np

    central = 0.5 * c * ((1 + c * ratio) * old + (1 - c * ratio) * right)
    if neural is None:
        return central
    radius = 0.25 * np.abs(upwind - central)
    return central + np.clip(neural - central, -radius, radius)


def _advance(old: Any, flux: Any, ratio: float, partitioned: bool) -> Any:
    """Use one frozen face array for both subdomains. Never mutate old."""
    import numpy as np

    if not partitioned:
        return old + _change(flux, ratio)
    new = np.empty_like(old)
    for begin, end in ((0, HALF), (HALF, N)):
        new[begin] = old[begin] + ratio * (flux[begin - 1] - flux[begin])
        new[begin + 1 : end] = old[begin + 1 : end] + ratio * (
            flux[begin : end - 1] - flux[begin + 1 : end]
        )
    return new


def _pack(edges: tuple[float, ...], frames: list[list[float]]) -> ds.Record:
    return {"edges": list(edges), "values": frames, "times": ds.TIMES[: len(frames)]}


def _integrate(
    p: dict[str, float],
    edges: tuple[float, ...],
    steps: int,
    controller: Suffix,
    predict: TransportPredictor | None,
    fail_correction_step: int | None,
    fail_fallback_step: int | None,
    probe: bool,
) -> ds.Record | None:
    import numpy as np

    trace = controller.trace
    partitioned = trace.method not in ("no_partition", "corrected", "classical")
    c = p["c"]
    dt = _END / steps
    h = p["L"] / N
    ratio = dt / h
    first = initial_averages(p)
    old = first
    mass = h * float(old.sum())
    energy0 = energy = h * float(old @ old)
    if not math.isfinite(energy0) or energy0 <= 1e-24:
        raise ArithmeticError("Invalid initial energy")
    frames = [first.tolist()]
    checkpoints = [0.0]
    ratios = [1.0]
    attempts: list[ds.Record] = []
    integrated: Any = np.zeros(N, dtype=np.float64)
    facts = trace.evidence
    facts.update(
        steps=steps,
        dt=dt,
        cfl=abs(c) * dt / h,
        velocity=c,
        attempts=attempts,
        committed=0,
        partial_values=frames,
        checkpoint_times=checkpoints,
        initial_mass=mass,
        energy_ratios=ratios,
        partitioned=partitioned,
    )
    forecast = None
    valid = None
    jump = None
    if predict is not None:
        try:
            forecast, valid, jump = _forecast(
                predict, edges, steps, c, trace, partitioned
            )
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            if trace.method == "corrected" or probe:
                raise
            facts["prediction_error"] = str(exc)
    total = 0.0
    max_drift = 0.0
    max_growth = 0.0
    max_conservation = 0.0
    integrated_weight = 0.0
    for step in range(1, steps + 1):
        trace.check()
        with trace.stages.stage("old_state_flux"):
            right = np.roll(old, -1)
            upwind = c * (old if c > 0 else right)
        neural = (
            forecast[step - 1]
            if forecast is not None and valid is not None and valid[step - 1]
            else None
        )
        if trace.method == "corrected" and neural is None:
            raise ValueError("Invalid global midpoint proposal")
        while True:
            trace.check()
            mode = controller.mode
            record: ds.Record = {"step": step, "mode": mode, "committed": False}
            attempts.append(record)
            ok = True
            theta = 0.0
            reason = "Rejected periodic flux"
            if mode == "proposal" and neural is None:
                ok = False
                record["jump"] = (
                    float(jump[step - 1])
                    if jump is not None and np.isfinite(jump[step - 1])
                    else None
                )
                reason = "Non-finite or inconsistent shared face"
            if ok:
                try:
                    with (
                        trace.stages.stage(mode),
                        np.errstate(over="raise", invalid="raise"),
                    ):
                        if mode == "proposal":
                            flux, theta, defect = _filtered_flux(
                                old, upwind, neural, ratio
                            )
                            total += defect
                            if not math.isfinite(total):
                                raise ArithmeticError("Invalid trajectory defect")
                            facts["score"] = total
                            record.update(score=total, theta=theta)
                            ok = probe or controller.reliable(total)
                            reason = "Outside support, disabled direct route or excessive trajectory defect"
                        elif mode == "correction":
                            warm = neural if trace.method != "cold_correction" else None
                            bounded = _bounded_flux(old, right, c, ratio, upwind, warm)
                            flux, theta, _ = _filtered_flux(old, upwind, bounded, ratio)
                            record.update(theta=theta, warm=warm is not None)
                        else:
                            flux = upwind
                        if ok:
                            candidate = _advance(
                                old, flux, ratio, partitioned and mode != "fallback"
                            )
                            if (
                                mode == "correction" and step == fail_correction_step
                            ) or (mode == "fallback" and step == fail_fallback_step):
                                candidate[HALF] += 0.25
                                record["injected"] = True
                except ArithmeticError as exc:
                    ok = False
                    reason = str(exc)
            if ok:
                with trace.stages.stage("diagnostic"):
                    new_energy = h * float(candidate @ candidate)
                    drift = abs(h * float(candidate.sum()) - mass)
                    growth = new_energy - energy
                    # Check the two block balances against the same seam and midpoint flux.
                    left_balance = abs(
                        h * float((candidate[:HALF] - old[:HALF]).sum())
                        + dt * float(flux[HALF - 1] - flux[-1])
                    )
                    ok = (
                        math.isfinite(new_energy)
                        and drift <= 1e-12
                        and growth <= 1e-12
                        and left_balance <= 1e-12
                    )
                    if all(map(math.isfinite, (growth, drift, left_balance))):
                        record.update(
                            mass_drift=drift,
                            energy_growth=growth,
                            left_balance=left_balance,
                        )
                    reason = "Conservation or stability failure"
                if ok:
                    trace.check()
                    integrated += dt * flux
                    if mode == "proposal":
                        integrated_weight += theta
                    max_drift = max(max_drift, drift)
                    max_growth = max(max_growth, growth)
                    max_conservation = max(max_conservation, left_balance)
                    old = candidate
                    energy = new_energy
                    record["committed"] = True
                    facts.update(
                        committed=step,
                        max_mass_drift=max_drift,
                        max_energy_growth=max_growth,
                        max_block_imbalance=max_conservation,
                    )
                    if step in (steps // 4, steps // 2, steps):
                        frames.append(old.tolist())
                        checkpoints.append(ds.TIMES[len(checkpoints)])
                        ratios.append(energy / energy0)
                    break
            record["reason"] = reason
            if probe or not controller.reject(step, reason):
                return None
    with trace.stages.stage("diagnostic"):
        residual = float(
            np.max(np.abs(h * (old - first) + integrated - np.roll(integrated, 1)))
        )
        if not math.isfinite(residual) or residual > 1e-12:
            raise ArithmeticError("Integrated cell balance failed")
        facts.update(
            cell_balance=residual,
            interface_transfers=[float(integrated[HALF - 1]), float(integrated[-1])],
            mean_proposal_weight=integrated_weight / steps,
        )
    if not probe:
        controller.complete(steps)
    return _pack(edges, frames)


def _run(
    p: dict[str, float],
    method: str,
    predict: TransportPredictor | None,
    gate: TrajectoryGate | None,
    steps: int | None,
    seconds: float,
    cancel: Callable[[], bool],
    fail_correction_step: int | None,
    fail_fallback_step: int | None,
    probe: bool,
) -> tuple[ds.Record | None, Execution]:
    trace = Trace("transport", method, seconds=seconds, cancel=cancel)
    params = physical("transport", p)
    count = step_count(params, steps)
    if method != "classical" and count != step_count(params):
        raise ValueError("The operator comparison requires the declared CFL grid")
    if method != "classical" and predict is None:
        raise ValueError("Missing transport provider")
    for step in (fail_correction_step, fail_fallback_step):
        if step is not None and (type(step) is not int or not 1 <= step <= count):
            raise ValueError("Invalid fault step")
    supported = in_domain("transport", params)
    controller = None if method == "neural" else Suffix(trace, gate, supported)
    if probe:
        if not supported:
            raise ValueError("Calibration probe requires ID inputs")
        trace.evidence["calibration_probe"] = True
    try:
        trace.check()
        edges = tuple(params["L"] * i / N for i in range(N + 1))
        if controller is None:
            import numpy as np

            assert predict is not None
            with trace.stages.stage("inference"):
                values = _query(predict, 0, edges, _ALL, tuple(ds.TIMES))
                if not np.isfinite(values).all():
                    raise ArithmeticError("Non-finite transport prediction")
                field: ds.Record | None = _pack(edges, values.tolist())
        else:
            field = _integrate(
                params,
                edges,
                count,
                controller,
                predict if method != "classical" else None,
                fail_correction_step,
                fail_fallback_step,
                probe,
            )
        trace.check()
    except InterruptedQuery as stop:
        return None, trace.finish(stop.status, "Stopped transport trajectory")
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        return None, trace.finish("FAILED", str(exc))
    if field is None:
        return None, trace.finish(
            "FAILED", "Transport step exhausted its recovery budget"
        )
    trace.evidence.pop("partial_values", None)
    return field, trace.finish("SUCCESS", "Four P0 checkpoints exported")


def solve_transport(
    p: dict[str, float],
    method: str,
    *,
    predict: TransportPredictor | None = None,
    gate: TrajectoryGate | None = None,
    steps: int | None = None,
    seconds: float = 30.0,
    cancel: Callable[[], bool] = lambda: False,
    fail_correction_step: int | None = None,
    fail_fallback_step: int | None = None,
) -> tuple[ds.Record | None, Execution]:
    """CPU P0 averages on 512 cells with shared fluxes for signed transport.

    The provider receives region, all physical edges, ordered periodic indices
    including halos when requested, and physical times. Return separate owned
    C-contiguous float64 averages [time,cell] on CPU. The output owns lists.
    """
    return _run(
        p,
        method,
        predict,
        gate,
        steps,
        seconds,
        cancel,
        fail_correction_step,
        fail_fallback_step,
        False,
    )


def probe_transport(
    p: dict[str, float], predict: TransportPredictor
) -> tuple[ds.Record | None, Execution]:
    """Collect a full pre-gate trajectory for offline calibration only."""
    return _run(
        p,
        "hybrid",
        predict,
        TrajectoryGate("transport", None),
        None,
        30.0,
        lambda: False,
        None,
        None,
        True,
    )
