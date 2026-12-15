"""Heat trajectory control on 64 equal backward Euler intervals."""

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

from scientific_solvers import dataset as ds
from scientific_solvers._heat_fem import DT, STEPS, ImplicitHeat, N
from scientific_solvers.contracts import Execution
from scientific_solvers.p1 import Coordinates, Triangles, canonical_grid
from scientific_solvers.strategy import InterruptedQuery, Trace, in_domain, physical
from scientific_solvers.trajectory import Suffix, TrajectoryGate

type HeatPredictor = Callable[[int, Coordinates, tuple[float, ...]], object]
_FRAMES = tuple(i * DT for i in range(1, STEPS + 1))


def _query(
    predict: HeatPredictor,
    j: int,
    xy: Coordinates,
    times: tuple[float, ...],
    length: float,
) -> Any:
    import numpy as np

    points = tuple((x * length, y) for x, y in xy)
    result = predict(j, points, times)
    if (
        type(result) is not np.ndarray
        or result.dtype != np.float64
        or result.shape != (len(times), len(points))
        or not result.flags.owndata
        or not result.flags.c_contiguous
    ):
        raise ValueError("Need owned contiguous CPU float64 heat frames [time,node]")
    return result


def _pack(xy: Coordinates, cells: Triangles, frames: list[list[float]]) -> ds.Record:
    return {
        "coordinates": [list(x) for x in xy],
        "triangles": [list(x) for x in cells],
        "times": ds.TIMES[: len(frames)],
        "values": frames,
    }


def _proposals(
    system: ImplicitHeat, predict: HeatPredictor, trace: Trace
) -> tuple[Any, list[ds.Record]]:
    """Evaluate absolute physical times together, then validate each pair separately."""
    np = system.np
    separate = trace.method not in ("no_partition", "corrected")
    xy = system.xy
    length = system.p["L"]
    with trace.stages.stage("inference"):
        if separate:
            fields = [
                _query(predict, j, tuple(xy[i] for i in ix), _FRAMES, length)
                for j, ix in enumerate(system.halves)
            ]
        else:
            fields = [_query(predict, 0, xy, _FRAMES, length)]
    with trace.stages.stage("exchange"):
        jumps = np.zeros(STEPS)
        bounds = np.zeros(STEPS)
        if separate:
            left, right = system.halves
            shared, ia, ib = np.intersect1d(left, right, return_indices=True)
            a, b = fields
            trace.evidence.update(shared_nodes=int(len(shared)), jump_tolerance=1e-10)
            weights = np.clip((np.array(xy)[shared, 0] - 0.375) / 0.25, 0.0, 1.0)
            joined = np.empty((STEPS, len(xy)), dtype=np.float64)
            joined[:, left] = a
            joined[:, right] = b
            with np.errstate(over="ignore", invalid="ignore"):
                jumps = np.max(np.abs(a[:, ia] - b[:, ib]), axis=1)
                joined[:, shared] = a[:, ia] * (1 - weights) + b[:, ib] * weights
        else:
            joined = fields[0]
        for local, ids in zip(
            fields, system.halves if separate else (range(len(xy)),), strict=True
        ):
            ix = np.flatnonzero(np.isin(ids, system.boundary))
            bounds = np.maximum(
                bounds, np.max(np.abs(local[:, ix] - system.p["b"]), axis=1)
            )
        valid = np.isfinite(joined).all(axis=1) & (jumps <= 1e-10) & (bounds <= 1e-10)
        checks: list[ds.Record] = [
            {
                "jump": float(j) if np.isfinite(j) else None,
                "boundary": float(b) if np.isfinite(b) else None,
                "joined": bool(ok),
            }
            for j, b, ok in zip(jumps, bounds, valid, strict=True)
        ]
    return joined, checks


def _integrate(
    system: ImplicitHeat,
    controller: Suffix,
    predict: HeatPredictor | None,
    fail_block_step: int | None,
    fallback_iterations: int,
    probe: bool,
) -> ds.Record | None:
    trace = controller.trace
    frames = [system.snapshot()]
    attempts: list[ds.Record] = []
    evidence = trace.evidence
    evidence.update(
        steps=STEPS,
        dt=DT,
        initial_energy=system.energy,
        attempts=attempts,
        committed=0,
        checkpoint_times=[0.0],
    )
    # Keep snapshots available if a stop interrupts this trajectory.
    evidence["partial_values"] = frames
    predicted = None
    checks: list[ds.Record] = []
    if predict is not None:
        try:
            predicted, checks = _proposals(system, predict, trace)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            if trace.method == "corrected" or probe:
                raise
            evidence["prediction_error"] = str(exc)
            checks = [{"joined": False} for _ in range(STEPS)]
        evidence["exchange"] = checks

    total = 0.0
    score = 0.0
    for step in range(1, STEPS + 1):
        trace.check()
        with trace.stages.stage("right_hand_side"):
            system.prepare()
        seed = (
            None
            if predicted is None or not checks[step - 1]["joined"]
            else predicted[step - 1]
        )
        if trace.method == "corrected" and seed is None:
            raise ValueError("Invalid global correction seed")
        while True:
            trace.check()
            mode = controller.mode
            record: ds.Record = {"step": step, "mode": mode, "committed": False}
            attempts.append(record)
            ok = True
            reason = "Numerical check failed"
            alpha = None
            try:
                if mode == "proposal":
                    if seed is None:
                        ok = False
                        reason = "Invalid prediction or inconsistent trace"
                    else:
                        with trace.stages.stage("projection"):
                            system.guess(seed)
                            alpha = system.project()
                        record["scale"] = alpha
                        ok = alpha is not None
                        reason = "Invalid energy projection"
                elif mode == "correction" and trace.method not in (
                    "corrected",
                    "no_partition",
                ):
                    warm = seed if trace.method != "cold_correction" else None
                    record["warm"] = warm is not None
                    with trace.stages.stage(mode):
                        work = system.strip_step(warm, fail=step == fail_block_step)
                    record["strip"] = work
                    ok = work["converged"] is True
                    reason = "Failed strip solve"
                else:
                    limit = (
                        256
                        if mode == "correction"
                        else fallback_iterations
                        if mode == "fallback"
                        else 1000
                    )
                    with trace.stages.stage(mode):
                        work = system.global_step(
                            seed if mode == "correction" else None, limit
                        )
                    record["global"] = work
                    ok = ds.number(work["ksp_reason"]) > 0
                    reason = "Failed global step"
            except system.P.Error as exc:
                ok = False
                reason = f"Native solver failure {exc}"
            trace.check()
            if ok:
                with trace.stages.stage("diagnostic"):
                    metrics = system.diagnostic()
                record["metrics"] = metrics
                ok = metrics["valid"] is True
                reason = "Energy or boundary check failed"
                if ok:
                    defect = ds.number(metrics["defect"])
                    if mode == "proposal":
                        assert alpha is not None
                        total += defect
                        score = max(score, total, abs(1 - alpha))
                        record["score"] = score
                        evidence["score"] = score
                        ok = probe or controller.reliable(score)
                        reason = "Outside support, disabled direct route or excessive trajectory defect"
                    else:
                        ok = defect <= 1e-9
                        reason = "Excessive backward Euler defect"
                if ok:
                    trace.check()
                    system.commit(ds.number(metrics["energy"]))
                    record["committed"] = True
                    evidence["committed"] = step
                    if step in (STEPS // 4, STEPS // 2, STEPS):
                        frames.append(system.snapshot())
                        evidence["checkpoint_times"] = ds.TIMES[: len(frames)]
                    break
            record["reason"] = reason
            if probe or not controller.reject(step, reason):
                return None
    if not probe:
        controller.complete(STEPS)
    return _pack(system.xy, system.cells, frames)


def _run(
    p: dict[str, float],
    method: str,
    predict: HeatPredictor | None,
    gate: TrajectoryGate | None,
    seconds: float,
    cancel: Callable[[], bool],
    fail_block_step: int | None,
    fallback_iterations: int,
    probe: bool,
) -> tuple[ds.Record | None, Execution]:
    trace = Trace("heat", method, seconds=seconds, cancel=cancel)
    params = physical("heat", p)
    if method != "classical" and predict is None:
        raise ValueError("Missing heat prediction provider")
    if (
        fail_block_step is not None
        and (type(fail_block_step) is not int or not 1 <= fail_block_step <= STEPS)
    ) or (type(fallback_iterations) is not int or not 1 <= fallback_iterations <= 1000):
        raise ValueError("Invalid heat fault step or fallback budget")
    supported = in_domain("heat", params)
    controller = None if method == "neural" else Suffix(trace, gate, supported)
    if probe:
        if not supported:
            raise ValueError("Calibration probe requires ID inputs")
        trace.evidence["calibration_probe"] = True
    try:
        trace.check()
        if controller is None:
            import numpy as np

            assert predict is not None
            with trace.stages.stage("inference"):
                xy, cells = canonical_grid(N)
                fields = _query(predict, 0, xy, tuple(ds.TIMES), params["L"])
                if not np.isfinite(fields).all():
                    raise ValueError("Non-finite heat output")
                result: ds.Record | None = _pack(xy, cells, fields.tolist())
        else:
            with ExitStack() as owners:
                with trace.stages.stage("assembly"):
                    system = ImplicitHeat(params, owners)
                trace.check()
                result = _integrate(
                    system,
                    controller,
                    predict if method != "classical" else None,
                    fail_block_step,
                    fallback_iterations,
                    probe,
                )
        trace.check()
    except InterruptedQuery as stop:
        return None, trace.finish(stop.status, "Stopped heat trajectory")
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return None, trace.finish("FAILED", str(exc))
    if result is None:
        return None, trace.finish("FAILED", "Heat step exhausted its recovery budget")
    trace.evidence.pop("partial_values", None)
    return result, trace.finish("SUCCESS", "Four heat checkpoints exported")


def solve_heat(
    p: dict[str, float],
    method: str,
    *,
    predict: HeatPredictor | None = None,
    gate: TrajectoryGate | None = None,
    seconds: float = 30.0,
    cancel: Callable[[], bool] = lambda: False,
    fail_block_step: int | None = None,
    fallback_iterations: int = 1000,
) -> tuple[ds.Record | None, Execution]:
    """Run on one CPU rank. Export owned P1 checkpoints on the reference square.

    A provider receives strip index, physical xy points and physical times.
    Return a separate owned C-contiguous float64 array [time,node] on CPU.
    Map reference nodes by (x,y) -> (L*x,y) for physical use. Partial snapshots
    on failure are diagnostic values only and never a complete result.
    """
    return _run(
        p,
        method,
        predict,
        gate,
        seconds,
        cancel,
        fail_block_step,
        fallback_iterations,
        False,
    )


def probe_heat(
    p: dict[str, float], predict: HeatPredictor
) -> tuple[ds.Record | None, Execution]:
    """Generate an ungated indicator trajectory for offline calibration only."""
    return _run(
        p,
        "hybrid",
        predict,
        TrajectoryGate("heat", None),
        30.0,
        lambda: False,
        None,
        1000,
        True,
    )
