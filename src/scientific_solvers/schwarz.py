"""Two-strip multiplicative Schwarz on the existing conforming FEM system.

No new finite-element discretization or independent interface field is invented.
Shared global DOFs enforce a single trace; local principal systems correct the
current global residual. Algebraic convergence is distinct from continuous error.
"""

import math
from collections.abc import Callable
from time import perf_counter
from typing import Any, cast

from scientific_solvers.contracts import Execution, finite_number
from scientific_solvers.p1 import Coordinates
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem

type StripPredictor = Callable[[int, Coordinates], tuple[float, ...]]


def _limits(n: int, layers: int | None) -> tuple[float, float]:
    if layers is None:
        return 0.375, 0.625  # Historical fixed partition.
    if type(layers) is not int or n % 2 or not 1 <= layers < n // 2:
        raise ValueError("Require an even grid and a positive overlap inside each half")
    return 0.5 - layers / n, 0.5 + layers / n


def _strips(
    points: Coordinates, bounds: tuple[float, float]
) -> tuple[list[int], list[int]]:
    left, right = bounds
    return (
        [i for i, (x, _) in enumerate(points) if x <= right + 2e-14],
        [i for i, (x, _) in enumerate(points) if x >= left - 2e-14],
    )


def propose_strips(
    system: PoissonSystem,
    predict: StripPredictor,
    *,
    layers: int = 4,
    jump_tolerance: float = 1e-10,
) -> tuple[Solution | None, dict[str, object]]:
    """Query two overlapping physical node sets and exchange their shared values.

    The callback receives a strip index and immutable physical (x,y) pairs,
    and returns detached CPU values in that order. The returned P1 solution
    uses the system's reference coordinates. Only finite and boundary-consistent
    pairs with matching overlap may be blended. A failed join has no iterate.
    Check the global residual separately before accepting a prediction.
    """
    if system._closed:
        raise RuntimeError("Closed native system")
    if not finite_number(jump_tolerance) or not 0 <= jump_tolerance <= 1e-3:
        raise ValueError("Invalid overlap jump tolerance")
    start = perf_counter()
    bounds = _limits(system.n, layers)
    points = system.geometry.coordinates
    length = system.parameters["L"]
    b = system.parameters["b"]
    events: list[dict[str, object]] = []
    proposals: list[dict[int, float]] = []
    for j, indices in enumerate(_strips(points, bounds)):
        local_start = perf_counter()
        physical = tuple((length * points[i][0], points[i][1]) for i in indices)
        values: dict[int, float] = {}
        boundary = None
        reason = "compatible local field"
        try:
            result = predict(j, physical)
            if (
                type(result) is not tuple
                or len(result) != len(indices)
                or not all(finite_number(value) for value in result)
            ):
                raise ValueError("Invalid local shape, ownership or values")
            boundary = max(
                abs(v - b)
                for i, v in zip(indices, result, strict=True)
                if any(min(abs(c), abs(c - 1)) <= 2e-14 for c in points[i])
            )
            if boundary > 1e-10:
                raise ValueError("Invalid external boundary")
            values = dict(zip(indices, result, strict=True))
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            reason = str(exc)
        proposals.append(values)
        events.append(
            {
                "strip": j,
                "nodes": len(indices),
                "boundary": boundary,
                "valid": bool(values),
                "reason": reason,
                "seconds": perf_counter() - local_start,
            }
        )
    a, c = proposals
    shared = a.keys() & c.keys()
    jump = max((abs(a[i] - c[i]) for i in shared), default=None)
    if jump is not None and not math.isfinite(jump):
        jump = None
    joined = jump is not None and jump <= jump_tolerance
    for event in events:
        event["used"] = joined
        if not joined and event["valid"]:
            event["reason"] = (
                "incompatible overlap" if jump is not None else "incomplete pair"
            )
    candidate = None
    if joined:
        lo, hi = bounds

        def blend(i: int) -> float:
            if i not in shared:
                return a[i] if i in a else c[i]
            weight = max(0.0, min(1.0, (points[i][0] - lo) / (hi - lo)))
            return (1 - weight) * a[i] + weight * c[i]

        candidate = Solution(
            points,
            tuple(blend(i) for i in range(len(points))),
            system.geometry.triangles,
        )
    return candidate, {
        "strips": events,
        "overlap": list(bounds),
        "common_nodes": len(shared),
        "jump": jump,
        "jump_tolerance": jump_tolerance,
        "joined": joined,
        "discarded": 0 if joined else 2,
        "seconds": perf_counter() - start,
    }


def _iterate(
    matrix: Any,
    rhs: Any,
    coordinates: tuple[tuple[float, float], ...],
    initial: Any,
    *,
    sweeps: int,
    seconds: float,
    fail_block: int | None = None,
    relative_tolerance: float = 1e-9,
    local_proposal: Any = None,
    layers: int | None = None,
    interface_tolerance: float | None = None,
) -> tuple[Any, dict[str, object]]:
    """Owned temporary PETSc blocks; borrowed global system remains untouched."""
    import numpy as np
    from petsc4py import PETSc

    start = perf_counter()
    if not finite_number(relative_tolerance) or not 1e-14 <= relative_tolerance <= 1e-9:
        raise ValueError("Schwarz residual tolerance must be in [1e-14,1e-9]")
    if interface_tolerance is not None and (
        not finite_number(interface_tolerance)
        or not 1e-14 <= interface_tolerance <= 1e-3
    ):
        raise ValueError("Invalid Schwarz interface tolerance")
    if (
        type(sweeps) is not int
        or not 1 <= sweeps <= 80
        or not finite_number(seconds)
        or not 0 < seconds <= 60
    ):
        raise ValueError("Bounded Schwarz budget required")
    n = math.isqrt(len(coordinates)) - 1
    bounds = _limits(n, layers)
    indices = [np.array(ix, dtype=PETSc.IntType) for ix in _strips(coordinates, bounds)]
    shared = np.intersect1d(*indices)
    if shared.size == 0:
        raise ValueError("Empty Schwarz overlap")
    sets = [PETSc.IS().createGeneral(i, comm=matrix.comm) for i in indices]
    blocks = []
    solvers = []
    u = matrix.createVecRight()
    r = rhs.copy()
    u.array[:] = initial
    history = []
    exchanges: list[float] = []
    weak: list[float] = []
    local_solves = [0, 0]
    attempted = [0, 0]
    rescued = 0
    proposal_events: list[dict[str, object]] = []
    status = "FAILED"
    message = "Schwarz sweep budget exhausted"
    norm = float(rhs.norm())
    try:
        if norm <= 1e-14:
            raise ValueError("Nonzero load required for relative criterion")
        for subset in sets:
            block = matrix.createSubMatrix(subset, subset)
            blocks.append(block)
            solver = PETSc.KSP().create(matrix.comm)
            solvers.append(solver)
            solver.setOperators(block)
            solver.setType("preonly")
            solver.getPC().setType("lu")
        for iteration in range(sweeps + 1):
            if perf_counter() - start >= seconds:
                status = "TIMED_OUT"
                message = "Schwarz wall budget exhausted"
                break
            matrix.mult(u, r)
            r.aypx(-1, rhs)
            error = float(r.norm()) / norm
            if not math.isfinite(error):
                raise ArithmeticError("Nonfinite global residual")
            history.append(error)
            weak.append(float(np.linalg.norm(r.array[shared])) / norm)
            if error <= relative_tolerance and (
                interface_tolerance is None
                or not exchanges
                or exchanges[-1] <= interface_tolerance
            ):
                status = "SUCCESS"
                message = "Global discrete residual converged"
                break
            if iteration == sweeps:
                break
            change = 0.0
            for j, (ix, block, solver) in enumerate(zip(indices, blocks, solvers)):
                attempted[j] += 1
                if fail_block == j:
                    raise RuntimeError("Injected local subsolve failure")
                if perf_counter() - start >= seconds:
                    raise TimeoutError("Schwarz wall budget exhausted")
                old_trace = u.array[shared].copy()
                matrix.mult(u, r)
                r.aypx(-1, rhs)
                if iteration == 0 and local_proposal is not None:
                    previous = u.array.copy()
                    before = float(r.norm())
                    u.array[ix] = local_proposal[ix]
                    matrix.mult(u, r)
                    r.aypx(-1, rhs)
                    after = float(r.norm())
                    accepted = bool(np.isfinite(after) and after < before)
                    proposal_events.append(
                        {
                            "block": j,
                            "accepted": accepted,
                            "before_residual": before,
                            "after_residual": after,
                        }
                    )
                    if not accepted:
                        u.array[:] = previous
                        matrix.mult(u, r)
                        r.aypx(-1, rhs)
                local = block.createVecRight()
                delta = block.createVecRight()
                try:
                    local.array[:] = r.array[ix]
                    solver.solve(local, delta)
                    if (
                        int(cast(Any, solver.getConvergedReason())) <= 0
                        or not np.isfinite(delta.array).all()
                    ):
                        raise RuntimeError("Local subsolve did not converge")
                    u.array[ix] += delta.array
                    local_solves[j] += 1
                    if iteration == 0 and local_proposal is not None and not accepted:
                        rescued += 1
                    change = max(
                        change, float(np.max(np.abs(u.array[shared] - old_trace)))
                    )
                finally:
                    local.destroy()
                    delta.destroy()
            exchanges.append(change)
        values = (
            u.array.copy()
            if status == "SUCCESS" and np.isfinite(u.array).all()
            else None
        )
    except (PETSc.Error, RuntimeError, ArithmeticError, TimeoutError) as exc:
        values = None
        status = "TIMED_OUT" if isinstance(exc, TimeoutError) else "FAILED"
        message = str(exc)
    finally:
        for solver in solvers:
            solver.destroy()
        for block in blocks:
            block.destroy()
        for subset in sets:
            subset.destroy()
        u.destroy()
        r.destroy()
    return values, {
        "status": status,
        "history": history,
        "sweeps": len(exchanges),
        "seconds": perf_counter() - start,
        "message": message,
        "overlap": list(bounds),
        "shared_nodes": int(shared.size),
        "exchange_max_update": exchanges,
        "overlap_relative_residual": weak,
        "local_attempts": attempted,
        "local_successes": local_solves,
        "classical_rescues": rescued,
        "interface_value_jump": 0.0,
        "neural_local_proposals": proposal_events,
        "interface_scope": "one shared global P1 trace; weak flux consistency tested by global residual",
    }


def solve_schwarz(
    system: PoissonSystem,
    initial: Solution | None = None,
    *,
    sweeps: int = 40,
    seconds: float = 10.0,
    fail_block: int | None = None,
    local_proposal: Solution | None = None,
    layers: int | None = None,
    interface_tolerance: float | None = None,
    relative_tolerance: float = 1e-9,
) -> tuple[Solution | None, Execution, dict[str, object]]:
    """Two overlapping strips with classical corrections on a shared P1 field.

    Pass a joined prediction as initial. The older local_proposal option
    inserts one field per block during the first sweep. The default overlap
    is the central quarter. Explicit layers count grid intervals per half.
    An optional absolute interface tolerance supplements the relative global
    residual test. Failure returns no field. Fallback belongs to the caller.
    """
    if system._closed:
        raise RuntimeError("Closed native system")
    values = (
        system._np.full(len(system.geometry.values), system.parameters["b"])
        if initial is None
        else system._values(initial)
    )
    result, report = _iterate(
        system._matrix,
        system._rhs,
        system.geometry.coordinates,
        values,
        sweeps=sweeps,
        seconds=seconds,
        fail_block=fail_block,
        layers=layers,
        interface_tolerance=interface_tolerance,
        relative_tolerance=relative_tolerance,
        local_proposal=None
        if local_proposal is None
        else system._values(local_proposal),
    )
    candidate = (
        None
        if result is None
        else Solution(
            system.geometry.coordinates,
            tuple(float(v) for v in result),
            system.geometry.triangles,
        )
    )
    execution: Execution = {
        "status": "SUCCESS"
        if candidate is not None
        else ("TIMED_OUT" if report["status"] == "TIMED_OUT" else "FAILED"),
        "producer_id": "multiplicative-schwarz-two-strip",
        "elapsed_seconds": float(cast(float, report["seconds"])),
        "timing_scope": "local setup, sweeps and global residual; FEM assembly separate",
        "message": str(report["message"]),
        "details": {"assembly_seconds": system.assembly_seconds},
    }
    return candidate, execution, report
