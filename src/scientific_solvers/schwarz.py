"""Fixed two-strip multiplicative Schwarz on the existing conforming FEM system.

No new finite-element discretization or independent interface field is invented.
Shared global DOFs enforce a single trace; local principal systems correct the
current global residual. Algebraic convergence is distinct from continuous error.
"""

from time import perf_counter
from typing import Any, cast

from scientific_solvers.contracts import Execution
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem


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
) -> tuple[Any, dict[str, object]]:
    """Owned temporary PETSc blocks; borrowed global system remains untouched."""
    import numpy as np
    from petsc4py import PETSc

    start = perf_counter()
    if not 1e-14 <= relative_tolerance <= 1e-9:
        raise ValueError("Schwarz residual tolerance must be in [1e-14,1e-9]")
    if type(sweeps) is not int or not 1 <= sweeps <= 80 or not 0 < seconds <= 60:
        raise ValueError("Bounded Schwarz budget required")
    indices = [
        np.array(
            [
                i
                for i, (x, y) in enumerate(coordinates)
                if (x <= 0.625 if j == 0 else x >= 0.375)
            ],
            dtype=PETSc.IntType,
        )
        for j in range(2)
    ]
    sets = [PETSc.IS().createGeneral(i, comm=matrix.comm) for i in indices]
    blocks = []
    solvers = []
    u = matrix.createVecRight()
    r = rhs.copy()
    u.array[:] = initial
    history = []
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
            history.append(error)
            if error <= relative_tolerance:
                status = "SUCCESS"
                message = "Global discrete residual converged"
                break
            if iteration == sweeps:
                break
            for j, (ix, block, solver) in enumerate(zip(indices, blocks, solvers)):
                if fail_block == j:
                    raise RuntimeError("Injected local subsolve failure")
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
                finally:
                    local.destroy()
                    delta.destroy()
        values = (
            u.array.copy()
            if status == "SUCCESS" and np.isfinite(u.array).all()
            else None
        )
    except (PETSc.Error, RuntimeError) as exc:
        values = None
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
        "sweeps": len(history) - 1,
        "seconds": perf_counter() - start,
        "message": message,
        "overlap": [0.375, 0.625],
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
) -> tuple[Solution | None, Execution, dict[str, object]]:
    """Two fixed overlapping strips; optional neural global initial guess only.

    Local solves are classical LU. Failure returns no accepted global field;
    caller may explicitly invoke global fallback and must record its cost.
    No theorem or continuous-PDE guarantee is inferred from residual convergence.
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
