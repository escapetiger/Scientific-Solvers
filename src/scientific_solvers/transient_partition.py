"""Bounded classical transient partition investigations, not transient neural models.

Heat reuses the native P1 mass/stiffness matrices and fixed Schwarz coupling.
Transport shares a single periodic numerical face flux across two fixed halves.
No calibration or long-time reliability claim is made for these extensions.
"""

import math
from time import perf_counter
from typing import Any, cast

from scientific_solvers import dataset as ds
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import _iterate


def heat_partition(
    parameters: dict[str, float],
    *,
    n: int = 8,
    steps: int = 16,
    partitioned: bool = True,
    fail_step: int | None = None,
    fallback: bool = True,
) -> tuple[list[Solution], dict[str, object]]:
    """Backward Euler to T=.25; recover a failed local sweep at the same time step.

    Initial state is prescribed query data. Outputs include four approved times.
    Native mass/stiffness assembly and every local/global attempt are timed.
    """
    if type(steps) is not int or not 4 <= steps <= 128 or steps % 4:
        raise ValueError("Checkpoint-aligned steps in [4,128] required")
    import numpy as np
    import ufl
    from dolfinx import fem
    from dolfinx.fem import petsc
    from petsc4py import PETSc

    start = perf_counter()
    history = []
    outputs = []
    fallback_steps = []
    energy = []
    with PoissonSystem(parameters, n) as system:
        _, space, *_ = system._native_owners
        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        bc = fem.dirichletbc(np.float64(0), system._boundary, space)
        mass = petsc.assemble_matrix(
            fem.form(parameters["L"] * trial * test * ufl.dx), bcs=[bc]
        )
        mass.assemble()
        dt = 0.25 / steps
        matrix = mass.copy()
        matrix.axpy(dt, system._matrix)
        matrix.assemble()
        rhs = mass.createVecRight()
        current = mass.createVecRight()
        xy = np.array(system.geometry.coordinates)
        current.array[:] = (
            parameters["A"]
            * (
                np.sin(np.pi * xy[:, 0])
                + parameters["beta"] * np.sin(2 * np.pi * xy[:, 0])
            )
            * np.sin(np.pi * xy[:, 1])
        )
        current.array[system._boundary] = 0
        solver = PETSc.KSP().create(cast(Any, system._comm))
        solver.setOperators(matrix)
        solver.setType("preonly")
        solver.getPC().setType("lu")
        status = "SUCCESS"
        try:
            for step in range(steps + 1):
                if perf_counter() - start > 60:
                    status = "TIMED_OUT"
                    break
                if step:
                    mass.mult(current, rhs)
                    rhs.array[system._boundary] = 0
                    if partitioned:
                        values, record = _iterate(
                            matrix,
                            rhs,
                            system.geometry.coordinates,
                            current.array.copy(),
                            sweeps=40,
                            seconds=10.0,
                            fail_block=0 if step == fail_step else None,
                            relative_tolerance=1e-12,
                        )
                        history.append(record)
                        if values is None:
                            if not fallback:
                                status = "FAILED"
                                break
                            solver.solve(rhs, current)
                            fallback_steps.append(step)
                        else:
                            current.array[:] = values
                    else:
                        solver.solve(rhs, current)
                    if (not partitioned or step in fallback_steps) and int(
                        cast(Any, solver.getConvergedReason())
                    ) <= 0:
                        status = "FAILED"
                        break
                mass.mult(current, rhs)
                energy.append(float(current.dot(rhs)))
                if step in (0, steps // 4, steps // 2, steps):
                    outputs.append(
                        Solution(
                            system.geometry.coordinates,
                            tuple(float(v + parameters["b"]) for v in current.array),
                            system.geometry.triangles,
                        )
                    )
        finally:
            solver.destroy()
            rhs.destroy()
            current.destroy()
            matrix.destroy()
            mass.destroy()
    return outputs, {
        "status": status,
        "steps": steps,
        "history": history,
        "fallback_steps": fallback_steps,
        "energy": energy,
        "seconds": perf_counter() - start,
        "times": [0.0, 0.0625, 0.125, 0.25] if status == "SUCCESS" else None,
        "scope": "classical heat coupling; no trained transient neural prediction",
    }


def transport_partition(
    parameters: dict[str, float],
    *,
    n: int = 128,
    steps: int | None = None,
    partitioned: bool = True,
) -> tuple[list[list[float]], dict[str, object]]:
    """Periodic conservative P0 upwind with synchronous halo fluxes, both c signs."""
    import numpy as np

    p = {k: ds.number(v) for k, v in parameters.items()}
    if (
        type(n) is not int
        or not 8 <= n <= 2048
        or n % 2
        or p["L"] <= 0
        or p["c"] == 0
        or p["A"] <= 0
    ):
        raise ValueError("Positive even grid and nonzero speed required")
    dt_steps = (
        4 * math.ceil(abs(p["c"]) * 0.25 / (0.5 * p["L"] / n) / 4)
        if steps is None
        else steps
    )
    if (
        type(dt_steps) is not int
        or dt_steps < 4
        or dt_steps > 32768
        or dt_steps % 4
        or abs(p["c"]) * 0.25 / dt_steps / (p["L"] / n) > 0.5
    ):
        raise ValueError("CFL<=.5 with checkpoint alignment required")
    start = perf_counter()
    h = p["L"] / n
    dt = 0.25 / dt_steps
    x = (np.arange(n) + 0.5) / n
    theta = 2 * np.pi * (x - p["phase"])
    values = p["A"] * (
        np.sinc(1 / n) * np.sin(theta) + p["beta"] * np.sinc(2 / n) * np.sin(2 * theta)
    )
    # Gamma is the additive amplitude of the condition shift, independent of A.
    values += p.get("gamma", 0.0) * np.sinc(3 / n) * np.sin(3 * theta)
    mass0 = h * float(values.sum())
    max_drift = 0.0
    outputs = []
    for step in range(dt_steps + 1):
        if step:
            flux = p["c"] * (values if p["c"] > 0 else np.roll(values, -1))
            divergence = (flux - np.roll(flux, 1)) * dt / h
            previous = values.copy()
            if partitioned:
                for region in (slice(0, n // 2), slice(n // 2, n)):
                    values[region] = previous[region] - divergence[region]
            else:
                values = previous - divergence
            max_drift = max(max_drift, abs(h * float(values.sum()) - mass0))
        if step in (0, dt_steps // 4, dt_steps // 2, dt_steps):
            outputs.append(values.tolist())
    return outputs, {
        "status": "SUCCESS",
        "steps": dt_steps,
        "cfl": abs(p["c"]) * dt / h,
        "max_mass_drift": max_drift,
        "seconds": perf_counter() - start,
        "interface_flux_jump": 0.0,
        "scope": "shared periodic old-state flux; classical only, no neural transport claim",
    }
