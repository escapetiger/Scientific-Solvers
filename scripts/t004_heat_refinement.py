"""Capped native P1 heat refinement, not a benchmark/data generator.

Spatial: n=8/16/32/64, M=2048/4096; time: n=64, M=16/32/64/128.
Native M=1024/2048/4096 Richardson references bound temporal-reference error.
Only diagnostic JSON leaves the process. Run without -O, under timeout 60s.
"""

import json
import math
import subprocess
from time import perf_counter
from uuid import uuid4

import dolfinx
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc
from mpi4py import MPI
from petsc4py import PETSc

assert dolfinx.__version__ == "0.11.0"
assert MPI.COMM_WORLD.size == 1
assert np.dtype(PETSc.ScalarType) == np.dtype(np.float64)


def order(errors):
    return [math.log(a / b, 2) for a, b in zip(errors, errors[1:])]


def study(n, counts):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    V = fem.functionspace(domain, ("Lagrange", 1))
    facets = mesh.locate_entities_boundary(
        domain, 1, lambda x: np.ones(x.shape[1], bool)
    )
    dofs = fem.locate_dofs_topological(V, 1, facets)
    bc = fem.dirichletbc(np.float64(0), dofs, V)
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 8})
    dx12 = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 12})
    M = petsc.assemble_matrix(fem.form(trial * test * dx))
    M.assemble()
    K = petsc.assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx))
    K.assemble()
    initial = fem.Function(V)
    initial.interpolate(
        lambda x: (
            (np.sin(np.pi * x[0]) + 0.25 * np.sin(2 * np.pi * x[0]))
            * np.sin(np.pi * x[1])
        )
    )
    initial.x.array[dofs] = 0
    initial.x.scatter_forward()
    field = fem.Function(V)
    time = fem.Constant(domain, np.float64(0.25))
    x = ufl.SpatialCoordinate(domain)
    exact = (
        ufl.exp(-0.2 * math.pi**2 * time) * ufl.sin(math.pi * x[0])
        + 0.25 * ufl.exp(-0.5 * math.pi**2 * time) * ufl.sin(2 * math.pi * x[0])
    ) * ufl.sin(math.pi * x[1])
    errors = [fem.form((field - exact) ** 2 * d) for d in (dx, dx12)]
    norm_form = fem.form(exact**2 * dx)
    initial_array = initial.x.array.copy()
    output, snapshots = [], {}
    vector, rhs, scratch = M.createVecRight(), M.createVecRight(), M.createVecRight()

    def l2(values):
        vector.array[:] = values
        M.mult(vector, scratch)
        squared = vector.dot(scratch)
        assert math.isfinite(squared) and squared >= 0
        return math.sqrt(squared)

    for steps in counts:
        started = perf_counter()
        dt = 0.25 / steps
        A = petsc.assemble_matrix(
            fem.form(
                (trial * test + 0.1 * dt * ufl.inner(ufl.grad(trial), ufl.grad(test)))
                * dx
            ),
            bcs=[bc],
        )
        A.assemble()
        ksp = PETSc.KSP().create(MPI.COMM_WORLD)
        ksp.setOptionsPrefix(f"t004_refine_{uuid4().hex}_")
        ksp.setOperators(A)
        ksp.setType("cg")
        ksp.getPC().setType("jacobi")
        ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=1000)
        current = M.createVecRight()
        current.array[:] = initial_array
        max_boundary, max_balance, max_iterations, min_reason = 0.0, 0.0, 0, 100
        checkpoint_errors = []
        snapshots[steps] = {}
        setup_seconds = perf_counter() - started
        stepping_started = perf_counter()
        for step in range(1, steps + 1):
            old_values = current.array.copy()
            M.mult(current, rhs)
            old_energy = current.dot(rhs)
            rhs.array[dofs] = 0
            ksp.solve(rhs, current)
            reason = int(ksp.getConvergedReason())
            assert reason > 0
            assert np.all(np.isfinite(current.array))
            max_iterations = max(max_iterations, ksp.getIterationNumber())
            min_reason = min(min_reason, reason)
            boundary = float(np.max(np.abs(current.array[dofs])))
            max_boundary = max(max_boundary, boundary)
            assert boundary <= 1e-10
            M.mult(current, scratch)
            energy = current.dot(scratch)
            vector.array[:] = current.array - old_values
            M.mult(vector, scratch)
            difference2 = vector.dot(scratch)
            K.mult(current, scratch)
            balance = (
                energy - old_energy + difference2 + 2 * dt * 0.1 * current.dot(scratch)
            )
            max_balance = max(max_balance, abs(balance))
            assert energy <= old_energy + 1e-12 and abs(balance) <= 1e-10
            if step in (steps // 4, steps // 2, steps):
                snapshots[steps][step * dt] = current.array.copy()
                field.x.array[:] = current.array
                time.value = np.float64(step * dt)
                norm2 = float(fem.assemble_scalar(norm_form))
                analytic_norm2 = (
                    math.exp(-0.4 * math.pi**2 * step * dt)
                    + 0.25**2 * math.exp(-(math.pi**2) * step * dt)
                ) / 4
                assert abs(norm2 - analytic_norm2) <= 1e-12
                measured = [
                    math.sqrt(float(fem.assemble_scalar(f)) / norm2) for f in errors
                ]
                assert abs(measured[0] - measured[1]) <= 1e-10
                checkpoint_errors.append(dict(time=step * dt, relative_l2=measured[0]))
        output.append(
            dict(
                n=n,
                steps=steps,
                relative_l2=checkpoint_errors[-1]["relative_l2"],
                checkpoint_errors=checkpoint_errors,
                setup_seconds=setup_seconds,
                stepping_and_checks_seconds=perf_counter() - stepping_started,
                seconds=perf_counter() - started,
                min_reason=min_reason,
                max_iterations=int(max_iterations),
                max_boundary=max_boundary,
                max_energy_balance=max_balance,
            )
        )
        current.destroy()
        ksp.destroy()
        A.destroy()
    return output, snapshots, l2


def temporal_check(snapshots, norm, time):
    """Isolate time error on the same mesh at a single observation time."""
    at_time = {steps: fields[time] for steps, fields in snapshots.items()}
    reference = 2 * at_time[4096] - at_time[2048]
    earlier = 2 * at_time[2048] - at_time[1024]
    scale = norm(reference)
    uncertainty = norm(reference - earlier) / scale
    errors = [norm(at_time[m] - reference) / scale for m in (16, 32, 64, 128)]
    assert uncertainty <= 0.1 * min(errors)
    rates = order(errors)
    assert all(0.8 <= p <= 1.2 for p in rates[-2:])
    return dict(
        time=time,
        relative_errors_to_extrapolated=errors,
        rates=rates,
        reference_uncertainty=uncertainty,
    )


if __name__ == "__main__":
    started = perf_counter()
    spatial = []
    temporal = None
    for n in (8, 16, 32, 64):
        counts = (2048, 4096) if n != 64 else (16, 32, 64, 128, 1024, 2048, 4096)
        rows, snapshots, norm = study(n, counts)
        finer = next(r for r in rows if r["steps"] == 4096)
        differences = []
        for check in finer["checkpoint_errors"]:
            t = check["time"]
            ref_norm = (
                math.sqrt(
                    math.exp(-0.4 * math.pi**2 * t)
                    + 0.25**2 * math.exp(-(math.pi**2) * t)
                )
                / 2
            )
            delta = norm(snapshots[2048][t] - snapshots[4096][t]) / ref_norm
            ratio = delta / check["relative_l2"]
            assert ratio <= 0.1
            differences.append(dict(time=t, dt_difference=delta, dominance_ratio=ratio))
        spatial.append(
            dict(
                n=n,
                rows=rows[-2:],
                checkpoints=differences,
                dt_difference=differences[-1]["dt_difference"],
                dominance_ratio=differences[-1]["dominance_ratio"],
            )
        )
        if n == 64:
            checks = [temporal_check(snapshots, norm, t) for t in (0.0625, 0.125, 0.25)]
            temporal = dict(
                rows=rows[:4],
                checkpoints=checks,
                **checks[-1],
                reference="fixed n=64 native first-order Richardson time extrapolation",
            )
    space_rates = []
    for i, t in enumerate((0.0625, 0.125, 0.25)):
        checks = [s["rows"][-1]["checkpoint_errors"][i] for s in spatial]
        assert all(c["time"] == t for c in checks)
        rates = order([c["relative_l2"] for c in checks])
        assert all(1.7 <= p <= 2.3 for p in rates[-2:])
        space_rates.append(dict(time=t, rates=rates))
    report = dict(
        experiment="T004-native-heat-space-time-v1",
        status="PASS",
        spatial=spatial,
        spatial_rates=space_rates[-1]["rates"],
        spatial_rates_by_time=space_rates,
        temporal=temporal,
        seconds_excluding_imports=perf_counter() - started,
        scope="one parameter point, native matrix reuse, no parameter/OOD claim",
        source_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        dirty=True,
    )
    print(json.dumps(report, allow_nan=False, indent=2))
