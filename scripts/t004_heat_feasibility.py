"""Small native heat design probe; no package API or dataset is created.

Run with assertions enabled. Two n=16 trajectories and one forced KSP failure;
stdout is a finite JSON diagnostic, not an extension of run-record schema v1.
"""

import json
import math
import platform
import subprocess
from time import perf_counter
from uuid import uuid4


def run(steps, max_iterations=1000):
    import dolfinx
    import numpy as np
    import ufl
    from dolfinx import fem, mesh
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI
    from petsc4py import PETSc

    assert dolfinx.__version__ == "0.11.0"
    assert MPI.COMM_WORLD.size == 1
    assert np.dtype(PETSc.ScalarType) == np.dtype(np.float64)
    started = perf_counter()
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 16, 16)
    space = fem.functionspace(domain, ("Lagrange", 1))
    facets = mesh.locate_entities_boundary(
        domain, 1, lambda x: np.ones(x.shape[1], dtype=bool)
    )
    dofs = fem.locate_dofs_topological(space, 1, facets)
    assert len(dofs) > 0
    bc = fem.dirichletbc(np.float64(0), dofs, space)
    old = fem.Function(space)
    old.interpolate(
        lambda x: (
            np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])
            + 0.25 * np.sin(2 * np.pi * x[0]) * np.sin(np.pi * x[1])
        )
    )
    old.x.array[dofs] = 0.0
    old.x.scatter_forward()
    dt, kappa = 0.25 / steps, 0.1
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 8})
    dx12 = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 12})
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    native = LinearProblem(
        (trial * test + dt * kappa * ufl.inner(ufl.grad(trial), ufl.grad(test))) * dx,
        old * test * dx,
        bcs=[bc],
        petsc_options_prefix=f"t004_heat_{uuid4().hex}_",
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-12,
            "ksp_atol": 1e-14,
            "ksp_max_it": max_iterations,
            "ksp_error_if_not_converged": False,
        },
    )
    field = native.u
    time = fem.Constant(domain, np.float64(0))
    x = ufl.SpatialCoordinate(domain)
    exact = (
        ufl.exp(-2 * kappa * math.pi**2 * time) * ufl.sin(math.pi * x[0])
        + 0.25 * ufl.exp(-5 * kappa * math.pi**2 * time) * ufl.sin(2 * math.pi * x[0])
    ) * ufl.sin(math.pi * x[1])
    energy_form = fem.form(field**2 * dx)
    old_energy_form = fem.form(old**2 * dx)
    difference_form = fem.form((field - old) ** 2 * dx)
    gradient_form = fem.form(ufl.inner(ufl.grad(field), ufl.grad(field)) * dx)
    error_forms = [fem.form((field - exact) ** 2 * measure) for measure in (dx, dx12)]
    norm_form = fem.form(exact**2 * dx)
    checkpoints = []
    reasons, iterations = [], []
    max_balance, max_boundary = 0.0, 0.0
    initial_energy = float(fem.assemble_scalar(old_energy_form))
    setup_seconds = perf_counter() - started

    def assess(t):
        time.value = np.float64(t)
        norm2 = float(fem.assemble_scalar(norm_form))
        analytic_norm2 = (
            math.exp(-4 * kappa * math.pi**2 * t)
            + 0.25**2 * math.exp(-10 * kappa * math.pi**2 * t)
        ) / 4
        assert abs(norm2 - analytic_norm2) <= 1e-12
        errors = [math.sqrt(float(fem.assemble_scalar(f)) / norm2) for f in error_forms]
        assert all(math.isfinite(e) and e < 0.03 for e in errors)
        assert abs(errors[0] - errors[1]) <= 1e-10
        checkpoints.append(
            dict(
                time=t,
                relative_l2_degree8=errors[0],
                relative_l2_degree12=errors[1],
                reference_norm=math.sqrt(norm2),
            )
        )

    field.x.array[:] = old.x.array
    assess(0.0)
    evolution_started = perf_counter()
    for step in range(1, steps + 1):
        previous_energy = float(fem.assemble_scalar(old_energy_form))
        try:
            native.solve()
        except PETSc.Error as exc:
            return dict(
                status="FAILED", step=step, message=str(exc), final_candidate=None
            ), None
        reason = int(native.solver.getConvergedReason())
        if reason <= 0:
            return dict(
                status="FAILED",
                step=step,
                ksp_reason=reason,
                iterations=int(native.solver.getIterationNumber()),
                final_candidate=None,
            ), None
        field.x.scatter_forward()
        assert np.all(np.isfinite(field.x.array))
        boundary = float(np.max(np.abs(field.x.array[dofs])))
        max_boundary = max(max_boundary, boundary)
        assert boundary <= 1e-10
        energy = float(fem.assemble_scalar(energy_form))
        balance = energy - previous_energy + float(fem.assemble_scalar(difference_form))
        balance += 2 * dt * kappa * float(fem.assemble_scalar(gradient_form))
        max_balance = max(max_balance, abs(balance))
        assert energy <= previous_energy + 1e-12 and abs(balance) <= 1e-10
        reasons.append(reason)
        iterations.append(int(native.solver.getIterationNumber()))
        if step in (steps // 4, steps // 2, steps):
            assess(step * dt)
        old.x.array[:] = field.x.array
        old.x.scatter_forward()
    evolution_seconds = perf_counter() - evolution_started
    return dict(
        status="SUCCESS",
        n=16,
        steps=steps,
        checkpoints=checkpoints,
        min_ksp_reason=min(reasons),
        max_iterations=max(iterations),
        initial_energy=initial_energy,
        final_energy=energy,
        max_energy_balance_residual=max_balance,
        max_boundary=max_boundary,
        setup_seconds=setup_seconds,
        evolution_and_checks_seconds=evolution_seconds,
        total_seconds=perf_counter() - started,
        assembly_scope="LinearProblem.solve assembly each step; no reuse speed claim",
    ), field


if __name__ == "__main__":
    started = perf_counter()
    coarse, coarse_field = run(32)
    fine, fine_field = run(64)
    assert coarse["status"] == fine["status"] == "SUCCESS"
    import numpy as np
    import ufl
    from dolfinx import fem

    assert np.array_equal(
        coarse_field.function_space.tabulate_dof_coordinates(),
        fine_field.function_space.tabulate_dof_coordinates(),
    )
    delta = fem.Function(fine_field.function_space)
    delta.x.array[:] = coarse_field.x.array - fine_field.x.array
    relative_difference = math.sqrt(
        float(fem.assemble_scalar(fem.form(delta**2 * ufl.dx)))
    )
    relative_difference /= fine["checkpoints"][-1]["reference_norm"]
    assert 0 < relative_difference < 0.01
    failed, failed_field = run(32, max_iterations=1)
    assert failed["status"] == "FAILED" and failed_field is None
    assert failed.get("ksp_reason", 0) < 0 and failed["iterations"] == 1
    report = dict(
        experiment="T004-native-heat-feasibility-v1",
        status="PASS",
        python=platform.python_version(),
        trajectories=[coarse, fine],
        final_relative_dt_difference=relative_difference,
        expected_nonconvergence=failed,
        total_seconds=perf_counter() - started,
        source_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
    )
    print(json.dumps(report, allow_nan=False, indent=2))
