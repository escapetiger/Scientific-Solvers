"""Bounded offline reference experiments; no change to the T002/T003 APIs.

Return detached JSON fields plus explicitly scoped continuous assessments.
FEniCSx imports are local; transport uses the installed NumPy only.
"""

import math
from time import perf_counter
from uuid import uuid4

import numpy as np


def native_setup(p, n):
    import dolfinx
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI
    from petsc4py import PETSc

    if (
        dolfinx.__version__ != "0.11.0"
        or MPI.COMM_WORLD.size != 1
        or np.dtype(PETSc.ScalarType) != np.dtype(np.float64)
    ):
        raise RuntimeError("Verified serial DOLFINx 0.11.0 real-float64 only")
    if type(n) is not int or not 4 <= n <= 64:
        raise ValueError("Bounded native mesh required")
    if (
        any(not math.isfinite(p[k]) for k in ("A", "beta", "kappa", "L", "b"))
        or p["kappa"] <= 0
        or p["L"] <= 0
    ):
        raise ValueError("Invalid physical parameters")
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [p["L"], 1.0]]),
        [n, n],
        cell_type=mesh.CellType.triangle,
    )
    V = fem.functionspace(domain, ("Lagrange", 1))
    facets = mesh.locate_entities_boundary(
        domain, 1, lambda x: np.ones(x.shape[1], bool)
    )
    dofs = fem.locate_dofs_topological(V, 1, facets)
    constants = {
        k: fem.Constant(domain, np.float64(p[k]))
        for k in ("A", "beta", "kappa", "L", "b")
    }
    x = ufl.SpatialCoordinate(domain)
    phi1 = ufl.sin(math.pi * x[0] / constants["L"]) * ufl.sin(math.pi * x[1])
    phi2 = ufl.sin(2 * math.pi * x[0] / constants["L"]) * ufl.sin(math.pi * x[1])
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 8})
    dx12 = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 12})
    return domain, V, dofs, constants, phi1, phi2, dx, dx12


def detached(V, values, times):
    domain = V.mesh
    triangles = [
        list(map(int, V.dofmap.cell_dofs(i)))
        for i in range(domain.topology.index_map(2).size_local)
    ]
    return dict(
        representation="P1-triangles",
        coordinates=V.tabulate_dof_coordinates()[:, :2].tolist(),
        triangles=triangles,
        times=times,
        values=values,
        dtype="float64",
    )


def poisson_case(p, n=32, rtol=1e-12, atol=1e-14, max_iterations=1000):
    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import LinearProblem
    from petsc4py import PETSc

    started = perf_counter()
    domain, V, dofs, c, phi1, phi2, dx, dx12 = native_setup(p, n)
    exact = c["b"] + c["A"] / c["kappa"] * (phi1 + c["beta"] * phi2)
    forcing = (
        c["A"]
        * math.pi**2
        * ((c["L"] ** -2 + 1) * phi1 + c["beta"] * (4 * c["L"] ** -2 + 1) * phi2)
    )
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    bc = fem.dirichletbc(np.float64(p["b"]), dofs, V)
    native = LinearProblem(
        c["kappa"] * ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx,
        forcing * test * dx,
        bcs=[bc],
        petsc_options_prefix=f"t004_p_{uuid4().hex}_",
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": rtol,
            "ksp_atol": atol,
            "ksp_max_it": max_iterations,
            "ksp_error_if_not_converged": False,
        },
    )
    try:
        field = native.solve()
    except PETSc.Error as exc:
        return dict(
            status="FAILED", message=str(exc), seconds=perf_counter() - started
        ), None
    reason = int(native.solver.getConvergedReason())
    if reason <= 0 or not np.all(np.isfinite(field.x.array)):
        return dict(
            status="FAILED",
            ksp_reason=reason,
            iterations=int(native.solver.getIterationNumber()),
            seconds=perf_counter() - started,
        ), None
    field.x.scatter_forward()
    norm2 = float(fem.assemble_scalar(fem.form(exact**2 * dx)))
    analytic_norm2 = p["L"] * (
        p["b"] ** 2
        + 8 * p["b"] * p["A"] / (p["kappa"] * math.pi**2)
        + (p["A"] / p["kappa"]) ** 2 * (1 + p["beta"] ** 2) / 4
    )
    assert abs(norm2 - analytic_norm2) <= 1e-12 * max(1.0, analytic_norm2)
    error2 = [
        float(fem.assemble_scalar(fem.form((field - exact) ** 2 * d)))
        for d in (dx, dx12)
    ]
    errors = [math.sqrt(e / norm2) for e in error2]
    assert all(math.isfinite(e) for e in errors) and abs(errors[0] - errors[1]) <= 1e-10
    residual = -ufl.div(c["kappa"] * ufl.grad(exact)) - forcing
    residual2 = float(fem.assemble_scalar(fem.form(residual**2 * dx12)))
    force2 = float(fem.assemble_scalar(fem.form(forcing**2 * dx12)))
    assert math.isfinite(residual2) and residual2 >= 0 and force2 > 0
    identity_error = math.sqrt(residual2 / force2)
    assert identity_error <= 1e-12
    boundary = float(np.max(np.abs(field.x.array[dofs] - p["b"])))
    assert boundary <= 1e-10
    return dict(
        status="SUCCESS",
        parameters=p,
        n=n,
        relative_l2=errors[0],
        absolute_l2=math.sqrt(error2[0]),
        reference_norm=math.sqrt(norm2),
        boundary_error=boundary,
        reference_identity_error=identity_error,
        quadrature_difference=abs(errors[0] - errors[1]),
        ksp_reason=reason,
        iterations=int(native.solver.getIterationNumber()),
        seconds=perf_counter() - started,
        scope="continuous L2 measurement plus boundary/reference checks; no uniform-domain certificate",
    ), detached(V, field.x.array.tolist(), [])


def heat_case(p, n=16, steps=128, fail_step=None):
    import ufl
    from dolfinx import fem
    from dolfinx.fem import petsc
    from mpi4py import MPI
    from petsc4py import PETSc

    if type(steps) is not int or steps < 4 or steps > 1024 or steps % 4:
        raise ValueError("Bounded checkpoint-aligned steps required")
    started = perf_counter()
    domain, V, dofs, c, phi1, phi2, dx, dx12 = native_setup(p, n)
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
    M = petsc.assemble_matrix(fem.form(trial * test * dx))
    M.assemble()
    K = petsc.assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * dx))
    K.assemble()
    dt = fem.Constant(domain, np.float64(0.25 / steps))
    bc = fem.dirichletbc(np.float64(0), dofs, V)  # evolve w=u-b; b is constant.
    mat = petsc.assemble_matrix(
        fem.form(
            (
                trial * test
                + dt * c["kappa"] * ufl.inner(ufl.grad(trial), ufl.grad(test))
            )
            * dx
        ),
        bcs=[bc],
    )
    mat.assemble()
    field = fem.Function(V)
    field.interpolate(
        lambda x: (
            p["A"]
            * (
                np.sin(np.pi * x[0] / p["L"])
                + p["beta"] * np.sin(2 * np.pi * x[0] / p["L"])
            )
            * np.sin(np.pi * x[1])
        )
    )
    field.x.array[dofs] = 0
    current = M.createVecRight()
    current.array[:] = field.x.array
    rhs = M.createVecRight()
    scratch = M.createVecRight()
    delta = M.createVecRight()
    solver = PETSc.KSP().create(MPI.COMM_WORLD)
    solver.setOptionsPrefix(f"t004_h_{uuid4().hex}_")
    solver.setOperators(mat)
    solver.setType("cg")
    solver.getPC().setType("jacobi")
    solver.setTolerances(rtol=1e-12, atol=1e-14, max_it=1000)
    tconstant = fem.Constant(domain, np.float64(0))
    t = ufl.variable(tconstant)
    a1 = c["A"] * ufl.exp(-c["kappa"] * math.pi**2 * (c["L"] ** -2 + 1) * t)
    a2 = (
        c["A"]
        * c["beta"]
        * ufl.exp(-c["kappa"] * math.pi**2 * (4 * c["L"] ** -2 + 1) * t)
    )
    exact = c["b"] + a1 * phi1 + a2 * phi2
    eforms = [fem.form((field + c["b"] - exact) ** 2 * d) for d in (dx, dx12)]
    normform = fem.form(exact**2 * dx)
    residual = ufl.diff(exact, t) - c["kappa"] * ufl.div(ufl.grad(exact))
    identityform = fem.form(residual**2 * dx12)
    checkpoints = []
    values = []
    min_reason = 100
    max_balance = 0.0
    max_boundary = 0.0

    def assess(time):
        tconstant.value = np.float64(time)
        field.x.array[:] = current.array
        norm2 = float(fem.assemble_scalar(normform))
        coef1 = p["A"] * math.exp(-p["kappa"] * math.pi**2 * (p["L"] ** -2 + 1) * time)
        coef2 = (
            p["A"]
            * p["beta"]
            * math.exp(-p["kappa"] * math.pi**2 * (4 * p["L"] ** -2 + 1) * time)
        )
        expected = p["L"] * (
            p["b"] ** 2 + 8 * p["b"] * coef1 / math.pi**2 + (coef1**2 + coef2**2) / 4
        )
        assert abs(norm2 - expected) <= 1e-12 * max(1.0, expected)
        errors = [math.sqrt(float(fem.assemble_scalar(f)) / norm2) for f in eforms]
        identity2 = float(fem.assemble_scalar(identityform))
        assert math.isfinite(identity2) and identity2 >= 0
        identity = math.sqrt(identity2)
        assert identity <= 1e-11 and abs(errors[0] - errors[1]) <= 1e-10
        assert all(math.isfinite(e) for e in errors)
        checkpoints.append(
            dict(
                time=time,
                relative_l2=errors[0],
                absolute_l2=errors[0] * math.sqrt(norm2),
                fluctuation_relative_l2=errors[0]
                * math.sqrt(norm2 / (p["L"] * (coef1**2 + coef2**2) / 4)),
                reference_identity_error=identity,
                quadrature_difference=abs(errors[0] - errors[1]),
                reference_norm=math.sqrt(norm2),
            )
        )
        values.append((current.array + p["b"]).tolist())

    assess(0.0)
    for step in range(1, steps + 1):
        old = current.array.copy()
        M.mult(current, rhs)
        old_energy = current.dot(rhs)
        rhs.array[dofs] = 0
        if step == fail_step:
            solver.setTolerances(max_it=1)
        solver.solve(rhs, current)
        reason = int(solver.getConvergedReason())
        if reason <= 0 or not np.all(np.isfinite(current.array)):
            return dict(
                status="FAILED",
                ksp_reason=reason,
                failed_step=step,
                partial_checkpoints=len(checkpoints),
                parameters=p,
                n=n,
                steps=steps,
                seconds=perf_counter() - started,
            ), None
        min_reason = min(min_reason, reason)
        boundary = float(np.max(np.abs(current.array[dofs])))
        max_boundary = max(max_boundary, boundary)
        assert boundary <= 1e-10
        M.mult(current, scratch)
        energy = current.dot(scratch)
        delta.array[:] = current.array - old
        M.mult(delta, scratch)
        delta2 = delta.dot(scratch)
        K.mult(current, scratch)
        balance = (
            energy
            - old_energy
            + delta2
            + 2 * (0.25 / steps) * p["kappa"] * current.dot(scratch)
        )
        max_balance = max(max_balance, abs(balance))
        assert energy <= old_energy + 1e-12 and abs(balance) <= 1e-10
        if step in (steps // 4, steps // 2, steps):
            assess(step * 0.25 / steps)
    return dict(
        status="SUCCESS",
        parameters=p,
        n=n,
        steps=steps,
        checkpoints=checkpoints,
        relative_l2=checkpoints[-1]["relative_l2"],
        boundary_error=max_boundary,
        min_ksp_reason=min_reason,
        max_energy_balance=max_balance,
        seconds=perf_counter() - started,
        scope="continuous reference assessment; temporal extrapolation is a separate diagnostic",
    ), detached(V, values, [0.0, 0.0625, 0.125, 0.25])


def transport_case(p, n=64, steps=None, method="euler"):
    started = perf_counter()
    speed, L = p["c"], p["L"]
    if (
        not math.isfinite(speed)
        or speed == 0
        or L <= 0
        or type(n) is not int
        or not 8 <= n <= 2048
    ):
        raise ValueError("Invalid transport input")
    if method not in ("euler", "semidiscrete"):
        raise ValueError("Unknown method")
    h = L / n
    if steps is None:
        steps = 4 * math.ceil(abs(speed) * 0.25 / (0.5 * h) / 4)
    if (
        type(steps) is not int
        or steps % 4
        or steps < 4
        or abs(speed) * 0.25 / steps / h > 0.5
    ):
        raise ValueError("Invalid CFL/checkpoint alignment")
    modes = [(1, 1.0), (2, p["beta"]), (3, p.get("gamma", 0.0))]
    centers = (np.arange(n) + 0.5) * h
    components = [
        p["A"]
        * a
        * np.sinc(m / n)
        * np.exp(2j * np.pi * m * (centers / L - p["phase"]))
        for m, a in modes
    ]
    eigenvalues = [
        -abs(speed) / h * (1 - np.exp(-1j * np.sign(speed) * 2 * np.pi * m / n))
        for m, _ in modes
    ]
    initial = sum(z.imag for z in components)
    current = initial.copy()
    snapshots = []
    measurements = []
    temporal = []
    max_mass = 0.0
    previous_energy = h * float(current @ current)
    q8 = np.polynomial.legendre.leggauss(8)
    q12 = np.polynomial.legendre.leggauss(12)
    targets = [0, steps // 4, steps // 2, steps]
    for step in range(steps + 1):
        if step:
            if method == "euler":
                current = (1 - abs(speed) * 0.25 / steps / h) * current + abs(
                    speed
                ) * 0.25 / steps / h * np.roll(current, 1 if speed > 0 else -1)
            else:
                current = sum(
                    (z * np.exp(step * 0.25 / steps * e)).imag
                    for z, e in zip(components, eigenvalues)
                )
        if not np.all(np.isfinite(current)):
            return dict(status="FAILED", failed_step=step), None
        mass = h * float(current.sum())
        energy = h * float(current @ current)
        max_mass = max(max_mass, abs(mass - h * float(initial.sum())))
        assert energy <= previous_energy + 1e-12
        previous_energy = energy
        if step not in targets:
            continue
        time = step * 0.25 / steps
        measured = []
        for points, weights in (q8, q12):
            x = centers[:, None] + h / 2 * points
            exact = sum(
                p["A"]
                * a
                * np.sin(2 * np.pi * m * (x / L - speed * time / L - p["phase"]))
                for m, a in modes
            )
            error2 = h / 2 * float(np.sum((current[:, None] - exact) ** 2 * weights))
            norm2 = h / 2 * float(np.sum(exact**2 * weights))
            assert (
                abs(norm2 - L * p["A"] ** 2 * sum(a * a for _, a in modes) / 2) <= 1e-11
            )
            measured.append(math.sqrt(error2 / norm2))
        assert abs(measured[0] - measured[1]) <= 1e-10
        semi = sum((z * np.exp(time * e)).imag for z, e in zip(components, eigenvalues))
        temporal.append(float(np.linalg.norm(current - semi) / np.linalg.norm(semi)))
        measurements.append(
            dict(
                time=time,
                relative_l2=measured[0],
                absolute_l2=measured[0] * math.sqrt(norm2),
                reference_norm=math.sqrt(norm2),
                quadrature_difference=abs(measured[0] - measured[1]),
                mass=mass,
                discrete_energy=energy,
            )
        )
        snapshots.append(current.tolist())
    assert max_mass <= 1e-12
    return dict(
        status="SUCCESS",
        parameters=p,
        n=n,
        steps=steps,
        method=method,
        checkpoints=measurements,
        relative_l2=measurements[-1]["relative_l2"],
        temporal_errors=temporal,
        max_mass_drift=max_mass,
        seconds=perf_counter() - started,
    ), dict(
        representation="FV-piecewise-constant",
        edges=np.linspace(0, L, n + 1).tolist(),
        times=[0.0, 0.0625, 0.125, 0.25],
        values=snapshots,
        dtype="float64",
    )
