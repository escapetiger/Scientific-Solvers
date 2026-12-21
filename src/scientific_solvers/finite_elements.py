"""Adapt the native finite element library to a toolbox study."""

from collections.abc import Callable, Mapping

import numpy as np

from . import fem
from ._checks import count
from .basics import profile
from .basics import velocity as advection_velocity
from .discretizations import canonical_method, is_transport
from .fem.collocation import stages
from .fem.transport import MassFactor, transport_order
from .inputs import Inputs
from .mesh import Array, Mesh
from .problems import Problem
from .representation import Native, native_space
from .solution import Diagnostics, Solution


def poisson_mesh(
    p: Problem,
    mesh: Mesh,
    levels: int,
    *,
    fraction: float = 0.5,
    max_cells: int = 50000,
) -> tuple[Mesh, tuple[int, ...]]:
    """Construct one shared mesh with a linear residual pilot on the first case."""
    if p.model != "poisson" or p.bounds != mesh.bounds:
        raise ValueError(
            "Choose a Poisson example on its physical domain for refinement."
        )
    count(levels, "refinement levels")

    def source(x: Array) -> Array:
        return profile(p, x)

    history = []
    current = mesh
    for pilot in fem.adaptive_poisson(
        mesh,
        source,
        conductivity=p.parameters["conductivity"],
        dirichlet=p.parameters["boundary_value"],
        cycles=levels + 1,
        fraction=fraction,
        max_cells=max_cells,
    ):
        current = pilot.field.space.mesh
        history.append(len(current.cells))
    return current, tuple(history)


def _steady(
    p: Problem,
    mesh: Mesh,
    method: str,
    data: Inputs,
    degree: int,
    solver: str,
    options: Mapping[str, int | float | str],
) -> fem.Result | fem.Result[fem.NURBSField]:
    a = p.parameters
    assembly = str(options.get("assembly", "full"))
    condensed = method == "condensed"
    tensor = method.startswith("q_")
    formulation = {"dg": "sipg", "q_h1": "cg", "q_dg": "sipg", "q_mixed": "mixed"}.get(
        method, method
    )
    penalty = float(options["penalty"]) if "penalty" in options else None

    def source(x: Array) -> Array:
        return profile(p, x)

    if p.model == "elasticity":
        return fem.linear_elasticity(
            mesh,
            source,
            method="cg" if condensed else formulation,
            penalty=penalty,
            lam=a["lame_lambda"],
            mu=a["shear_modulus"],
            degree=degree,
            solver=solver,
            condense=condensed,
            assembly=assembly,
            tensor=tensor,
        )
    if p.model == "maxwell":
        return fem.maxwell(
            mesh,
            source,
            alpha=a["curl_weight"],
            beta=a["mass_weight"],
            degree=degree,
            solver=solver,
            condense=condensed,
            assembly=assembly,
            tensor=tensor,
        )
    if p.model == "grad_div":
        return fem.grad_div(
            mesh,
            source,
            alpha=a["div_weight"],
            beta=a["mass_weight"],
            degree=degree,
            solver=solver,
            condense=condensed,
            assembly=assembly,
            tensor=tensor,
        )
    k: fem.Coefficient
    f: fem.Coefficient
    if p.family == "darcy":
        assert data.permeability is not None
        k = fem.CellData(data.permeability, on_simplices=tensor)
        f = a["beta"]
    else:
        f = source
        k = a["conductivity"]
    if method == "iga":
        patch = native_space(p, mesh, method, degree)
        assert isinstance(patch, fem.NURBSPatch)
        return fem.iga_poisson(
            patch,
            f,
            conductivity=k,
            dirichlet=a["boundary_value"],
            solver=solver,
            integration_mesh=mesh if p.family == "darcy" else None,
        )
    return fem.poisson(
        mesh,
        f,
        conductivity=k,
        dirichlet=a["boundary_value"],
        degree=degree,
        method=formulation,
        tensor=tensor,
        assembly=assembly,
        solver=solver,
        penalty=penalty,
        enrichment=int(options["enrichment"]) if "enrichment" in options else None,
    )


def scalar_initial(
    p: Problem, mesh: Mesh, method: str, degree: int, data: Inputs
) -> fem.Field:
    """Periodic analytic interpolation or elevation of the supplied P1 line."""
    v = native_space(p, mesh, method, degree)
    assert isinstance(v, (fem.Space, fem.TensorSpace))
    if data.state is None:
        if degree == 0:
            # Piecewise constants represent integral cell averages.
            return fem.project(v, lambda x: profile(p, x), degree=12)
        return fem.interpolate(v, lambda x: profile(p, x))
    order = np.argsort(mesh.points[:, 0])
    x = mesh.points[order, 0]
    u = data.state[order, 0]
    if p.periodic and not np.isclose(u[0], u[-1], atol=1.0e-12, rtol=1.0e-12):
        raise ValueError("Periodic transport needs matching endpoint data.")
    return fem.Field(v, np.interp(v.nodes[:, 0], x, u))


def run_fem(
    p: Problem,
    mesh: Mesh,
    method: str,
    data: Inputs,
    frames: int,
    dt: float | None,
    max_steps: int,
    progress: Callable[[str, float, int], None],
    options: Mapping[str, int | float | str],
    *,
    mass_factor: MassFactor | None = None,
) -> Solution:
    original = method
    method = canonical_method(p.family, method)
    degree = int(options["degree"])
    stats: Diagnostics = {
        **data.source_metadata(),
        **options,
        "cells": len(mesh.cells),
        "steps": 0,
    }
    progress("Assembling finite elements", 0.05, 0)

    def advancing(name: str, value: float, step: int) -> None:
        progress(name, 0.05 + 0.9 * value, step)

    if p.model in ("heat", "wave"):
        basis = fem.TensorSpace if method.startswith("q_") else fem.Space
        space = basis(mesh, "H1" if method in ("cg", "q_h1") else "L2", degree)
        start = fem.interpolate(space, lambda x: profile(p, x))
        penalty = float(options["penalty"]) if "penalty" in options else None

        if p.model == "heat":
            history = fem.heat(
                start,
                conductivity=p.parameters["conductivity"],
                source=p.parameters["source"],
                penalty=penalty,
                integrator=str(options["integrator"]),
                end=p.end,
                frames=frames,
                dt=dt,
                max_steps=max_steps,
                progress=advancing,
            )
            native = Native(space, history.coefficients)
            stats["time_integrator"] = "Crank–Nicolson"
        else:
            history, velocity = fem.wave(
                start,
                speed=p.parameters["speed"],
                source=p.parameters["source"],
                penalty=penalty,
                integrator=str(options["integrator"]),
                end=p.end,
                frames=frames,
                dt=dt,
                max_steps=max_steps,
                progress=advancing,
            )
            combined = basis(mesh, space.family, degree, components=2)
            fields = np.stack((history.coefficients, velocity.coefficients), axis=-1)
            native = Native(combined, fields.reshape(frames, combined.ndofs))
            stats["time_integrator"] = "Newmark average acceleration"
        if options["integrator"] == "radau":
            stats["time_integrator"] = f"Radau IIA {2 * stages(degree) - 1}"
        times = history.times
        stats.update(
            steps=history.steps,
            min_dt=p.end / history.steps,
            max_dt=p.end / history.steps,
            spatial_dofs=space.ndofs,
            retained_dofs=space.ndofs
            - (len(space.boundary_dofs()) if space.family == "H1" else 0),
        )
        if isinstance(space, fem.TensorSpace):
            stats["boxes"] = len(space.dofs)
    elif p.model == "burgers":
        if not p.periodic:
            raise ValueError(
                "Use periodic boundaries for smooth Galerkin Burgers or select graph stabilization."
            )
        start = scalar_initial(p, mesh, method, degree, data)
        history = fem.scalar_conservation(
            start,
            lambda u: 0.5 * u * u,
            np.abs,
            viscosity=p.burgers_diffusivity,
            end=p.end,
            frames=frames,
            dt=dt,
            max_steps=max_steps,
            progress=advancing,
        )
        native = Native(start.space, history.coefficients)
        times = history.times
        moment = fem.load(start.space, 1.0).assemble()
        stats.update(
            steps=history.steps,
            min_dt=p.end / history.steps,
            max_dt=p.end / history.steps,
            spatial_dofs=start.space.ndofs,
            retained_dofs=start.space.ndofs,
            balance_drift=float(
                np.max(
                    np.abs((history.coefficients - history.coefficients[0]) @ moment)
                )
            ),
            time_integrator=f"Radau IIA {2 * stages(degree) - 1}",
        )
    elif is_transport(p.family):
        initial = scalar_initial(p, mesh, method, degree, data)
        v = initial.space
        inflow = None
        beta = advection_velocity(p)
        if not p.periodic:
            assert data.state is not None
            node = (np.argmin if beta[0] >= 0 else np.argmax)(mesh.points[:, 0])
            inflow = float(data.state[node, 0])
        flux = {
            "cg": "h1",
            "dg": "upwind",
            "q_h1": "h1",
            "q_supg": "supg",
            "q_dg": "upwind",
            "q_central": "central",
        }.get(method, method)
        integrator = str(options["integrator"])
        history = fem.transport(
            initial,
            beta,
            end=p.end,
            frames=frames,
            dt=dt,
            inflow=inflow,
            mass_factor=mass_factor,
            integrator=integrator,
            method=flux,
            max_steps=max_steps,
            progress=advancing,
        )
        native = Native(v, history.coefficients)
        times = history.times
        stats.update(
            steps=history.steps,
            min_dt=p.end / history.steps,
            max_dt=p.end / history.steps,
            spatial_dofs=v.ndofs,
            retained_dofs=v.ndofs,
            time_integrator="Implicit midpoint"
            if integrator == "midpoint"
            else f"Taylor {transport_order(degree)}",
        )
    else:
        progress("Solving finite element system", 0.2, 0)
        r = _steady(p, mesh, method, data, degree, str(options["solver"]), options)
        progress("Reconstructing fields", 0.9, 0)
        native = Native(
            r.field.space, r.field.coefficients[None], r.flux, r.trace, r.indicators
        )
        times = np.zeros(1)
        stats.update(
            spatial_dofs=r.ndofs,
            retained_dofs=r.system_size,
            residual=r.residual,
            linear_iterations=r.iterations,
            primary_dofs=r.field.space.ndofs,
        )
        if isinstance(r.field.space, fem.TensorSpace):
            stats["boxes"] = len(r.field.space.dofs)
        if r.flux:
            stats["flux_dofs"] = r.flux.space.ndofs
        if r.trace:
            stats["trace_dofs"] = r.trace.space.ndofs
        if r.indicators is not None:
            stats["test_residual"] = float(np.linalg.norm(r.indicators))
    if native.lobatto:
        stats["interpolation"] = "Gauss–Lobatto"
    values = native.vertices(mesh, mesh, np.arange(len(mesh.cells)), range(len(times)))
    progress("Collecting", 1.0, int(stats["steps"]))
    return Solution(p, mesh, original, times, values, stats, native)
