"""Spatially discrete weak problems and time stepping for PDEBench families."""

from collections.abc import Callable
from functools import lru_cache
from math import ceil

import numpy as np

from .._checks import count, positive
from ..basics import profile
from ..fem import CellData, diffusion, load
from ..fem import Space as PolynomialSpace
from ..inputs import Inputs, conserved, primitive
from ..mesh import Array
from ..problems import Problem
from ..representation import Native
from ..solution import Diagnostics, Solution
from .condensation import Elements, Reduced, factor
from .laws import Transport
from .projection import Projection
from .space import Constrained, Space, diagonal

type Progress = Callable[[str, float, int], None]
_EMPTY = np.array([], dtype=np.int64)


def _darcy(
    p: Problem, s: Space, data: Inputs, e: Elements | None, stats: Diagnostics
) -> Array:
    # The neural element uses the uncondensed Darcy forms on its refined
    # host. A constant lifting satisfies all four essential traces.
    assert data.permeability is not None and e is not None
    a = diffusion(s.basis, CellData(data.permeability)).assemble()
    rhs = load(s.basis, p.parameters["beta"]).assemble()
    free = np.setdiff1d(np.arange(s.size), s.boundary)
    field = factor(a, s.boundary, e)(rhs)
    stats["residual"] = float(np.linalg.norm((a @ field - rhs)[free], np.inf))
    return (field[s.view] + p.parameters["boundary_value"])[None, :, None]


def _sorption(
    p: Problem, s: Space, e: Elements | None
) -> Callable[[Array, float], Array]:
    a = p.parameters
    k = s.stiffness(a["diffusion"], dirichlet=(-1,))
    right = s.left[s.faces.tags == 1].ravel()
    left = s.left[s.faces.tags == -1].ravel()
    fixed = _EMPTY if s.dg else left
    lift = (k @ np.full(s.size, a["inlet"])) if s.dg else np.zeros(s.size)
    # The generator's right ghost value is -D times the outward derivative.
    robin = np.zeros(s.size)
    robin[right] = 1.0
    k += diagonal(robin)
    retard = (1.0 - a["porosity"]) * a["density"] * a["k_f"] * a["n_f"] / a["porosity"]

    def step(v: Array, dt: float) -> Array:
        mass = s.mass * (
            1 + retard * (np.maximum(0.0, v[:, 0]) + 1.0e-6) ** (a["n_f"] - 1)
        )
        result = factor(diagonal(mass) + dt * k, fixed, e)(
            mass * v[:, 0] + dt * lift, a["inlet"]
        )
        if result.min() < -1.0e-8:
            raise FloatingPointError(
                "Negative concentration. Reduce the step or refine the mesh."
            )
        return result[:, None]

    return step


def _reaction(
    p: Problem, s: Space, e: Elements | None
) -> Callable[[Array, float], Array]:
    a = p.parameters
    logistic = p.family == "1d_reacdiff"
    coefficients = (a["nu"],) if logistic else (a["du"], a["dv"])

    @lru_cache(maxsize=4)
    def heat(dt: float, k: float) -> Constrained | Reduced:
        return factor(diagonal(s.mass) + dt * k * s.unit_diffusion, _EMPTY, e)

    def step(v: Array, dt: float) -> Array:
        if logistic:
            growth = np.expm1(dt * a["rho"])
            reaction = (1.0 + growth) * v / (1.0 + growth * v)
        else:
            u, w = v.T
            reaction = v + dt * np.column_stack((u - u**3 - w - a["k"], u - w))
        return np.column_stack(
            [heat(dt, k)(s.mass * reaction[:, i]) for i, k in enumerate(coefficients)]
        )

    return step


def _admissible(q: Array, gas: bool) -> bool:
    """Positive depth for water, or positive density and internal energy for gas."""
    rho = q[:, 0]
    if not gas:
        return bool(np.isfinite(q).all() and (rho > 0.0).all())
    return bool(
        np.isfinite(q).all()
        and (rho > 0.0).all()
        and (q[:, -1] * rho > 0.5 * np.sum(q[:, 1:-1] ** 2, axis=1)).all()
    )


class Flow:
    """IMEX transport, viscous work and optional pressure projection."""

    def __init__(
        self, p: Problem, s: Space, data: Inputs, e: Elements | None, initial: Array
    ):
        self.p = p
        self.s = s
        self.law = Transport(p, s)
        self.two_stage = (
            self.law.gas and p.boundary == "periodic"
        ) or p.family == "swe"
        self.limited_stages = 0
        self.unfiltered_stages = 0
        self.force = s.restrict(data.force) if data.force is not None else None
        self.projection = Projection(s) if self.force is not None else None
        self.pressure = np.zeros(s.size)
        # Filter increments with an implicit share of graph viscosity.
        # The pressure predictor instead uses physical velocity diffusion
        # and a diagonal mass for the monotone explicit tracer step.
        base = (
            diagonal(np.zeros(s.size))
            if self.projection is not None
            else 0.125 * self.law.dissipation(initial)
        )
        self.explicit = base
        if p.model == "burgers":
            base = base + p.burgers_diffusivity * s.unit_diffusion

        large = self.law.large_volume
        filters: list[int | None] = []
        self.filters = filters

        @lru_cache(maxsize=4)
        def implicit(dt: float, velocity: bool) -> Constrained | Reduced:
            a = diagonal(s.mass) + dt * base
            if velocity:
                a += dt * p.parameters["nu"] * s.unit_diffusion
            system = factor(a, s.boundary if velocity else _EMPTY, e, wave_filter=large)
            if large:
                linear = system.factor if isinstance(system, Reduced) else system
                filters.append(linear.sweeps)
            return system

        self.implicit = implicit

    def _wave_stage(self, q: Array, dt: float) -> Array:
        high, low = self.law.wave_loads(q, primitive(self.p, q))

        def update(load: Array) -> Array:
            if self.s.dg:
                return q + dt * load / self.s.mass[:, None]
            return q + self.implicit(dt, False)(dt * load)

        candidate = update(high)
        if _admissible(candidate, self.law.gas):
            return candidate
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Nonfinite wave stage. Reduce the step.")
        # One scalar for every node and component preserves the conservation
        # constraints. Local component clipping would violate these balances.
        self.limited_stages += 1
        safe = update(low)
        if not self.s.dg and not _admissible(safe, self.law.gas):
            # In a fast flow the SPD filter on the increment can
            # destroy positivity even for the low-order graph flux. Use
            # its unfiltered lumped bound for this convex correction.
            self.unfiltered_stages += 1
            safe = q + dt * low / self.s.mass[:, None]
        if not _admissible(safe, self.law.gas):
            raise FloatingPointError("No positive wave stage. Reduce the step.")
        for _ in range(24):
            candidate = 0.5 * (safe + candidate)
            if _admissible(candidate, self.law.gas):
                return candidate
        return safe

    def step(self, q: Array, dt: float) -> Array:
        if self.two_stage:
            first = self._wave_stage(q, dt)
            return 0.5 * (q + self._wave_stage(first, dt))
        s = self.s
        v = primitive(self.p, q)
        rhs = self.law.residual(q, v) - self.law.dissipate(q, v) + self.explicit @ q
        if self.force is not None:
            rhs[:, :2] += s.mass[:, None] * self.force * v[:, 2, None]
        load = s.mass[:, None] * q + dt * rhs
        if self.projection is None:
            return self.implicit(dt, False)(load)
        velocity = self.implicit(dt, True)(load[:, :2])
        tracer = self.implicit(dt, False)(load[:, 2])
        projected, self.pressure = self.projection(
            np.column_stack((velocity, tracer)), dt
        )
        return projected


def _bound(p: Problem, dt: float | None) -> float:
    bound = positive(dt, "time step") if dt is not None else p.end / 40.0
    if p.family == "2d_reacdiff":
        bound = min(bound, 0.025)
    elif p.family == "1d_reacdiff":
        bound = min(bound, 1.0 / max(p.parameters["rho"], 1.0))
    return bound


def _reaction_limit(v: Array) -> float:
    return 0.5 / (1.0 + float(np.max(v[:, 0] ** 2)))


def _minimum_steps(delta: float, bound: float) -> int:
    if not bound > 0 or not np.isfinite(delta / bound):
        raise ValueError("No admissible finite time step.")
    return max(1, ceil(delta / bound - 1.0e-12))


def _initial(p: Problem, s: Space, data: Inputs) -> Array:
    if p.family == "burgers_1d":
        return s.control(profile(p, s.basis.nodes)[:, None])
    assert data.state is not None
    return s.restrict(data.state)


def initial_steps(
    p: Problem, s: Space, data: Inputs, *, frames: int, dt: float | None
) -> int:
    """Preview a single trajectory at its initial stability limit.

    Nonlinear dynamics can change the admissible step size during the run.
    """
    delta = p.end / (frames - 1)
    bound = _bound(p, dt)
    initial = _initial(p, s, data)
    limit = float("inf")
    if p.family == "2d_reacdiff":
        limit = _reaction_limit(initial)
    elif p.family not in ("1d_reacdiff", "diff_sorp"):
        limit = Transport(p, s).step_limit(initial)
    if not limit > 0:
        raise ValueError("No admissible finite time step.")
    n = _minimum_steps(delta, bound)
    while delta / n > limit * (1 + 1e-12):
        n *= 2
    return n * (frames - 1)


def evolve(
    p: Problem,
    s: Space,
    data: Inputs,
    *,
    elements: Elements | None,
    frames: int,
    dt: float | None,
    max_steps: int,
    progress: Progress,
) -> Solution:
    """Take bounded steps, cut exactly at requested observations, fail on invalid states."""
    method = "dg" if s.dg else ("noem" if elements else "cg")
    stats: Diagnostics = {
        **data.source_metadata(),
        "spatial_dofs": s.size,
        "retained_dofs": s.size if elements is None else len(elements.trace),
        "cells": len(s.mesh.cells),
        "steps": 0,
    }
    if elements is None:
        stats.update(degree=s.degree, basis="Bernstein")
    native = None
    progress("Assembling", 0.0, 0)
    if p.family == "darcy":
        values = _darcy(p, s, data, elements, stats)
        times = np.zeros(1)
    else:
        count(frames, "frames", 2)
        times = np.linspace(0.0, p.end, frames)
        if p.model == "burgers" and elements is None:
            stats.update(scheme="graph", time_integrator="Graph IMEX")
        q = conserved(p, _initial(p, s, data))
        initial_integral = s.mass @ q
        flow = None
        bound = _bound(p, dt)
        step: Callable[[Array, float], Array]
        if p.family == "diff_sorp":
            step = _sorption(p, s, elements)
            q[s.left[s.faces.tags == -1].ravel(), 0] = p.parameters["inlet"]
        elif p.family in ("1d_reacdiff", "2d_reacdiff"):
            step = _reaction(p, s, elements)
        else:
            flow = Flow(p, s, data, elements, primitive(p, q))
            if flow.projection:
                q, _ = flow.projection(q, 1.0)
            step = flow.step

        # At degree one the physical vertex representation is complete.
        history = (
            np.empty((frames, s.size * len(p.equation.fields)))
            if s.degree > 1 or p.family == "burgers_1d"
            else None
        )

        def observe(v: Array, index: int) -> Array:
            result = primitive(p, v)
            if flow is not None and flow.projection is not None:
                result = np.column_stack((result, flow.pressure))
            if history is not None:
                nodal = s.nodal(result)
                history[index] = nodal.ravel()
                if s.degree > 1:
                    result = nodal
            return np.asarray(result[s.view])

        delta = p.end / (frames - 1)
        minimum = _minimum_steps(delta, bound)
        if minimum * (frames - 1) > max_steps:
            raise ValueError("Requested time step exceeds the step budget.")
        values = np.empty((frames, len(s.view), len(p.equation.fields)))
        values[0] = observe(q, 0)
        steps = 0
        shortest = delta
        longest = 0.0
        for frame in range(1, frames):
            elapsed = 0.0
            while elapsed < delta * (1.0 - 1.0e-12):
                if steps >= max_steps:
                    raise ValueError(
                        "Step budget exhausted. Shorten the horizon or coarsen the mesh."
                    )
                limit = delta / minimum
                if flow:
                    limit = min(limit, flow.law.step_limit(primitive(p, q)))
                if p.family == "2d_reacdiff":
                    limit = min(limit, _reaction_limit(q))
                if not 0.0 < limit or not np.isfinite(limit):
                    raise FloatingPointError("No admissible finite time step.")
                # Dyadic subdivision keeps matrix factorizations reusable.
                step_size = delta / minimum
                while step_size > limit * (1.0 + 1.0e-12):
                    step_size *= 0.5
                if step_size > delta - elapsed + 1.0e-12 * delta:
                    step_size = delta - elapsed
                q = step(q, step_size)
                if not np.isfinite(q).all():
                    raise FloatingPointError("Nonfinite field during time integration.")
                elapsed += step_size
                steps += 1
                shortest = min(shortest, step_size)
                longest = max(longest, step_size)
                if steps == 1 or steps % 10 == 0 or elapsed >= delta * (1.0 - 1.0e-12):
                    progress(
                        "Advancing",
                        min(1.0, ((frame - 1) * delta + elapsed) / p.end),
                        steps,
                    )
            values[frame] = observe(q, frame)
        stats.update(steps=steps, min_dt=shortest, max_dt=longest)
        if p.periodic and (p.family.endswith("_cfd") or p.model == "burgers"):
            stats["balance_drift"] = float(
                np.max(np.abs(s.mass @ q - initial_integral))
            )
        if p.family == "swe" and p.boundary != "outflow":
            stats["balance_drift"] = float(abs(s.mass @ q[:, 0] - initial_integral[0]))
        if history is not None:
            v = PolynomialSpace(
                s.mesh,
                s.basis.family,
                s.degree,
                components=len(p.equation.fields),
                periodic=s.periodic,
            )
            native = Native(v, history)
            if native.lobatto:
                stats["interpolation"] = "Gauss–Lobatto"
        if flow and flow.two_stage:
            stats["limited_stages"] = flow.limited_stages
            stats["unfiltered_stages"] = flow.unfiltered_stages
        if flow and flow.filters:
            counts = [n for n in flow.filters if n is not None]
            stats.update(
                iterative_forms=len(counts),
                direct_forms=len(flow.filters) - len(counts),
                max_jacobi_sweeps=max(counts, default=0),
            )
        if flow and flow.projection:
            stats["weak_divergence"] = flow.projection.residual
    if elements:
        stats.update(elements.diagnostics())
    progress("Collecting", 1.0, int(stats["steps"]))
    return Solution(p, s.mesh, method, times, values, stats, native)
