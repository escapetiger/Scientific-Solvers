"""Query-time initial fields, permeability and forcing, separate from observations."""

from dataclasses import dataclass
from math import pi

import numpy as np
from numpy.typing import ArrayLike

from .catalog import BASIC_EQUATIONS
from .mesh import Array, Indices, Mask, Mesh, frozen, real
from .problems import Problem

# Fraction of the interval, then left and right (density, velocity, pressure).
SOD = (
    (0.30, (1.0, 0.75, 1.0), (0.125, 0.0, 0.1)),
    (0.50, (1.0, -2.0, 0.4), (1.0, 2.0, 0.4)),
    (0.50, (1.0, 0.0, 1.0e3), (1.0, 0.0, 0.01)),
    (0.40, (5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095)),
    (0.80, (1.0, -19.59745, 1.0e3), (1.0, -19.59745, 0.01)),
    (0.50, (1.4, 0.0, 1.0), (1.0, 0.0, 1.0)),
    (0.50, (1.4, 0.1, 1.0), (1.0, 0.1, 1.0)),
)


@dataclass(frozen=True, slots=True)
class InputOrigin:
    """Identity of an external query, independent of method and mesh."""

    sample: int
    transfer: str
    digest: str


@dataclass(frozen=True, slots=True, init=False, eq=False)
class Inputs:
    """Primitive values at vertices. Only Darcy has one coefficient per cell.

    For incompressible flow the last input field is the tracer. Its pressure
    is a Lagrange multiplier determined by the solve. All data are detached.
    """

    state: Array | None
    permeability: Array | None
    force: Array | None
    origin: InputOrigin | None

    def __init__(
        self,
        state: ArrayLike | None = None,
        *,
        permeability: ArrayLike | None = None,
        force: ArrayLike | None = None,
        origin: InputOrigin | None = None,
    ) -> None:
        object.__setattr__(self, "origin", origin)
        for name, value in (
            ("state", state),
            ("permeability", permeability),
            ("force", force),
        ):
            object.__setattr__(
                self, name, None if value is None else frozen(real(value, name))
            )

    def source_metadata(self) -> dict[str, int | float | str]:
        if self.origin is None:
            return {}
        return {
            "input_sample": self.origin.sample,
            "input_transfer": self.origin.transfer,
            "input_sha256": self.origin.digest,
        }

    def check(self, problem: Problem, mesh: Mesh) -> None:
        if mesh.bounds != problem.bounds:
            raise ValueError("Mesh and equation bounds differ.")
        n = len(mesh.points)
        if problem.family in BASIC_EQUATIONS:
            if any(
                value is not None
                for value in (self.state, self.permeability, self.force, self.origin)
            ):
                raise ValueError("Basics models use the specified analytic data.")
            return
        if problem.family == "darcy":
            if (
                self.permeability is None
                or self.permeability.shape != (len(mesh.cells),)
                or np.any(self.permeability <= 0.0)
            ):
                raise ValueError("Darcy requires positive cell permeability.")
            if self.state is not None or self.force is not None:
                raise ValueError("Darcy accepts only permeability as field input.")
            return
        ns = problem.family == "ns_incom"
        if self.permeability is not None or (self.force is not None) != ns:
            raise ValueError("Incompatible input fields.")
        if self.force is not None and self.force.shape != (n, 2):
            raise ValueError("Expected two force components per vertex.")
        channels = len(problem.equation.fields) - int(ns)
        if self.state is None or self.state.shape != (n, channels):
            raise ValueError(f"Expected an initial field of shape ({n}, {channels}).")
        check_state(problem, self.state)


def check_state(problem: Problem, values: Array) -> None:
    """Validate primitive point values before a projection can hide extrema."""
    if problem.family.endswith("_cfd") and np.min(values[:, [0, -1]]) <= 0.0:
        raise ValueError("Gas density and pressure must be positive.")
    if problem.family == "swe" and np.min(values[:, 0]) <= 0.0:
        raise ValueError("Water depth must be positive.")
    if problem.family == "diff_sorp" and np.min(values) < 0.0:
        raise ValueError("Concentration must be nonnegative.")
    if problem.family == "1d_reacdiff" and (
        np.min(values) < 0.0 or np.max(values) > 1.0
    ):
        raise ValueError("Initial population fractions must lie in [0, 1].")


def conserved(p: Problem, values: Array) -> Array:
    q = values.copy()
    if p.family.endswith("_cfd"):
        q[:, 1:-1] *= values[:, :1]
        q[:, -1] = values[:, -1] / (p.parameters["gamma"] - 1) + 0.5 * np.sum(
            q[:, 1:-1] * values[:, 1:-1], axis=1
        )
    elif p.family == "swe":
        q[:, 1:] *= values[:, :1]
    return q


def primitive(p: Problem, q: Array) -> Array:
    if p.family.endswith("_cfd") or p.family == "swe":
        if np.any(q[:, 0] <= 0.0):
            raise FloatingPointError("Nonpositive density or depth. Reduce the step.")
        v = q.copy()
        if p.family == "swe":
            v[:, 1:] /= q[:, :1]
        else:
            v[:, 1:-1] /= q[:, :1]
            v[:, -1] = (p.parameters["gamma"] - 1) * (
                q[:, -1] - 0.5 * np.sum(v[:, 1:-1] * q[:, 1:-1], axis=1)
            )
            if np.any(v[:, -1] <= 0.0):
                raise FloatingPointError("Nonpositive pressure. Reduce the step.")
        return v
    return q


def _unit(mesh: Mesh, x: Array, periodic: tuple[int, ...]) -> Array:
    lo, hi = np.asarray(mesh.bounds).T
    a: Array = (x - lo) / (hi - lo)
    for i in periodic:
        a[a[:, i] == 1.0, i] = 0.0
    return a


def _waves(x: Array, rng: np.random.Generator, terms: int = 5) -> Array:
    d = x.shape[1]
    k = rng.integers(1, 4, size=(d, terms)) * rng.choice([-1, 1], (d, terms))
    amp = rng.uniform(-1.0, 1.0, size=terms)
    modes = np.sin(2 * pi * (x @ k + rng.random(terms)))
    return (modes @ amp) / max(float(np.abs(amp).sum()), 1.0e-12)


class UnresolvedProfile(ValueError):
    """The selected mesh does not sample the prescribed initial field."""


def _ball(
    points: Array, radius: float, remedy: str = "Refine the mesh or enlarge the radius."
) -> Mask:
    distances = np.linalg.norm(points, axis=1)
    if np.min(distances) >= radius:
        raise UnresolvedProfile(f"No vertex inside the initial ball. {remedy}")
    return distances < radius


def _gas(p: Problem, x: Array, rng: np.random.Generator) -> Array:
    n, d = x.shape
    a = p.parameters
    profile = p.profile
    if profile.startswith("sod"):
        location, left, right = SOD[int(profile[-1]) - 1]
        return np.where(x[:, 0, None] < location, left, right)
    if profile == "shock":
        left_state, right_state = rng.uniform(
            [1.0, -0.5, 10.0], [10.0, 0.5, 100.0], (2, 3)
        )
        shock: Array = np.where(
            x[:, 0, None] < rng.uniform(0.3, 0.7), left_state, right_state
        )
        return shock
    if profile == "quadrants":
        regions = (x[:, 0] >= 0.5).astype(int) + 2 * (x[:, 1] >= 0.5)
        quadrants: Array = np.array(
            [
                [0.5, 0.0, 0.0, 0.1],
                [0.1, 0.0, 1.0, 1.0],
                [0.1, 1.0, 0.0, 1.0],
                [0.1, 0.0, 0.0, 0.01],
            ]
        )[regions]
        return quadrants
    state = np.zeros((n, d + 2))
    state[:, 0] = 1.0
    state[:, -1] = 1.0 / (a["gamma"] * a["mach"] ** 2)
    if profile == "blast":
        inside = _ball(
            x - 0.5,
            0.05,
            "For BlastWave try four intervals per axis on a structured mesh.",
        )
        state[:, -1] = np.where(inside, 100.0, 0.1)
    elif profile == "kelvin_helmholtz":
        upper = x[:, 1] > 0.5 + 0.005 * np.sin(8 * pi * x[:, 0])
        state[:, 0] = 2 * np.where(upper, 1.0, a["ratio"]) / (1 + a["ratio"])
        state[:, 1] = np.where(upper, 1.0, -1.0)
    elif profile == "orszag_tang":
        state[:, 0] = a["gamma"] ** 2
        state[:, 1] = -np.sin(2 * pi * x[:, 1])
        state[:, 2] = np.sin(2 * pi * x[:, 0])
        state[:, -1] = a["gamma"]
    elif profile == "turbulence":
        # Fourier coefficients normal to their wave vector give a solenoidal input.
        k = rng.integers(1, 4, (d, 8)) * rng.choice([-1, 1], (d, 8))
        b = rng.normal(size=k.shape)
        b -= k * np.sum(k * b, axis=0) / np.sum(k * k, axis=0)
        state[:, 1:-1] = np.sin(2 * pi * (x @ k + rng.random(8))) @ b.T
        state[:, 1:-1] /= max(
            1e-10, float(np.sqrt(np.mean(np.sum(state[:, 1:-1] ** 2, axis=1))))
        )
    elif profile == "random":
        if d == 1:
            # Positive offsets and wave amplitudes span separate decades
            # for density and pressure in the 1D random-flow generator.
            for j, scale in ((0, 1.0), (-1, 10.0)):
                offset, amplitude = scale * 10.0 ** rng.uniform(size=2)
                state[:, j] = offset + 0.5 * amplitude * (1.0 + _waves(x, rng))
            state[:, 1] = a["mach"] * (_waves(x, rng) + rng.uniform(-0.5, 0.5))
        else:
            density, temperature = rng.uniform(0.1, 10.0, size=2)
            for j, mean in ((0, density), (-1, density * temperature)):
                wave = _waves(x, rng)
                amplitude = rng.uniform(0.01, 0.2)
                state[:, j] = mean * (
                    1.0 + amplitude * wave / max(0.25, float(np.abs(wave).mean()))
                )
            velocity = np.stack([_waves(x, rng) for _ in range(d)], axis=1)
            rms = float(np.sqrt(np.mean(np.sum(velocity**2, axis=1))))
            state[:, 1:-1] = velocity * (
                a["mach"] * np.sqrt(a["gamma"] * temperature) / max(1.0e-10, rms)
            )
    return state


def initial_fields(p: Problem, mesh: Mesh) -> Inputs:
    """Generate an independent development realization on the requested mesh."""
    if mesh.bounds != p.bounds:
        raise ValueError("Mesh and equation bounds differ.")
    if p.family in BASIC_EQUATIONS:
        return Inputs()
    rng = np.random.default_rng(p.seed)
    x = _unit(mesh, mesh.points, p.periodic)
    n = len(x)
    a = p.parameters
    mode = p.profile
    if p.family == "darcy":
        centers = _unit(mesh, mesh.centers, ())
        if mode == "uniform":
            values = np.full(len(centers), a["high"])
        else:
            level = (
                _waves(centers, rng, 12) if mode == "binary" else centers[:, 0] - 0.5
            )
            values = np.where(level > 0.0, a["high"], a["low"])
        return Inputs(permeability=values)
    force = None
    if p.family.endswith("_cfd"):
        state = _gas(p, x, rng)
    elif p.family == "swe":
        state = np.zeros((n, 3))
        state[:, 0] = a["outer"]
        if mode == "radial":
            center = np.mean(np.asarray(p.bounds), axis=1)
            state[_ball(mesh.points - center, a["radius"]), 0] = a["inner"]
    elif p.family == "ns_incom":
        state = np.zeros((n, 3))
        force = np.zeros((n, 2))
        if mode == "vortex":
            s, t = 2 * pi * x.T
            state[:, 0] = np.sin(s) * np.cos(t)
            state[:, 1] = -np.cos(s) * np.sin(t)
            state[:, 2] = np.sin(s) * np.sin(t)
        elif mode == "random":
            state = np.stack([_waves(x, rng, 8) for _ in range(3)], axis=1)
            force = a["force"] * np.stack([_waves(x, rng, 5) for _ in range(2)], axis=1)
        state[:, :2] *= a["speed"]
        if p.boundary == "no_slip":
            state[mesh.boundary_nodes, :2] = 0.0
    elif p.family == "2d_reacdiff":
        if mode == "noise":
            state = rng.normal(size=(n, 2))
            if p.periodic:
                state = state[mesh.identify(p.periodic)]
        elif mode == "spots":
            state = np.column_stack(
                (np.sin(4 * pi * x[:, 0]) * np.cos(4 * pi * x[:, 1]), np.zeros(n))
            )
        else:
            state = np.full((n, 2), 0.2)
        state *= a["amplitude"]
    elif p.family == "diff_sorp":
        value = (
            rng.uniform(0.0, 2 * a["concentration"])
            if mode == "constant"
            else a["concentration"]
        )
        state = np.full((n, 1), value)
    else:
        z = (x[:, 0] + a.get("phase", 0.0)) % 1.0
        if mode == "uniform":
            wave = np.ones(n)
        elif mode == "gaussian":
            wave = np.exp(-80.0 * (z - 0.5) ** 2)
        elif mode == "sine":
            wave = np.sin(2 * pi * z)
        else:
            wave = _waves(z[:, None], rng)
            if mode == "positive":
                wave = np.abs(wave)
        state = a["amplitude"] * wave[:, None]
    data = Inputs(state, force=force)
    data.check(p, mesh)
    return data


def prolong(data: Inputs, mesh: Mesh, selected: Indices) -> Inputs:
    """Linear restriction to two nested private centroids. Preserve each material."""

    def extend(values: Array | None) -> Array | None:
        if values is None:
            return None
        local = values[mesh.cells[selected]]
        center = local.mean(axis=1)
        second = (local[:, 1:].sum(axis=1) + center) / (mesh.dimension + 1)
        return np.vstack((values, center, second))

    coeff = data.permeability
    if coeff is not None:
        q = mesh.dimension + 1
        child = np.repeat(coeff[selected], q)
        coeff = np.concatenate(
            (
                np.delete(coeff, selected),
                np.delete(child, np.arange(0, len(child), q)),
                child,
            )
        )
    return Inputs(
        extend(data.state),
        permeability=coeff,
        force=extend(data.force),
        origin=data.origin,
    )
