"""Analytic data for checking algorithms on controlled model problems."""

from dataclasses import dataclass

import numpy as np

from .catalog import BASIC_EQUATIONS, model_id
from .mesh import Array
from .problems import Problem


def velocity(p: Problem) -> Array:
    """Physical advection velocity in domain coordinates."""
    if p.family == "advection":
        return np.array([p.parameters["beta"]])
    if p.model != "advection":
        raise ValueError("Choose a linear advection model.")
    return np.array([p.parameters["v" + k] for k in "xyz"[: len(p.bounds)]])


def profile(p: Problem, points: Array) -> Array:
    """Evaluate the forcing or initial profile of a Basics problem."""
    if p.family not in BASIC_EQUATIONS:
        raise ValueError("Analytic profiles require a Basics model.")
    limits = np.asarray(p.bounds)
    x = (points - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    if p.model in ("advection", "burgers"):
        return modes(p, 0.0)[0](points)
    if p.model in ("wave", "heat"):
        frequency = np.ones(len(p.bounds))
        if p.profile == "second_mode":
            frequency[0] = 2.0
        shape = np.prod(np.sin(np.pi * frequency * x), axis=-1)
        if p.profile == "gaussian":
            shape *= np.exp(-50 * np.sum((x - 0.5) ** 2, axis=-1))
        shape = np.where(np.any((x <= 0) | (x >= 1), axis=-1), 0.0, shape)
        return np.asarray(p.parameters["amplitude"] * shape)
    if p.profile == "sine":
        scale = np.prod(np.sin(np.pi * x), axis=-1)
    elif p.profile == "gaussian":
        scale = np.exp(-50 * np.sum((x - 0.5) ** 2, axis=-1))
    else:
        scale = np.ones(x.shape[:-1])
    if p.model == "poisson":
        return np.asarray(p.parameters["source"] * scale)
    d = len(p.bounds)
    direction = np.array([p.parameters["f" + k] for k in "xyz"[:d]])
    if p.profile == "eigenmode":
        sine = np.sin(np.pi * x)
        if p.model == "maxwell":
            # Component i is independent of its own coordinate.
            sine = np.stack(
                [np.prod(np.delete(sine, i, axis=-1), axis=-1) for i in range(d)],
                axis=-1,
            )
        return np.asarray(direction * sine)
    if p.profile == "manufactured":
        # Apply the constant-coefficient Navier operator to a clamped sine mode.
        frequencies = np.pi / (limits[:, 1] - limits[:, 0])
        mu = p.parameters["shear_modulus"]
        lam = p.parameters["lame_lambda"]
        sine = np.sin(np.pi * x)
        gradient = np.cos(np.pi * x) * frequencies
        shape = np.prod(sine, axis=-1)
        hessian_action = -shape[..., None] * frequencies**2 * direction
        for i in range(d):
            for j in range(i):
                cross = (
                    gradient[..., i]
                    * gradient[..., j]
                    * np.prod(np.delete(sine, [i, j], axis=-1), axis=-1)
                )
                hessian_action[..., i] += cross * direction[j]
                hessian_action[..., j] += cross * direction[i]
        return np.asarray(
            mu * np.sum(frequencies**2) * shape[..., None] * direction
            - (lam + mu) * hessian_action
        )
    return np.asarray(scale[..., None] * direction)


def references(family: str) -> dict[str, dict[str, float]]:
    """Profiles with known solutions and their coefficient constraints."""
    if family not in BASIC_EQUATIONS:
        return {}
    if model_id(family) in ("advection", "burgers"):
        return {name: {} for name in BASIC_EQUATIONS[family].profiles}
    if model_id(family) in ("heat", "wave"):
        return {"sine": {"source": 0.0}, "second_mode": {"source": 0.0}}
    if model_id(family) == "poisson":
        return {"sine": {}, "uniform": {}} if family == "poisson_1d" else {"sine": {}}
    if model_id(family) == "elasticity":
        return {"manufactured": {}}
    return {"eigenmode": {}}


def has_reference(p: Problem) -> bool:
    required = references(p.family).get(p.profile)
    return required is not None and all(
        p.parameters[k] == v for k, v in required.items()
    )


@dataclass(frozen=True, slots=True)
class Mode:
    """One exact field at a fixed time, in physical coordinates.

    The workbench evaluates these same numeric parameters at a moving probe.
    Only the finite set of shape functions below is used, never executable text.
    """

    shape: str
    scale: float
    origin: tuple[float, ...]
    frequency: tuple[float, ...]
    phase: tuple[float, ...]
    offset: float = 0.0
    contrast: float = 0.0

    def __call__(self, points: Array) -> Array:
        theta = (points - self.origin) * self.frequency + self.phase
        if self.shape == "uniform":
            values = np.ones(theta.shape[:-1])
        elif self.shape == "gaussian":
            values = np.exp(-3.0 * np.sum(1.0 + np.cos(theta), axis=-1))
        elif self.shape == "waves":
            values = np.cos(np.sum(theta, axis=-1)) + 0.25 * np.sin(2 * theta[..., 0])
        elif self.shape == "cole_hopf":
            angle = theta[..., 0]
            values = np.sin(angle) / (1.0 + self.contrast * np.cos(angle))
        elif self.shape == "parabola":
            values = theta[..., 0] * (1.0 - theta[..., 0])
        else:
            values = np.prod(np.sin(theta), axis=-1)
        return np.asarray(self.offset + self.scale * values)


def _translation(p: Problem, t: float) -> Mode:
    lower, upper = np.asarray(p.bounds).T
    k = 2 * np.pi / (upper - lower)
    return Mode(
        p.profile,
        p.parameters["amplitude"],
        tuple(lower),
        tuple(k),
        tuple(p.parameters["phase"] - t * velocity(p) * k),
    )


def modes(p: Problem, t: float) -> tuple[Mode, ...]:
    """Closed-form solution components. No benchmark label enters this path."""
    if not has_reference(p):
        return ()
    if p.model == "advection":
        return (_translation(p, t),)
    if p.model == "burgers":
        # Galilean shift of u = -2ν ∂x log(1 + a exp(-ν k²t) cos(kx)).
        lower_x, upper_x = p.bounds[0]
        wave = 2 * np.pi / (upper_x - lower_x)
        nu = p.burgers_diffusivity
        mean = p.parameters["mean"]
        amplitude = p.parameters["contrast"] * np.exp(-nu * wave**2 * t)
        phase = p.parameters["phase"] - mean * wave * t
        return (
            Mode(
                "cole_hopf",
                2 * nu * wave * amplitude,
                (lower_x,),
                (wave,),
                (phase,),
                mean,
                amplitude,
            ),
        )
    a = p.parameters
    lower, upper = np.asarray(p.bounds).T
    k = np.pi / (upper - lower)
    if p.profile == "second_mode":
        k[0] *= 2.0
    eigenvalue = float(k @ k)
    zero = (0.0,) * len(k)

    def sine(
        scale: float,
        offset: float = 0.0,
        *,
        axis: int | None = None,
        transverse: bool = False,
    ) -> Mode:
        active = np.ones(len(k), dtype=bool)
        if axis is not None:
            active = np.arange(len(k)) == axis
            if transverse:
                active = ~active
        # The unit factor on an inactive axis is sin(π/2).
        return Mode(
            "sine",
            float(scale),
            tuple(lower),
            tuple(np.where(active, k, 0.0)),
            tuple(np.where(active, 0.0, np.pi / 2)),
            offset,
        )

    if p.model == "poisson":
        scale = a["source"] / a["conductivity"]
        if p.profile == "sine":
            return (sine(scale / eigenvalue, a["boundary_value"]),)
        length = float(upper[0] - lower[0])
        return (
            Mode(
                "parabola",
                0.5 * scale * length**2,
                tuple(lower),
                (1.0 / length,),
                zero,
                a["boundary_value"],
            ),
        )
    if p.model == "heat":
        return (sine(a["amplitude"] * np.exp(-a["conductivity"] * eigenvalue * t)),)
    if p.model == "wave":
        omega = a["speed"] * np.sqrt(eigenvalue)
        phases = np.array([np.cos(omega * t), -np.sin(omega * t)])
        phases[np.abs(phases) < 16 * np.finfo(float).eps] = 0.0
        return sine(a["amplitude"] * phases[0]), sine(
            a["amplitude"] * phases[1] * omega
        )
    amplitude = [a["f" + axis] for axis in "xyz"[: len(k)]]
    if p.profile == "manufactured":
        return tuple(sine(v) for v in amplitude)
    if p.model == "maxwell":
        return tuple(
            sine(
                v
                / (a["mass_weight"] + a["curl_weight"] * np.sum(np.delete(k, i) ** 2)),
                axis=i,
                transverse=True,
            )
            for i, v in enumerate(amplitude)
        )
    return tuple(
        sine(v / (a["mass_weight"] + a["div_weight"] * k[i] ** 2), axis=i)
        for i, v in enumerate(amplitude)
    )


def exact(p: Problem, points: Array, t: float) -> Array | None:
    """Evaluate every known component or return None for an unverified profile."""
    components = modes(p, t)
    if not components:
        return None
    return np.stack([mode(points) for mode in components], axis=-1)
