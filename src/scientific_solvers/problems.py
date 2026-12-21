"""Physical queries without a mesh, method, model, or target solution."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import pi
from types import MappingProxyType

from ._checks import count, number, positive
from .catalog import ALL_EQUATIONS, BASIC_EQUATIONS, PRESETS, Bounds, Equation, model_id


def check_bounds(values: Sequence[Sequence[float]], dimension: int) -> Bounds:
    if len(values) != dimension:
        raise ValueError(f"Expected {dimension} axis intervals.")
    result = []
    for interval in values:
        if len(interval) != 2:
            raise ValueError("An axis needs two endpoints.")
        a, b = (number(x, "endpoint") for x in interval)
        positive(b - a, "axis length")
        result.append((a, b))
    return tuple(result)


def _check_data(family: str, values: Mapping[str, float]) -> None:
    for key, v in values.items():
        if (
            key
            in {
                "nu",
                "rho",
                "du",
                "dv",
                "eta",
                "zeta",
                "k_f",
                "concentration",
                "inlet",
                "speed",
                "force",
            }
            and v < 0
        ):
            raise ValueError(f"{key} must be nonnegative.")
        if key in {
            "diffusion",
            "conductivity",
            "lame_lambda",
            "shear_modulus",
            "curl_weight",
            "div_weight",
            "mass_weight",
            "density",
            "n_f",
            "mach",
            "ratio",
            "low",
            "high",
            "gravity",
            "radius",
            "inner",
            "outer",
        }:
            positive(v, key)
    if family == "burgers_1d":
        positive(values["nu"], "viscosity")
        if abs(values["contrast"]) >= 1:
            raise ValueError("Cole–Hopf contrast must have magnitude below one.")
    if model_id(family) == "wave":
        positive(values["speed"], "speed")
    if "gamma" in values and values["gamma"] <= 1:
        raise ValueError("The ratio of specific heats must exceed one.")
    if "porosity" in values and not 0 < values["porosity"] < 1:
        raise ValueError("Porosity must lie strictly between zero and one.")
    if family == "1d_reacdiff" and not 0 <= values["amplitude"] <= 1:
        raise ValueError("The initial fraction must be in [0, 1].")
    if family == "darcy" and values["low"] > values["high"]:
        raise ValueError("Minimum permeability exceeds maximum permeability.")


@dataclass(frozen=True, slots=True, init=False)
class Problem:
    """A Basics model, PDEBench family or specific file preset with explicit overrides.

    The filename selects physical defaults. It never loads a label or implies
    that a generated initial condition is an official sample.
    """

    family: str
    profile: str
    boundary: str
    bounds: Bounds
    parameters: Mapping[str, float]
    end: float
    seed: int
    preset: str | None

    def __init__(
        self,
        family: str,
        *,
        preset: str | None = None,
        parameters: Mapping[str, float] | None = None,
        bounds: Sequence[Sequence[float]] | None = None,
        boundary: str | None = None,
        profile: str | None = None,
        end: float | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(family, str) or family not in ALL_EQUATIONS:
            raise ValueError(f"Unknown Basics model or PDEBench family {family!r}.")
        spec = ALL_EQUATIONS[family]
        choice = PRESETS.get(preset) if isinstance(preset, str) else None
        if preset is not None and (not choice or choice.family != family):
            raise ValueError("Choose a published preset for this equation.")
        if boundary is None:
            boundary = choice.boundary if choice else spec.boundaries[0]
        if profile is None:
            profile = choice.profile if choice else spec.profiles[0]
        if boundary not in spec.boundaries or profile not in spec.profiles:
            raise ValueError(
                "Unsupported boundary or initial profile for this equation."
            )
        values = dict(spec.defaults)
        if choice:
            values.update(choice.parameters)
        if parameters is not None:
            if (
                not isinstance(parameters, Mapping)
                or not set(parameters) <= values.keys()
            ):
                raise ValueError(f"Allowed parameters are {', '.join(values)}.")
            values.update({k: number(x, k) for k, x in parameters.items()})
        _check_data(family, values)
        interval = choice.interval if choice and choice.interval else spec.interval
        domain = check_bounds(
            bounds if bounds is not None else (interval,) * spec.dimension,
            spec.dimension,
        )
        if end is None:
            end = choice.end if choice and choice.end is not None else spec.end
        duration = number(end, "end")
        if duration != 0 if spec.end == 0 else duration <= 0:
            raise ValueError(
                "Use zero duration for steady problems and positive duration for transient equations."
            )
        count(seed, "seed", 0)
        if seed > 2**32 - 1:
            raise ValueError("Seed must fit an unsigned 32-bit integer.")
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "boundary", boundary)
        object.__setattr__(self, "parameters", MappingProxyType(values))
        object.__setattr__(self, "bounds", domain)
        object.__setattr__(self, "end", duration)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "preset", preset)

    @classmethod
    def from_filename(cls, filename: str, *, seed: int = 0) -> Problem:
        if filename not in PRESETS:
            raise ValueError("Unknown PDEBench filename.")
        return cls(PRESETS[filename].family, preset=filename, seed=seed)

    @property
    def model(self) -> str:
        return model_id(self.family)

    @property
    def burgers_diffusivity(self) -> float:
        """PDEBench reports π times the kinematic viscosity of the scalar law."""
        if self.model != "burgers":
            raise ValueError("Expected a Burgers problem.")
        return (
            self.parameters["nu"] / pi
            if self.family == "burgers"
            else self.parameters["nu"]
        )

    @property
    def equation(self) -> Equation:
        return ALL_EQUATIONS[self.family]

    @property
    def resolution(self) -> int:
        """Initial intervals per axis for interactive use and CLI defaults."""
        if (
            self.family == "1d_cfd"
            and max(self.parameters["eta"], self.parameters["zeta"]) >= 0.1
        ):
            return 24
        if self.family in BASIC_EQUATIONS:
            return (16, 8, 2)[self.equation.dimension - 1]
        if self.family == "2d_cfd":
            if (
                self.profile == "kelvin_helmholtz"
                or max(self.parameters["eta"], self.parameters["zeta"]) >= 0.1
            ):
                return 6
            return 12
        if self.family == "swe":
            return 24
        return (48, 16, 4)[self.equation.dimension - 1]

    @property
    def periodic(self) -> tuple[int, ...]:
        if self.boundary == "periodic":
            return tuple(range(self.equation.dimension))
        return (0,) if self.boundary == "shear" else ()

    def to_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "preset": self.preset,
            "profile": self.profile,
            "boundary": self.boundary,
            "parameters": dict(self.parameters),
            "bounds": [list(q) for q in self.bounds],
            "end": self.end,
            "seed": self.seed,
        }
