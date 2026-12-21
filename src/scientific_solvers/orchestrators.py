"""Query-time policies composing a fitted field operator and a classical scheme."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import hypot, pi, sqrt
from sys import maxsize
from time import perf_counter
from typing import Any, NamedTuple

from numpy.typing import ArrayLike

from ._checks import count, number, positive
from ._codec import identity
from .catalog import GATES, PDEBENCH_EQUATIONS
from .comparison import compare
from .estimates import transport_bounds
from .inputs import Inputs, initial_fields
from .mesh import Array, Mesh, frozen, real
from .neural.field import FieldNetwork, signature
from .neural.propagation import SPECTRAL_BLOCKS, relative_jumps
from .numerical.evolve import Progress
from .problems import Problem
from .schemes import Scheme
from .solution import Solution
from .solve import solve

type Record = dict[str, Any]


def transport_resolution(
    initial: ArrayLike,
    *,
    length: float,
    limit: float,
    gain_error: float,
    max_refinement: int = 8,
) -> tuple[int, float]:
    """Plan a uniform output grid for neural.propagation.transport_p1.

    Return the smallest integer refinement and its relative L2 estimate.
    Supply a uniform complex multiplier error bound for the chosen weights.
    This conditional real-arithmetic bound uses the supplied P1 function,
    without a reference solution or any information about its future shifts.
    """
    ceiling = positive(limit, "relative error target")
    response = number(gain_error, "gain error")
    if response < 0:
        raise ValueError("The gain error must be nonnegative.")
    jumps = relative_jumps(initial, length=length)
    hi = count(max_refinement, "maximum refinement")
    if hi > maxsize:
        raise ValueError("The maximum refinement exceeds the array index range.")

    def estimate(q: int) -> float:
        # A translated kink contributes a tent error to interpolation.
        # The omitted Fourier tail is orthogonal to the retained modes.
        mesh = jumps / sqrt(48 * q**3)
        first = SPECTRAL_BLOCKS * q
        tail = jumps * sqrt((first**-4 + first**-3 / 3) / (8 * pi**4))
        return hypot(mesh, tail, response)

    if estimate(hi) > ceiling:
        raise ValueError("The refinement budget cannot meet this relative target.")
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if estimate(mid) <= ceiling:
            hi = mid
        else:
            lo = mid + 1
    return lo, estimate(lo)


class CheckedTransport(NamedTuple):
    """Read-only CPU arrays for a selected P0 trajectory and its evidence."""

    values: Array
    bounds: Array
    recovered: bool
    proposal_bounds: Array | None


def guard_transport(
    averages: ArrayLike,
    candidate: ArrayLike | None,
    *,
    speed: float,
    length: float,
    times: ArrayLike,
    max_mode: int,
    limit: float,
    recover: Callable[[], ArrayLike],
) -> CheckedTransport:
    """Check all requested frames and permit one independently checked recovery.

    The assumptions of estimates.transport_bounds apply. Pass None for
    an unavailable proposal. Malformed arrays and callback exceptions
    propagate. Callers must handle cancellation and timeout separately.
    An unmet budget raises ArithmeticError without returning a field.
    """
    ceiling = positive(limit, "relative error target")
    initial = frozen(real(averages, "initial averages"))
    observations = frozen(real(times, "times"))

    def assess(values: ArrayLike) -> tuple[Array, Array]:
        field_values = frozen(real(values, "candidate averages"))
        bounds = transport_bounds(
            initial,
            field_values,
            speed=speed,
            length=length,
            times=observations,
            max_mode=max_mode,
        )
        return field_values, frozen(bounds)

    proposal = None
    if candidate is not None:
        values, proposal = assess(candidate)
        if proposal.max() <= ceiling:
            return CheckedTransport(values, proposal, False, proposal)
    values, final = assess(recover())
    if final.max() > ceiling:
        raise ArithmeticError("Transport recovery exceeds the requested error budget.")
    return CheckedTransport(values, final, True, proposal)


@dataclass(frozen=True, slots=True)
class Route:
    """Select an entire field using a numerical indicator and an explicit limit.

    The input gate can skip inference or the classical solve. The agreement
    gate computes both and uses the largest selected relative discrepancy.
    An unavailable relative discrepancy selects the classical result.
    """

    strategy: str
    limit: float
    scheme: Scheme = field(default_factory=Scheme)
    operator: str | None = None
    component: str | None = None
    on_error: str = "stop"

    def __post_init__(self) -> None:
        if self.strategy not in GATES or not isinstance(self.scheme, Scheme):
            raise ValueError("Select a routing strategy and a finite element scheme.")
        object.__setattr__(self, "limit", number(self.limit, "routing limit"))
        if self.limit < 0:
            raise ValueError("The routing limit must be nonnegative.")
        if self.operator is not None:
            identity(self.operator)
        if self.on_error not in ("stop", "scheme"):
            raise ValueError(
                "Choose whether a failed prediction stops or runs the scheme."
            )
        if self.component is not None and (
            type(self.component) is not str or self.strategy != "agreement_gate"
        ):
            raise ValueError("Only the agreement gate selects a physical field.")

    @classmethod
    def from_dict(cls, strategy: str, raw: Record) -> "Route":
        if (
            not isinstance(raw, dict)
            or not raw.keys()
            <= {"limit", "scheme", "operator", "component", "on_error"}
            or "limit" not in raw
        ):
            raise ValueError("Configure the routing limit and components.")
        return cls(
            strategy,
            raw["limit"],
            Scheme.from_dict(raw.get("scheme", {"method": "cg"})),
            raw.get("operator"),
            raw.get("component"),
            raw.get("on_error", "stop"),
        )

    def to_dict(self) -> Record:
        """A study uses the strategy as the series key."""
        return {
            "limit": self.limit,
            "scheme": self.scheme.to_dict(),
            "on_error": self.on_error,
            **({"operator": self.operator} if self.operator else {}),
            **({"component": self.component} if self.component is not None else {}),
        }

    def bind(self, p: Problem, mesh: Mesh, frames: int) -> "Route":
        if p.family not in PDEBENCH_EQUATIONS:
            raise ValueError("Choose a problem with a field operator.")
        if self.component is not None and self.component not in p.equation.fields:
            raise ValueError("Choose one of the physical output fields.")
        return replace(self, scheme=self.scheme.bind(p, mesh, frames))

    def solve(
        self,
        problem: Problem,
        mesh: Mesh,
        *,
        model: FieldNetwork,
        inputs: Inputs | None = None,
        frames: int = 11,
        dt: float | None = None,
        max_steps: int = 50_000,
        progress: Progress | None = None,
    ) -> Solution:
        count(max_steps, "maximum steps")
        count(frames, "frames", 2 if problem.end else 1)
        if not problem.end:
            frames = 1
        if dt is not None:
            if not problem.end:
                raise ValueError("Steady problems have no time step.")
            positive(dt, "time step")
        if (
            not isinstance(model, FieldNetwork)
            or (self.operator is not None and self.operator != model.fingerprint)
            or signature(model.problem) != signature(problem)
        ):
            raise ValueError(
                "Select the specified model for the same physics and horizon."
            )
        route = self.bind(problem, mesh, frames)
        data = initial_fields(problem, mesh) if inputs is None else inputs
        data.check(problem, mesh)
        log: dict[str, int | float | str] = {
            "route_strategy": route.strategy,
            "route_limit": route.limit,
            "route_operator": model.fingerprint,
            "route_scheme": route.scheme.method,
            "route_degree": int(route.scheme.options["degree"]),
            "route_check_seconds": 0.0,
            "route_predict_seconds": 0.0,
            "route_scheme_seconds": 0.0,
        }
        gate = route.strategy == "input_gate"

        def stage(title: str, start: float, span: float) -> Progress:
            def report(phase: str, fraction: float, steps: int) -> None:
                if progress:
                    progress(f"{title} · {phase}", start + span * fraction, steps)

            return report

        def classical(start: float) -> Solution:
            tic = perf_counter()
            result = route.scheme.solve(
                problem,
                mesh,
                frames=frames,
                dt=dt,
                inputs=data,
                max_steps=max_steps,
                progress=stage("Scheme", start, 0.95 - start),
            )
            log["route_scheme_seconds"] = perf_counter() - tic
            return result

        def finish(result: Solution, reason: str) -> Solution:
            log.update(
                route_action="predict" if result.method == "neural" else "scheme",
                route_reason=reason,
                route_method=result.method,
            )
            if progress:
                progress(
                    "Decision recorded", 1.0, int(result.diagnostics.get("steps", 0))
                )
            return replace(result, diagnostics={**result.diagnostics, **log})

        if gate:
            if progress:
                progress("Measuring input RMS", 0.01, 0)
            tic = perf_counter()
            score = model.input_rms(mesh, data)
            log.update(route_score=score, route_check_seconds=perf_counter() - tic)
            if score > route.limit:
                return finish(classical(0.04), "above_limit")

        tic = perf_counter()
        try:
            prediction = solve(
                problem,
                mesh,
                method="neural",
                operator=model,
                inputs=data,
                frames=frames,
                max_steps=max_steps,
                progress=stage("Operator", 0.05, 0.42),
            )
        except ArithmeticError as exc:
            if route.on_error != "scheme":
                raise
            log.update(
                route_predict_seconds=perf_counter() - tic,
                route_error=type(exc).__name__,
            )
            return finish(classical(0.48), "prediction_failed")
        log["route_predict_seconds"] = perf_counter() - tic
        if gate:
            return finish(prediction, "within_limit")

        control = classical(0.48)
        if progress:
            progress("Checking agreement", 0.96, 0)
        tic = perf_counter()
        metrics = compare(prediction, control)
        log["route_check_seconds"] = perf_counter() - tic
        largest = -1.0
        for name in (route.component,) if route.component else prediction.fields:
            row = metrics[name]
            scale, score_value = row["reference_l2"], row["relative_l2"]
            if scale is None or scale <= 1e-12 or score_value is None:
                log["route_field"] = name
                return finish(control, "undefined_ratio")
            if score_value > largest:
                log["route_field"] = name
                largest = score_value
        log["route_score"] = largest
        if largest > route.limit:
            return finish(control, "above_limit")
        return finish(prediction, "within_limit")
