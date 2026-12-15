"""Four CPU Poisson routes on the same P1 space with auditable recovery."""

from collections.abc import Callable
from contextlib import ExitStack

from scientific_solvers import dataset as ds
from scientific_solvers.contracts import Execution, finite_number
from scientific_solvers.hybrid import Criterion
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import StripPredictor, propose_strips, solve_schwarz
from scientific_solvers.strategy import InterruptedQuery, Trace, in_domain, physical


def _global(predict: StripPredictor, length: float) -> Solution:
    xy, cells = canonical_grid(32)
    values = predict(0, tuple((length * x, y) for x, y in xy))
    if (
        type(values) is not tuple
        or len(values) != len(xy)
        or not all(finite_number(v) for v in values)
    ):
        raise ValueError("Invalid global P1 prediction")
    return Solution(xy, values, cells)


def _passes(diagnostic: ds.Record, threshold: float) -> bool:
    residual = diagnostic.get("relative_residual")
    trace = diagnostic.get("boundary")
    return (
        finite_number(residual)
        and 0 <= ds.number(residual) <= threshold
        and finite_number(trace)
        and 0 <= ds.number(trace) <= 1e-10
    )


def _hybrid(
    system: PoissonSystem,
    predict: StripPredictor,
    criterion: Criterion,
    trace: Trace,
    sweeps: int,
    fail_block: int | None,
    fallback_iterations: int,
) -> Solution | None:
    method = trace.method
    p = system.parameters
    supported = in_domain("poisson", p)
    threshold = criterion.threshold
    trace.evidence.update(
        policy=criterion.version,
        threshold=threshold,
        in_domain=supported,
        numerical_threshold=1e-9,
    )
    seed = None
    if method == "no_partition":
        with trace.stages.stage("inference"):
            try:
                seed = _global(predict, p["L"])
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                trace.evidence["prediction_error"] = str(exc)
    else:
        with trace.stages.stage("proposal_and_exchange"):
            seed, pair = propose_strips(system, predict, layers=4)
        trace.evidence["exchange"] = pair
    trace.check()

    def assess(field: Solution, name: str, limit: float) -> bool:
        with trace.stages.stage("diagnostic"):
            diagnostic = system.indicator(field)
            trace.evidence[name] = diagnostic
            return _passes(diagnostic, limit)

    if seed is not None:
        reliable = assess(seed, "prediction", threshold)
        if supported and reliable and method != "no_gate":
            trace.decide("ACCEPT", "Joined prediction satisfies calibrated criterion")
            trace.validation = "PASS"
            return seed
        reason = (
            "Outside calibration support"
            if not supported
            else "Direct acceptance disabled"
            if method == "no_gate"
            else "Unreliable prediction"
        )
    else:
        reason = "Invalid proposal, use boundary lift"
        if method != "no_correction":
            trace.decide("ADAPT", reason)

    if method != "no_correction":
        trace.check()
        if method == "cold_correction":
            seed = None
        trace.decide("CORRECT", reason, warm=seed is not None)
        with trace.stages.stage("correction"):
            if method == "no_partition":
                corrected, cg = system.solve(seed, iterations=256)
                trace.evidence["correction"] = cg
            else:
                corrected, local, history = solve_schwarz(
                    system,
                    seed,
                    layers=4,
                    sweeps=sweeps,
                    seconds=15,
                    interface_tolerance=1e-8,
                    fail_block=fail_block,
                )
                trace.evidence.update(correction=local, interface=history)
        trace.check()
        if corrected is not None and assess(corrected, "corrected", 1e-9):
            trace.decide("ACCEPT", "Correction satisfies numerical criterion")
            trace.validation = "PASS"
            return corrected

    if method == "no_fallback":
        return None
    trace.check()
    trace.decide(
        "FALLBACK",
        "Correction disabled"
        if method == "no_correction"
        else "No reliable correction",
    )
    with trace.stages.stage("fallback"):
        result, fallback = system.solve(iterations=fallback_iterations)
        trace.evidence["fallback"] = fallback
    trace.check()
    if result is not None:
        if assess(result, "recovered", 1e-9):
            trace.decide("ACCEPT", "Cold solve satisfies numerical criterion")
            trace.validation = "PASS"
        else:
            trace.validation = "FAIL"
    return result


def solve_poisson(
    p: dict[str, float],
    method: str,
    *,
    predict: StripPredictor | None = None,
    criterion: Criterion | None = None,
    sweeps: int = 40,
    fallback_iterations: int = 1000,
    fail_block: int | None = None,
    seconds: float = 30,
    cancel: Callable[[], bool] = lambda: False,
) -> tuple[Solution | None, Execution]:
    """Run one route. Bind the prediction provider and criterion before the query.

    The provider sees physical points and supplies owned CPU float64 values as
    Python floats. Fields use reference coordinates with map (x,y) -> (L*x,y).
    Failures of bounded solvers have no field. A finite fallback failing its
    diagnostic retains a field with runtime_validation FAIL and no ACCEPT.
    """
    trace = Trace("poisson", method, seconds=seconds, cancel=cancel)
    params = physical("poisson", p)
    if method != "classical" and predict is None:
        raise ValueError("A prediction provider is required")
    if method not in ("neural", "corrected", "classical") and (
        criterion is None
        or criterion.calibration_count != 64
        or criterion.threshold > 0.05
    ):
        raise ValueError("Missing or incompatible N32 calibration")
    if (
        type(sweeps) is not int
        or not 1 <= sweeps <= 80
        or type(fallback_iterations) is not int
        or not 1 <= fallback_iterations <= 1000
        or (
            fail_block is not None
            and (type(fail_block) is not int or fail_block not in (0, 1))
        )
    ):
        raise ValueError("Invalid solver budget or fault target")
    try:
        trace.check()
        with ExitStack() as owners:
            if method == "neural":
                assert predict is not None
                with trace.stages.stage("inference"):
                    result: Solution | None = _global(predict, params["L"])
            else:
                with trace.stages.stage("assembly"):
                    system = owners.enter_context(PoissonSystem(params, 32))
                trace.check()
                if method == "classical":
                    with trace.stages.stage("classical"):
                        result, report = system.solve()
                        trace.evidence["classical"] = report
                elif method == "corrected":
                    assert predict is not None
                    with trace.stages.stage("inference"):
                        initial = _global(predict, params["L"])
                    trace.check()
                    trace.decide("CORRECT", "Unconditional global warm CG", warm=True)
                    with trace.stages.stage("correction"):
                        result, report = system.solve(initial, iterations=256)
                        trace.evidence["correction"] = report
                else:
                    assert predict is not None and criterion is not None
                    result = _hybrid(
                        system,
                        predict,
                        criterion,
                        trace,
                        sweeps,
                        fail_block,
                        fallback_iterations,
                    )
        trace.check()
    except InterruptedQuery as stop:
        return None, trace.finish(stop.status, "Query interrupted")
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return None, trace.finish("FAILED", str(exc))
    if result is None:
        return None, trace.finish("FAILED", "No field after bounded work")
    return result, trace.finish("SUCCESS", "Field returned for separate assessment")
