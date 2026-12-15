"""Bounded serial Poisson recovery from a caller-owned prediction provider."""

from collections.abc import Callable
from contextlib import ExitStack
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.hybrid import Budget, Criterion, Outcome, Producer, run_hybrid
from scientific_solvers.poisson_runtime import PoissonSystem


def calibrated_criterion(
    record: ds.Record, *, model_sha256: str, dataset_sha256: str, assembled_sha256: str
) -> Criterion:
    """Bind the primary criterion to the frozen Stage 1 model and N32 assembly."""
    if (
        record.get("family") != "poisson"
        or record.get("mesh") != 32
        or record.get("primary") != "assembled"
        or record.get("target") != 0.05
        or record.get("rank") != 62
        or record.get("model_sha256") != ds._hash(model_sha256)
        or record.get("dataset_sha256") != ds._hash(dataset_sha256)
        or record.get("assembled_sha256") != ds._hash(assembled_sha256)
    ):
        raise ValueError("Incompatible Poisson calibration")
    primary = ds.obj(ds.obj(record["methods"])["assembled"])
    if ds.obj(primary["calibration"])["n"] != 64:
        raise ValueError("Wrong calibration population")
    cutoff = ds.number(primary["cutoff"])
    if cutoff > 0.05:
        raise ValueError("Invalid cutoff")
    return Criterion(cutoff, 64)


def recover_poisson(
    p: dict[str, float],
    predict: Producer,
    criterion: Criterion,
    *,
    correction_iterations: int = 256,
    fallback_iterations: int = 1000,
    seconds: float = 30.0,
    cancel: Callable[[], bool] = lambda: False,
) -> Outcome:
    """Check a unit-domain proposal, correct once, then allow one cold CG solve.

    The provider must match the calibrated network and return a detached P1
    field on 32 subdivisions per axis. The first diagnostic owns assembly.
    Later solves reuse that system and retain their individual costs.
    Cancellation and wall checks are cooperative around native calls.
    """
    start = perf_counter()
    params = ds.parameters({"benchmark": "poisson", "parameters": p})
    if not (
        params["L"] == 1
        and params["b"] == 0
        and 0.5 <= params["A"] <= 1.5
        and abs(params["beta"]) <= 0.25
        and 0.5 <= params["kappa"] <= 2
    ):
        raise ValueError("Outside calibrated Poisson ID scope")
    for steps, limit in ((correction_iterations, 256), (fallback_iterations, 1000)):
        if type(steps) is not int or not 1 <= steps <= limit:
            raise ValueError("Invalid recovery iteration budget")
    if criterion.calibration_count != 64 or criterion.threshold > 0.05:
        raise ValueError("Incompatible calibration")
    with ExitStack() as owners:
        system = None

        def native() -> PoissonSystem:
            nonlocal system
            if system is None:
                system = owners.enter_context(PoissonSystem(params, 32))
            return system

        result = run_hybrid(
            predict,
            lambda field: native().indicator(field),
            lambda field: native().solve(field, iterations=correction_iterations),
            lambda: native().solve(iterations=fallback_iterations),
            criterion,
            budget=Budget(seconds=seconds, corrections=1),
            cancel=cancel,
        )
    result.elapsed_seconds = perf_counter() - start
    return result
