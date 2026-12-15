"""Bounded comparison entry point for the three declared CPU benchmark families.

The mathematical solvers retain their own signatures. This adapter only assembles
providers, invokes a named benchmark route and exports detached experimental data.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from scientific_solvers import dataset as ds
from scientific_solvers.coordinated_heat import solve_heat
from scientific_solvers.coordinated_poisson import solve_poisson
from scientific_solvers.coordinated_transport import solve_transport
from scientific_solvers.hybrid import Criterion
from scientific_solvers.p1 import Coordinates
from scientific_solvers.poisson_recovery import calibrated_criterion
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import METHODS, VARIANTS, physical
from scientific_solvers.trajectory import TrajectoryGate, restore_gate

INTERVENTIONS = ("reject", "recover", "exhaust", "cancel", "timeout")
_SOURCES = {
    "heat": (
        "strategy",
        "trajectory",
        "coordinated_heat",
        "_heat_fem",
        "schwarz",
        "_spectral_torch",
    ),
    "transport": (
        "strategy",
        "trajectory",
        "coordinated_transport",
        "_transport_torch",
        "_spectral_torch",
    ),
}
_RUNTIME = (
    "__init__",
    "benchmark",
    "hybrid",
    "p1",
    "poisson",
    "contracts",
    "comparison",
    "poisson_runtime",
    "poisson_recovery",
    "coordinated_poisson",
    "dataset",
    "splits",
)


def _source(name: str) -> str:
    return ds.digest(Path(__file__).with_name(name + ".py").read_bytes())


def binding(contracts: Path) -> ds.Record:
    """Identify exact solver and model artifacts independently of time or paths."""
    components = ["stage1-models", *(f"{f}-calibration" for f in ds.BENCHMARKS)]
    modules = sorted(set(_RUNTIME + _SOURCES["heat"] + _SOURCES["transport"]))
    return {
        "version": "three-family-cpu-v1",
        "families": list(ds.BENCHMARKS),
        "methods": list(METHODS),
        "ablations": list(VARIANTS),
        "sources": {name: _source(name) for name in modules},
        "contracts": {
            name: ds.digest((contracts / (name + ".json")).read_bytes())
            for name in components
        },
        "precision": "float64",
        "device": "cpu",
        "ranks": 1,
        "max_correction_suffixes": 1,
        "max_fallback_suffixes": 1,
        "default_seconds": 30.0,
        "reference_access": False,
    }


def verify_binding(contracts: Path) -> str:
    raw = (contracts / "hybrid-policy.json").read_bytes()
    if ds.encode(ds.decode(raw)) != ds.encode(binding(contracts)):
        raise ValueError("Solver, calibration or model manifest changed")
    return ds.digest(raw)


@dataclass(frozen=True)
class Operator:
    """A verified CPU provider and matching gate. Keep the network in eval mode."""

    family: str
    model: Any
    model_sha256: str
    policy_sha256: str
    gate: Criterion | TrajectoryGate


def load_operator(family: str, weights: Path, *, contracts: Path) -> Operator:
    """Load a trusted checkpoint after verifying files, training split and policy."""
    if family not in ds.BENCHMARKS:
        raise ValueError("Unsupported family")
    identity = verify_binding(contracts)
    bundle = ds.obj(ds.decode((contracts / "stage1-models.json").read_bytes()))
    trial = ds.obj(ds.obj(bundle["trials"])[family])
    model_sha = ds._hash(trial["model_sha256"])
    data_sha = ds._hash(bundle["dataset_sha256"])
    calibration = ds.obj(
        ds.decode((contracts / f"{family}-calibration.json").read_bytes())
    )
    if family == "poisson":
        gate: Criterion | TrajectoryGate = calibrated_criterion(
            calibration,
            model_sha256=model_sha,
            dataset_sha256=data_sha,
            assembled_sha256=_source("poisson_runtime"),
        )
    else:
        scope = {k: _source(k) for k in _SOURCES[family]}
        gate = restore_gate(
            family,
            calibration,
            model_sha256=model_sha,
            dataset_sha256=data_sha,
            source_sha256=ds.digest(ds.encode(scope)),
        )
    from scientific_solvers import _spectral_torch as op

    model, state = op.load_model(weights, model_sha, family, data_sha)
    groups = proposed_groups(family)
    for role in ("train", "validation"):
        ids = [ds.text(g["group_id"]) for g in groups if g["role"] == role]
        if state[role + "_ids"] != ids:
            raise ValueError("Unexpected checkpoint split")
    if (
        state["step"] != trial["step"]
        or state["seed"] != trial["seed"]
        or state["criterion_sha256"] != trial["criterion_sha256"]
        or ds.digest(ds.encode(state["normalization"]))
        != trial["train_normalization_sha256"]
        or model.training
    ):
        raise ValueError("Unexpected preprocessing or selection")
    return Operator(family, model, model_sha, identity, gate)


def run_case(
    family: str,
    parameters: dict[str, float],
    method: str,
    operator: Operator | None = None,
    *,
    intervention: str | None = None,
) -> ds.Record:
    """Measure a complete synchronous CPU benchmark query with no label inputs.

    Supply only physical parameters. Costs include conversion to detached lists.
    Stage clocks belong to the solver. Offline scoring and record persistence are
    outside both clocks. Explicit interventions are reserved for stress trials.
    """
    start = perf_counter()
    if family not in ds.BENCHMARKS or method not in METHODS + VARIANTS:
        raise ValueError("Unknown benchmark route")
    if intervention is not None and (
        intervention not in INTERVENTIONS or method not in ("hybrid", "no_fallback")
    ):
        raise ValueError("Unsupported intervention")
    p = physical(family, parameters)
    model: Any = None
    gate = None
    if method != "classical":
        if operator is None or operator.family != family or operator.model.training:
            raise ValueError("Need a matching operator in evaluation mode")
        model = operator.model
        gate = operator.gate
    seconds = 1e-30 if intervention == "timeout" else 30.0

    def cancelled() -> bool:
        return intervention == "cancel"

    def available() -> None:
        if intervention in ("reject", "recover", "exhaust"):
            raise RuntimeError("Injected unavailable neural proposal")

    loss = intervention in ("recover", "exhaust")
    limit = 1 if intervention == "exhaust" else 1000
    field: ds.Record | None = None
    if family == "poisson":

        def poisson(j: int, xy: Coordinates) -> tuple[float, ...]:
            from scientific_solvers import _spectral_torch as op

            available()
            return tuple(op.predict("poisson", model, p, op._tensor(xy), []).tolist())

        solution, execution = solve_poisson(
            p,
            method,
            predict=poisson if model is not None else None,
            criterion=gate if isinstance(gate, Criterion) else None,
            fail_block=1 if loss else None,
            fallback_iterations=limit,
            seconds=seconds,
            cancel=cancelled,
        )
        if solution is not None:
            field = {
                "times": [],
                "coordinates": [list(x) for x in solution.coordinates],
                "triangles": [list(x) for x in solution.triangles],
                "values": [list(solution.values)],
            }
    elif family == "heat":

        def heat(j: int, xy: Coordinates, times: tuple[float, ...]) -> object:
            from scientific_solvers import _spectral_torch as op

            available()
            return (
                op.predict("heat", model, p, op._tensor(xy), list(times))
                .numpy()
                .copy(order="C")
            )

        field, execution = solve_heat(
            p,
            method,
            predict=heat if model is not None else None,
            gate=gate if isinstance(gate, TrajectoryGate) else None,
            fail_block_step=1 if loss else None,
            fallback_iterations=limit,
            seconds=seconds,
            cancel=cancelled,
        )
    else:
        from scientific_solvers._transport_torch import transport_provider

        predict = transport_provider(model, p) if model is not None else None

        def transport(
            j: int,
            edges: tuple[float, ...],
            ids: tuple[int, ...],
            times: tuple[float, ...],
        ) -> object:
            available()
            assert predict is not None
            return predict(j, edges, ids, times)

        field, execution = solve_transport(
            p,
            method,
            predict=transport if predict is not None else None,
            gate=gate if isinstance(gate, TrajectoryGate) else None,
            fail_correction_step=1 if loss else None,
            fail_fallback_step=1 if intervention == "exhaust" else None,
            seconds=seconds,
            cancel=cancelled,
        )
    wall = perf_counter() - start
    return {
        "family": family,
        "method": method,
        "intervention": intervention,
        "model_sha256": operator.model_sha256
        if model is not None and operator
        else None,
        "wall_seconds": wall,
        "execution": execution,
        "field": field,
    }
