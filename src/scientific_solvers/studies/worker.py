"""Short-lived local simulation process. Independent of the presentation layer."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Lock
from time import perf_counter

from ..benchmarks import case_kind
from ..catalog import participant_method
from ..comparison import cg_control, compare, compare_analytic, matches_preset
from ..discretizations import series_method
from ..inputs import Inputs
from ..mesh import make_mesh
from ..neural.field import FieldNetwork
from ..neural.simplex import ElementOperator, fit_element
from ..numerical.evolve import Progress
from ..problems import Problem
from ..solution import Solution
from ..solve import solve
from ..training import fit_operator
from .specification import (
    Record,
    Study,
    configure,
    local_model,
    model_path,
    prepare_mesh,
)


def failure_message(exc: Exception) -> str:
    if isinstance(exc, (ValueError, TypeError, KeyError, IndexError, ArithmeticError)):
        return str(exc)[:240]
    if isinstance(exc, ImportError):
        return f"Missing optional dependency {exc.name}."
    return f"Worker stopped ({type(exc).__name__}). Check data and solver settings."


def _train(
    p: Problem, models: Path, folder: Path, i: int, progress: Progress
) -> Record:
    model = local_model(models, p)
    if model is None:
        resolution = (32, 8, 4)[p.equation.dimension - 1]
        mesh = make_mesh(p.bounds, resolution)
        fitted = fit_operator(
            p, mesh, samples=48, iterations=320, frames=11, width=20, progress=progress
        )
        path = model_path(models, p)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = folder / f"model-{i}.npz"
        fitted.save(temp)
        FieldNetwork.load(temp, expected=fitted.fingerprint)
        # Publish complete models without replacing concurrent work.
        try:
            os.link(temp, path)
        except FileExistsError:
            # Read and verify the winning artifact below.
            pass
        model = local_model(models, p)
        if model is None:
            raise ValueError("The saved model is no longer available.")
    return {"trained": i, "fingerprint": model.fingerprint, "samples": model.samples}


def _throttle(report: Progress) -> Progress:
    last_time = -1.0
    last_phase = ""

    def progress(phase: str, fraction: float, steps: int) -> None:
        nonlocal last_time, last_phase
        instant = perf_counter()
        if instant - last_time < 0.075 and last_phase == phase and fraction < 1:
            return
        last_time, last_phase = instant, phase
        report(phase, fraction, steps)

    return progress


def _forward(
    study: Study,
    case: int,
    method: str,
    data: Inputs,
    element: ElementOperator | None,
    models: Path,
    folder: Path,
    control: bool,
    tic: float,
    progress: Progress,
    send: Callable[[Record], None],
) -> int:
    p = study.cases[case]
    base = participant_method(method)
    index = case * len(study.methods) + study.methods.index(method)
    operator: FieldNetwork | ElementOperator | None = None
    if method in study.pins:
        operator = local_model(models, p, study.pins[method])
        if operator is None:
            raise ValueError("Train a matching neural operator before running.")
    elif method == "noem":
        operator = element

    def advance(phase: str, fraction: float, steps: int) -> None:
        progress(phase, (0.65 if control else 0.97) * fraction, steps)

    if method in study.routes:
        if not isinstance(operator, FieldNetwork):
            raise ValueError("The selected field operator is unavailable.")
        result = study.routes[method].solve(
            p,
            study.mesh,
            model=operator,
            inputs=data,
            frames=study.frames,
            dt=study.dt,
            progress=advance,
        )
    else:
        result = solve(
            p,
            study.mesh,
            method=series_method(base)[0],
            frames=study.frames,
            inputs=data,
            dt=None if base == "neural" else study.dt,
            operator=operator,
            elements=study.elements if method == "noem" else None,
            progress=advance,
            **study.fem.get(method, {}),
        )
    if base != method:
        result = replace(
            result, diagnostics={**result.diagnostics, "participant": method}
        )
    runtime = perf_counter() - tic
    steps = int(result.diagnostics["steps"])
    progress("Saving fields", 0.67 if control else 0.99, steps)
    # A stable slot keeps completed siblings available if another method is stopped.
    result.save(folder / f"{index}.npz")
    observations: Record = {}
    if study.benchmark:
        observations.update(
            kind=case_kind(p, study.sample), seed=p.seed, sample=study.sample
        )
    if result.native is not None:
        try:
            errors = compare_analytic(result)
            if errors is not None:
                observations["analytic"] = errors
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            observations["analytic_error"] = str(exc)[:240]
    send(
        {
            **observations,
            **({"h": study.mesh.diameter} if study.levels or study.degrees else {}),
            **({"refinements": study.refinements} if study.refinements else {}),
            "completed": index,
            "case": case,
            "method": method,
            "seconds": runtime,
            "diagnostics": dict(result.diagnostics),
            "comparison": None,
            "observation_input": result.diagnostics.get("input_sha256")
            if study.sample is not None and matches_preset(p)
            else None,
            "elapsed": perf_counter() - tic,
        }
    )
    if control:

        def control_progress(phase: str, fraction: float, steps: int) -> None:
            progress("Solving CG control", 0.68 + 0.31 * fraction, steps)

        update: Record = {"control": index}
        try:
            ref = cg_control(
                result,
                data,
                coarse=study.mesh,
                elements=study.elements,
                dt=study.dt,
                progress=control_progress,
            )
            update["comparison"] = compare(result, ref)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            update["comparison_error"] = str(exc)[:240]
        update["elapsed"] = perf_counter() - tic
        send(update)
    return steps


def _parallel(
    notify: Callable[[Record], None],
    study: Study,
    case: int,
    data: Inputs,
    element: ElementOperator | None,
    models: Path,
    folder: Path,
) -> int:
    """Share one immutable input. Serialize progress and completed file notices."""
    lock = Lock()
    state: dict[str, Record] = {
        m: {"phase": "Waiting", "fraction": 0.0, "steps": 0} for m in study.methods
    }

    def send(event: Record) -> None:
        with lock:
            notify(event)

    def simulate(method: str) -> int:
        def report(phase: str, fraction: float, steps: int) -> None:
            with lock:
                state[method] = {"phase": phase, "fraction": fraction, "steps": steps}
                group = sum(float(s["fraction"]) for s in state.values()) / len(state)
                notify(
                    {
                        "case": case,
                        "phase": "Running methods",
                        "method_progress": state,
                        "fraction": (case + group) / len(study.cases),
                    }
                )

        report("Starting", 0.0, 0)
        try:
            steps = _forward(
                study,
                case,
                method,
                data,
                element,
                models,
                folder,
                False,
                perf_counter(),
                _throttle(report),
                send,
            )
        except Exception as exc:
            send(
                {
                    "failure": {
                        "case": case,
                        "method": method,
                        "error": failure_message(exc),
                    }
                }
            )
            report("Failed", 1.0, int(state[method]["steps"]))
            return 1
        report("Complete", 1.0, steps)
        return 0

    # The parent can terminate this entire process including all solver threads.
    with ThreadPoolExecutor(max_workers=len(study.methods)) as pool:
        return sum(pool.map(simulate, study.methods))


def _evaluate(
    study: Study,
    case: int,
    data: Inputs,
    entries: list[Record],
    folder: Path,
    send: Callable[[Record], None],
) -> None:
    """One independent control per case after the last candidate has finished."""
    protocol = study.benchmark
    if not entries or protocol is None:
        return

    def report(phase: str, fraction: float) -> None:
        send(
            {
                "phase": phase,
                "case": case,
                "fraction": (case + 0.9 + 0.1 * fraction) / len(study.cases),
            }
        )

    control = None
    reason = None
    if protocol.reference == "cg":
        report("Solving the shared CG control", 0)
        tic = perf_counter()
        try:
            control = solve(
                study.cases[case],
                study.mesh,
                method="cg",
                degree=1,
                inputs=data,
                frames=study.frames,
                dt=study.dt,
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            reason = failure_message(exc)
        send({"baseline": case, "seconds": perf_counter() - tic, "error": reason})
    for i, entry in enumerate(entries):
        index = entry["completed"]
        report("Scoring saved fields", 0.7 + 0.3 * i / len(entries))
        tic = perf_counter()
        try:
            if reason:
                raise ValueError(reason)
            if protocol.reference == "cg":
                score = protocol.evaluate(
                    Solution.load(folder / f"{index}.npz"),
                    control=control,
                    elements=study.elements,
                )
            else:
                if protocol.reference == "analytic" and "analytic_error" in entry:
                    raise ValueError(entry["analytic_error"])
                score = protocol.summarize(entry.get("analytic"))
        except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
            score = {
                "value": None,
                "within": None,
                "fields": {},
                "reason": "evaluation_failed",
                "error": failure_message(exc),
            }
        send({"scored": index, "score": score, "score_seconds": perf_counter() - tic})


def run_cases(
    study: Study,
    operation: str,
    folder: Path,
    models: Path,
    directory: Path | None,
    send: Callable[[Record], None],
) -> None:
    """Run one study in the caller's process, emitting serialized progress events."""
    if study.adapt:
        send({"phase": "Adapting the shared mesh", "fraction": 0.0})
        study = prepare_mesh(study)
    element = (
        fit_element() if "noem" in study.methods and operation != "train" else None
    )
    total = len(study.cases)
    failures = 0
    for i, p in enumerate(study.cases):
        tic = perf_counter()

        def report(phase: str, fraction: float, steps: int) -> None:
            send(
                {
                    "phase": phase,
                    "fraction": (i + fraction) / total,
                    "steps": steps,
                    "case": i,
                    "method_progress": {},
                }
            )

        if operation == "train":
            send(_train(p, models, folder, i, _throttle(report)))
            continue
        current = study.at_level(i)
        completed: list[Record] = []

        def collect(event: Record) -> None:
            if current.benchmark:
                if "completed" in event:
                    completed.append(event)
                if "fraction" in event:
                    event = {
                        **event,
                        "fraction": (i + 0.9 * (event["fraction"] * total - i)) / total,
                    }
            send(event)

        def advance(phase: str, fraction: float, steps: int) -> None:
            report(phase, fraction * (0.9 if current.benchmark else 1), steps)

        progress = _throttle(advance)
        progress("Loading inputs", 0.0, 0)
        try:
            data = current.inputs(p, directory)
            if len(study.methods) > 1:
                failures += _parallel(
                    collect, current, i, data, element, models, folder
                )
            else:
                _forward(
                    current,
                    i,
                    study.methods[0],
                    data,
                    element,
                    models,
                    folder,
                    operation == "compare",
                    tic,
                    progress,
                    collect,
                )
        except (ValueError, ArithmeticError, RuntimeError, OSError, IndexError) as exc:
            if not current.benchmark:
                raise
            for method in current.methods:
                if not any(entry["method"] == method for entry in completed):
                    failures += 1
                    send(
                        {
                            "failure": {
                                "case": i,
                                "method": method,
                                "error": failure_message(exc),
                            }
                        }
                    )
            continue
        _evaluate(current, i, data, completed, folder, send)
    if failures:
        send(
            {
                "status": "failed",
                "error": f"{failures} method run(s) failed. See the run details.",
            }
        )
    else:
        send({"status": "success"})


def execute(
    pipe: Connection,
    request: Record,
    operation: str,
    folder: Path,
    models: Path,
    directory: Path | None,
) -> None:
    with pipe:
        try:
            study = configure(request)
            run_cases(study, operation, folder, models, directory, pipe.send)
        except Exception as exc:
            pipe.send({"status": "failed", "error": failure_message(exc)})
