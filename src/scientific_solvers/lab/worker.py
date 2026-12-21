"""Interruptible training and read-only assessment in a short-lived worker."""

import os
from dataclasses import replace
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np

from .._codec import digest, encode
from ..inputs import Inputs, initial_fields
from ..mesh import Array, Mesh
from ..neural.epochs import fit_epochs
from ..neural.field import FieldNetwork
from ..neural.library import load_checked
from ..numerical.evolve import Progress as SolveProgress
from ..pdebench import read_inputs
from ..problems import Problem
from ..solve import solve
from ..studies.catalogue import preset_file
from ..studies.worker import failure_message
from .data import (
    Pair,
    Record,
    data_root,
    dataset_manifest,
    query_digest,
    shift_description,
    shifted,
    synthetic_input,
    write_dataset,
)
from .metrics import assess_limits, moments, summarize
from .plans import Plan, prepare
from .storage import (
    check_roles,
    folder,
    load_record,
    persist,
    read,
    restore_epoch,
    save_epoch,
    update,
)


class Stopped(Exception):
    pass


class Progress:
    """Poll controls on every call. Throttle writes between complete epochs."""

    def __init__(self, models: Path, root: Path, state: Record):
        self.models = models
        self.root = root
        self.state = state
        self.start = perf_counter() - state["seconds"]
        self.last = 0.0
        self.fraction = 0.0

    def __call__(
        self, phase: str, fraction: float, *, force: bool = False, **notes: object
    ) -> None:
        if (self.root / "stop").is_file() or (self.root / "pause").is_file():
            raise Stopped()
        now = perf_counter()
        # Split and trajectory fractions meet at rounded endpoints. Keep
        # progress monotone within this attempt, including nested solves.
        self.fraction = max(self.fraction, fraction)
        self.state.update(
            phase=phase, fraction=self.fraction, seconds=now - self.start, **notes
        )
        if force or now - self.last >= 0.10:
            update(self.root, self.state)
            self.last = now

    def reference(self, start: float, span: float) -> SolveProgress:
        """Poll the same controls inside a long numerical reference solve."""

        def report(phase: str, fraction: float, steps: int) -> None:
            detail = f"{phase} · step {steps}" if steps else phase
            self(f"Reference · {detail}", start + span * fraction)

        return report


def _generate(plan: Plan, mesh: Mesh, progress: Progress, directory: Path) -> None:
    """Keep complete, disjoint development partitions and publish only after validation."""
    partitions: dict[str, list[Pair]] = {}
    total = sum(plan.partitions.values())
    queries: set[str] = set()
    progress("Generating trajectories", 0.01, force=True)
    shift = plan.request.get("shift", 1.6)
    for split, size in plan.partitions.items():
        rows: list[Pair] = []
        for pair in plan.source.pairs(
            plan.problem,
            mesh,
            split,
            size,
            shift=shift,
            progress=progress.reference(
                0.01 + 0.86 * len(queries) / total, 0.86 * size / total
            ),
        ):
            query = query_digest(pair[0])
            if query in queries:
                raise ValueError(
                    "Repeated trajectory input. Change the generator or dataset seed."
                )
            queries.add(query)
            rows.append(pair)
            progress(
                f"Generating {split} · {len(rows)}/{size}",
                0.01 + 0.86 * len(queries) / total,
            )
        partitions[split] = rows
    progress("Checking partitions", 0.88, force=True)
    check_roles(progress.models, queries, final=False, run=progress.state["id"])
    name = plan.request["dataset"]
    description = (
        f"{shift_description(plan.problem)} (factor {shift:g})"
        if "ood" in partitions
        else ""
    )
    progress("Saving trajectories", 0.90, force=True)
    write_dataset(
        directory,
        name,
        plan.problem,
        plan.source.grid,
        partitions,
        shift=description,
        teacher=plan.source,
        progress=lambda i: progress(
            f"Saving {i}/{total} trajectories", 0.90 + 0.09 * i / total
        ),
    )
    info = dataset_manifest(directory, name)
    progress.state["report"] = {
        "dataset": name,
        "digest": info["digest"],
        "partitions": plan.partitions,
        "mesh": mesh.fingerprint,
        "shift": description,
        "teacher": plan.request["data"],
    }


def _train(
    plan: Plan,
    mesh: Mesh,
    parent: FieldNetwork | None,
    progress: Progress,
    directory: Path | None,
) -> None:
    state, root = progress.state, progress.root
    options = plan.training
    assert options is not None
    # Import before expensive generation. Device selection is explicit.
    import torch

    if options.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select CPU in Training setup.")
    progress(
        "Preparing trajectories",
        0.02,
        force=True,
        device=torch.cuda.get_device_name() if options.device == "cuda" else "CPU",
        framework=f"PyTorch {torch.__version__}",
    )
    pairs: dict[str, list[Pair]] = {}
    queries: dict[str, list[str]] = {}
    seen: set[str] = set()
    ancestors: Record = state.get("lineage", {})
    total = plan.summary["samples"]
    for part, n in plan.partitions.items():
        pairs[part] = []
        queries[part] = []
        other = "train" if part == "validation" else "validation"
        protected = set(ancestors.get(other, []))
        for pair in plan.source.pairs(
            plan.problem,
            mesh,
            part,
            n,
            directory=directory,
            manifest=plan.manifest,
            progress=progress.reference(
                0.02 + 0.23 * len(seen) / total, 0.23 * n / total
            ),
        ):
            key = query_digest(pair[0])
            if key in seen or key in protected:
                raise ValueError(
                    "Repeated training or validation inputs. Check the generator, split and profile."
                )
            seen.add(key)
            pairs[part].append(pair)
            queries[part].append(key)
            progress(
                f"Preparing {part} trajectories",
                0.02 + 0.23 * len(seen) / total,
                prepared=len(seen),
                preparing=total,
            )
    check_roles(progress.models, seen, final=False, run=state["id"])
    state["lineage"] = {
        k: sorted(set(ancestors.get(k, [])) | set(v)) for k, v in queries.items()
    }
    state["partitions"] = {k: digest(encode(v)) for k, v in queries.items()}
    state["validation_key"] = digest(
        encode(
            [
                mesh.fingerprint,
                options.objective,
                state["partitions"]["validation"],
                [
                    digest(values.astype("<f8", copy=False).tobytes())
                    for _, values in pairs["validation"]
                ],
            ]
        )
    )
    resume = restore_epoch(root, state) if "epoch" in state else None
    if resume and (resume.epoch >= options.epochs or resume.row["early_stop"]):
        return
    progress("Building operator", 0.25, force=True)

    def batch(epoch: int, step: int, steps: int) -> None:
        progress(
            "Optimizing",
            0.25 + 0.74 * (epoch - 1 + step / steps) / options.epochs,
            current_epoch=epoch,
            batch=step + 1,
            batches=steps,
        )

    for cp in fit_epochs(
        plan.problem,
        mesh,
        pairs["train"],
        pairs["validation"],
        architecture=plan.architecture,
        options=options,
        initial=None if resume else parent,
        resume=resume,
        progress=batch,
    ):
        phase = "Validation baseline" if cp.epoch == 0 else "Checking validation loss"
        progress(phase, 0.25 + 0.74 * cp.epoch / options.epochs, current_epoch=cp.epoch)
        save_epoch(root, state, cp)
    progress("Checking best checkpoint", 0.995, force=True)
    load_checked(root / f"weights-{state['best_epoch']}.npz", state["fingerprint"])


def _query(plan: Plan, mesh: Mesh, directory: Path | None) -> tuple[Problem, Inputs]:
    spec = plan.request["query"]
    p = replace(plan.problem, seed=plan.source.seed)
    if spec["kind"] == "file":
        path = preset_file(directory, spec["preset"])
        if path is None:
            raise ValueError("The selected PDEBench input is unavailable.")
        return p, read_inputs(
            path, p, mesh, sample=spec["sample"], project=spec["project"]
        )
    if spec["kind"] == "arrays":
        return p, Inputs(**spec["values"])
    if spec["kind"] == "problem":
        return p, initial_fields(p, mesh)
    data = synthetic_input(p, mesh, "inference", 0, plan.source.seed)
    if spec["kind"] == "shifted":
        data = shifted(data, p, spec["shift"])
    return p, data


def _infer(
    plan: Plan,
    mesh: Mesh,
    model: FieldNetwork,
    progress: Progress,
    directory: Path | None,
) -> None:
    p, data = _query(plan, mesh, directory)
    start = perf_counter()
    sol = solve(
        p,
        mesh,
        inputs=data,
        frames=plan.source.grid.frames,
        operator=model,
        method="neural",
        progress=lambda phase, part, _: progress(phase, 0.1 + 0.8 * part),
    )
    seconds = perf_counter() - start
    sol.save(progress.root / "field-0.npz")
    summary = {
        k: {
            "minimum": float(a.min()),
            "maximum": float(a.max()),
            "final_integral": sol.integral(k),
        }
        for k, a in zip(sol.fields, np.moveaxis(sol.values, 2, 0), strict=True)
    }
    progress.state["report"] = {
        "prediction_seconds": seconds,
        "query": query_digest(data),
        "fields": summary,
        "frames": len(sol.times),
        "reference": False,
    }


def _evaluate(
    plan: Plan,
    mesh: Mesh,
    model: FieldNetwork,
    progress: Progress,
    directory: Path | None,
) -> None:
    p, config = plan.problem, plan.request
    state = progress.state
    final = config["operation"] == "finalize"
    seal = state["id"] if final else ""
    metrics = config["metrics"]
    frames = plan.source.grid.frames
    times = np.linspace(0, p.end, frames)[int(bool(p.end)) :]
    excluded = set(chain.from_iterable(state.get("lineage", {}).values()))
    observed: set[str] = set()
    n = sum(plan.partitions.values())
    index = 0
    results = {}
    start = perf_counter()
    predictor = model.on_mesh(mesh)
    setup_seconds = perf_counter() - start
    references: list[tuple[str, str, str]] = []
    for part, size in plan.partitions.items():
        keys = []
        elapsed = 0.0
        rows: list[Array] = []
        progress(
            f"Preparing {part.upper()} references", 0.04 + 0.91 * index / n, force=True
        )
        for inputs, truth in plan.source.pairs(
            p,
            mesh,
            part,
            size,
            shift=config.get("shift", 1.6),
            directory=directory,
            seal=seal,
            manifest=plan.manifest,
            progress=progress.reference(0.04 + 0.91 * index / n, 0.91 * size / n),
        ):
            key = query_digest(inputs)
            if key in excluded:
                raise ValueError(
                    "This check repeats a training, validation or evaluation input. Use distinct trajectories."
                )
            excluded.add(key)
            observed.add(key)
            keys.append(key)
            start = perf_counter()
            sol = solve(
                p,
                mesh,
                method="neural",
                operator=predictor,
                inputs=inputs,
                frames=frames,
            )
            elapsed += perf_counter() - start
            rows.append(
                moments(
                    mesh,
                    sol.values,
                    truth,
                    transient=bool(p.end),
                    gradient="gradient_rmse" in metrics,
                )
            )
            if not final:
                # Match the actual fields across architectures and data sources.
                references.append(
                    (part, key, digest(truth.astype("<f8", copy=False).tobytes()))
                )
                sol.save(progress.root / f"field-{index}.npz")
                np.save(progress.root / f"truth-{index}.npy", truth, allow_pickle=False)
            index += 1
            progress(
                f"Evaluating {part.upper()}", 0.04 + 0.91 * index / n, completed=index
            )
        results[part] = {
            **summarize(rows, p.equation.fields, times, metrics),
            "offset": index - size,
            "reference": "cg"
            if plan.source.source == "pdebench" and part.endswith("ood")
            else plan.source.source,
            "prediction_seconds": elapsed,
            "inputs": digest(encode(keys)),
        }
    check_roles(progress.models, observed, final=final, run=state["id"])
    if not final:
        state["cohort"] = digest(
            encode(
                [plan.summary["physics"], mesh.fingerprint, times.tolist(), references]
            )
        )
    state["report"] = {
        "distributions": results,
        "setup_seconds": setup_seconds,
        "metrics": metrics,
        "reference": plan.source.source,
        "excludes_initial": bool(p.end),
        "mesh": mesh.fingerprint,
        "shift": plan.summary["shift"],
        "factor": config.get("shift"),
        "independent": final,
        "lineage_known": state["lineage_known"],
        "model": model.fingerprint,
    }
    if "criterion" in config:
        state["report"]["criterion"] = assess_limits(results, config["criterion"])


def execute(models: Path, directory: Path | None, key: str) -> None:
    """A recorded failure never promotes a partial model or observation."""
    root = folder(models, key)
    state = read(root)
    progress = Progress(models, root, state)
    try:
        progress("Checking setup", 0.0, force=True, status="running", owner=os.getpid())
        parent = (
            load_checked(root / "frozen.npz", state["parent"]["fingerprint"])
            if state.get("parent")
            else None
        )
        directory = data_root(state["request"], models, directory)
        plan = prepare(state["request"], model=parent, directory=directory)
        mesh = plan.source.grid.build(plan.problem)
        op = state["operation"]
        if op == "finalize":
            assert parent is not None
            lock = load_record(root / "protocol.json")
            if lock != {
                "id": key,
                "model": parent.fingerprint,
                "plan": digest(encode(plan.request)),
            }:
                raise ValueError("The locked candidate or assessment protocol changed.")
        if op == "generate":
            assert directory is not None
            _generate(plan, mesh, progress, directory)
        elif op == "train":
            _train(plan, mesh, parent, progress, directory)
        else:
            assert parent is not None
            if op == "infer":
                _infer(plan, mesh, parent, progress, directory)
            else:
                if op != "finalize" or "report" not in state:
                    _evaluate(plan, mesh, parent, progress, directory)
                if op == "finalize":
                    progress("Saving locked model", 0.98, force=True)
                    persist(models, root, state)
                    state["saved"] = True
                    state["fingerprint"] = parent.fingerprint
        phase = "Stopped early" if state.get("early_stop") else "Complete"
        update(
            root,
            state,
            status="success",
            phase=phase,
            fraction=1.0,
            seconds=perf_counter() - progress.start,
        )
    except KeyboardInterrupt:
        # A signal can arrive between two checkpoint writes. Only the last
        # committed record may identify a resumable pair of files.
        committed = read(root)
        if committed["status"] in ("queued", "running"):
            update(
                root,
                committed,
                status="interrupted",
                phase="Interrupted",
                seconds=perf_counter() - progress.start,
                error="Interrupted. Resume from the last complete checkpoint.",
            )
    except Stopped:
        paused = (root / "pause").is_file() and not (root / "stop").is_file()
        update(
            root,
            state,
            status="paused" if paused else "cancelled",
            phase="Paused" if paused else "Cancelled",
            seconds=perf_counter() - progress.start,
        )
    except Exception as exc:
        message = failure_message(exc)
        if isinstance(exc, RuntimeError) and "non-finite" in str(exc):
            message = "Nonfinite gradient. Reduce the learning rate or inspect the input scales."
        update(
            root,
            state,
            status="failed",
            error=message,
            phase="Failed",
            seconds=perf_counter() - progress.start,
        )
