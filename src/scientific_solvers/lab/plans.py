"""Strict experiment requests, normalized before starting a worker."""

from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path

from .._checks import number
from ..inputs import Inputs
from ..neural.architecture import Architecture, channels, harmonics
from ..neural.epochs import Training
from ..neural.field import FieldNetwork, signature
from ..problems import Problem
from ..schemes import Scheme
from ..studies.catalogue import preset_file
from .benchmark import inspect_file
from .data import (
    Grid,
    Record,
    Source,
    bounded,
    dataset_manifest,
    destination,
    shift_description,
)
from .metrics import METRICS

FORMAT = "scientific-solvers/operator-plan/1"


@dataclass(frozen=True, slots=True)
class Plan:
    request: Record
    problem: Problem
    architecture: Architecture
    source: Source
    training: Training | None
    partitions: dict[str, int]
    summary: Record
    manifest: Record | None


def _fields(raw: Record, allowed: set[str]) -> None:
    if type(raw) is not dict or not raw.keys() <= allowed:
        raise ValueError("Unexpected operator settings. Check the selected operation.")


def _criterion(
    raw: Record, p: Problem, parts: dict[str, int], metrics: list[str]
) -> Record:
    _fields(raw, {"metric", "field", "limits"})
    field = raw.get("field")
    metric = raw.get("metric")
    if field not in p.equation.fields or metric not in metrics:
        raise ValueError(
            "Use an output field and an enabled diagnostic for the error limits."
        )
    limits = raw.get("limits", {})
    _fields(limits, {k.removeprefix("final_") for k in parts})
    bounds = {k: number(v, "error limit") for k, v in limits.items()}
    if not bounds or any(v < 0 for v in bounds.values()):
        raise ValueError("Set at least one nonnegative error limit.")
    return {"metric": metric, "field": field, "limits": bounds}


def _budget(
    p: Problem,
    a: Architecture,
    grid: Grid,
    parts: dict[str, int],
    t: Training | None,
    ticks: int,
) -> Record:
    n, cells = grid.counts(p)
    d = len(p.bounds)
    modes = len(harmonics(d, a.radius))
    count = a.parameters(p, ticks)
    samples = sum(parts.values())
    size = n * len(p.equation.fields) * grid.frames
    if count > 4_000_000 or modes > 512 or n * modes > 2**21:
        raise ValueError("Reduce width, mode radius, stack depth or grid size.")
    if size * samples > 12_000_000 or n * samples > 2_000_000:
        raise ValueError("Reduce sample count, frames or grid size.")
    batch = min(t.batch, parts["train"]) if t else 1
    activations = (
        batch * n * (a.width * (len(a.blocks) + 2) + a.rank * a.layers("branch"))
    )
    allocated = (
        count * 72
        + size * samples * (56 if t else 16)
        + activations * (48 if t else 16)
        + n * modes * 64
    )
    updates = t.epochs * ceil(parts["train"] / batch) if t else 0
    if (
        updates > 100_000
        or allocated > 1_500_000_000
        or count * updates > 50_000_000_000
    ):
        raise ValueError(
            "The interactive job is too large. Reduce epochs, width, grid or sample count."
        )
    return {
        "vertices": n,
        "cells": cells,
        "input_channels": channels(p),
        "output_channels": len(p.equation.fields),
        "ticks": ticks,
        "parameters": count,
        "trainable": (
            (a.width + 1) * len(p.equation.fields) * ticks
            if t.update == "head"
            else count
        )
        if t
        else 0,
        "modes": modes if a.radius else 0,
        "updates": updates,
        "batch": batch,
        "memory_mib": round(allocated / 1024**2, 2),
        "samples": samples,
    }


def _query(raw: Record, p: Problem, grid: Grid, directory: Path | None) -> Record:
    kind = raw.get("kind", "problem")
    if kind == "file":
        _fields(raw, {"kind", "preset", "sample", "project"})
        preset = raw.get("preset")
        if not isinstance(preset, str) or preset_file(directory, preset) is None:
            raise ValueError("Select an available PDEBench input file.")
        if p.preset and p.preset != preset:
            raise ValueError("Choose the input file matching this preset.")
        if p.family == "darcy" and raw.get("project"):
            raise ValueError("Darcy inputs use nearest-cell transfer.")
        if Problem.from_filename(preset).family != p.family:
            raise ValueError("Choose a file for this equation family.")
        sample = bounded(raw.get("sample", 0), "input sample", 0, 2**31 - 1)
        project = raw.get("project", False)
        if type(project) is not bool:
            raise ValueError("Select whether to project inputs.")
        return {"kind": kind, "preset": preset, "sample": sample, "project": project}
    if kind == "arrays":
        _fields(raw, {"kind", "values"})
        values = raw["values"]
        _fields(values, {"state", "permeability", "force"})
        Inputs(**values).check(p, grid.build(p))
        return {"kind": kind, "values": values}
    if kind not in ("problem", "generated", "shifted"):
        raise ValueError("Choose query inputs, generated inputs or a local file.")
    _fields(raw, {"kind", "shift"} if kind == "shifted" else {"kind"})
    return {"kind": kind, **({"shift": _factor(raw)} if kind == "shifted" else {})}


def _factor(raw: Record) -> float:
    factor = number(raw.get("shift", 1.6), "OOD multiplier")
    if not 1.05 <= factor <= 4:
        raise ValueError("Use an OOD multiplier between 1.05 and 4.")
    return factor


def _source(
    data: Record,
    p: Problem,
    parts: dict[str, int],
    ticks: int,
    infer: bool,
    directory: Path | None,
) -> tuple[Source, Record | None]:
    _fields(
        data,
        {"grid", "seed"}
        if infer
        else {"grid", "source", "seed", "dt", "dataset", "digest", "scheme"},
    )
    local = data.get("source") in ("local", "library")
    manifest = dataset_manifest(directory, data.get("dataset", "")) if local else None
    defaults = {"resolution": p.resolution, "frames": ticks + int(bool(p.end))}
    if manifest:
        if signature(Problem(**manifest["problem"])) != signature(p):
            raise ValueError("Choose a local dataset with matching physics.")
        for split, n in parts.items():
            if len(manifest["splits"].get(split, [])) < n:
                raise ValueError(
                    f"This dataset has fewer than {n} {split} trajectories."
                )
        defaults = manifest["grid"]
        if "digest" in data and data["digest"] != manifest["digest"]:
            raise ValueError("The dataset manifest has changed since configuration.")
    elif "digest" in data and data.get("source") != "pdebench":
        raise ValueError("Only local datasets have a manifest digest.")
    grid = Grid(**{**defaults, **data.get("grid", {})})
    if manifest and asdict(grid) != manifest["grid"]:
        raise ValueError("Use the local dataset grid and frame count.")
    options = {k: v for k, v in data.items() if k not in ("grid", "digest", "scheme")}
    scheme = None
    if "scheme" in data:
        scheme = Scheme.from_dict(data["scheme"]).bind(p, grid.build(p), grid.frames)
    source = Source(grid, scheme=scheme, **options)
    source.validate(p)
    if source.source == "pdebench":
        manifest = inspect_file(directory, source.dataset or "", p, parts, source.seed)
        if "digest" in data and data["digest"] != manifest["digest"]:
            raise ValueError("The selected training archive has changed.")
    return source, manifest


def prepare(
    raw: Record, *, model: FieldNetwork | None = None, directory: Path | None = None
) -> Plan:
    """Resolve a request before allocating data, optimizing or reading any labels."""
    op = raw.get("operation", "train")
    extra = {
        "train": {"architecture", "training", "validation", "samples"},
        "generate": {"dataset", "samples", "validation", "development", "shift"},
        "validate": {"distribution", "metrics", "shift", "samples", "criterion"},
        "infer": {"query"},
        "finalize": {"metrics", "shift", "samples", "criterion"},
    }
    if (
        not isinstance(op, str)
        or op not in extra
        or raw.get("format", FORMAT) != FORMAT
    ):
        raise ValueError("Unknown operator plan or operation.")
    _fields(
        raw, {"operation", "format", "name", "target", "problem", "data"} | extra[op]
    )
    if (raw.get("target") is None) != (model is None) or (
        op not in ("train", "generate") and model is None
    ):
        raise ValueError("Select a fitted model or an available checkpoint.")
    p = (
        Problem(**raw["problem"])
        if "problem" in raw
        else (model.problem if model else Problem("advection"))
    )
    if model and signature(p) != signature(model.problem):
        raise ValueError("This model has different physics or time horizon.")
    name = raw.get("name", f"{p.equation.name} · {op}")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not name.isprintable()
        or len(name) > 80
    ):
        raise ValueError("Use a visible experiment name of 1 to 80 characters.")
    options: Training | None = None
    if "architecture" in raw:
        a = Architecture.from_dict(raw["architecture"])
    else:
        a = model.blueprint if model else Architecture()
    if model and a != model.blueprint:
        raise ValueError(
            "Keep the architecture when fine-tuning, or train from scratch."
        )
    config: Record = {
        "operation": op,
        "format": FORMAT,
        "name": name.strip(),
        "problem": p.to_dict(),
    }
    if model:
        config["target"] = dict(raw["target"])
        if "trial" in config["target"]:
            config["target"]["fingerprint"] = model.fingerprint
    parts = {}
    if op == "generate":
        if model is not None:
            raise ValueError(
                "Generate trajectories using a scheme without model weights."
            )
        name = destination(directory, raw.get("dataset", ""))
        parts["train"] = bounded(raw.get("samples", 24), "training pairs", 2, 1024)
        parts["validation"] = bounded(
            raw.get("validation", 6), "validation pairs", 1, 256
        )
        dev = bounded(raw.get("development", 0), "development pairs", 0, 128)
        if dev:
            parts.update(id=dev, ood=dev)
        config.update(
            dataset=name,
            samples=parts["train"],
            validation=parts["validation"],
            development=dev,
        )
    elif op == "train":
        options = Training(**raw.get("training", {}))
        if options.update == "head" and not model:
            raise ValueError("Select a model before tuning only the readout.")
        parts["train"] = bounded(raw.get("samples", 24), "training pairs", 2, 1024)
        parts["validation"] = bounded(
            raw.get("validation", 6), "validation pairs", 1, 256
        )
        config.update(
            architecture=a.to_dict(),
            training=asdict(options),
            samples=parts["train"],
            validation=parts["validation"],
        )
    elif op == "infer":
        parts["inference"] = 1
    else:
        where = raw.get("distribution", "both")
        if where not in ("id", "ood", "both"):
            raise ValueError("Choose ID, OOD or both development partitions.")
        if op == "validate":
            config["distribution"] = where
        n = bounded(raw.get("samples", 4), "samples per distribution", 1, 128)
        prefix = "final_" if op == "finalize" else ""
        parts = {prefix + k: n for k in ("id", "ood") if where in ("both", k)}
        metrics = raw.get("metrics", list(METRICS))
        if (
            type(metrics) is not list
            or not metrics
            or not all(k in METRICS for k in metrics)
            or len(set(metrics)) != len(metrics)
        ):
            raise ValueError("Choose one or more distinct diagnostic quantities.")
        config.update(samples=n, metrics=metrics)
        if "criterion" in raw:
            config["criterion"] = _criterion(raw["criterion"], p, parts, metrics)
    ticks = len(model.mean) if model else (5 if p.end else 1)
    source, manifest = _source(
        raw.get("data", {}), p, parts, ticks, op == "infer", directory
    )
    if op == "generate" and source.source != "scheme":
        raise ValueError("Select a finite element scheme to generate a dataset.")
    if op in ("train", "generate"):
        ticks = source.grid.frames - int(bool(p.end))
        if model and ticks != len(model.mean):
            raise ValueError("Fine-tuning requires the original output frame count.")
    if op == "infer":
        config["query"] = _query(raw.get("query", {}), p, source.grid, directory)
        config["data"] = {"grid": asdict(source.grid), "seed": source.seed}
    else:
        config["data"] = source.to_dict()
        if manifest:
            config["data"]["digest"] = manifest["digest"]
        if (
            op in ("validate", "finalize", "generate")
            and source.source not in ("local", "library")
            and any(k.endswith("ood") for k in parts)
        ):
            config["shift"] = _factor(raw)
        elif "shift" in raw:
            raise ValueError("Only generated OOD inputs take a shift multiplier.")
    summary = _budget(p, a, source.grid, parts, options, ticks)
    summary.update(
        physics=signature(p),
        fields=list(p.equation.fields),
        shift=manifest.get("shift", shift_description(p))
        if manifest
        else shift_description(p),
        **(
            {"indices": manifest["indices"]}
            if manifest and "indices" in manifest
            else {}
        ),
        partitions=parts,
        **(
            {"teacher": manifest["teacher"]}
            if manifest and "teacher" in manifest
            else {}
        ),
    )
    return Plan(config, p, a, source, options, parts, summary, manifest)
