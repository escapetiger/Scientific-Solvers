"""Portable experiments shared by the CLI and the local workbench."""

import os
from pathlib import Path
from secrets import token_hex

from .._codec import digest, encode
from ..neural.field import FieldNetwork
from ..neural.library import imported_path, load_checked, storage, version_path
from .data import Record, data_root
from .plans import Plan, prepare
from .storage import (
    check_roles,
    folder,
    history,
    load_record,
    now,
    orphaned,
    read,
    resolve,
    update,
    write,
)
from .worker import execute


def _declared_inputs(plan: Plan) -> set[str]:
    if plan.source.source not in ("local", "library") or plan.manifest is None:
        return set()
    return {
        row["query"]
        for part, size in plan.partitions.items()
        for row in plan.manifest["splits"][part][:size]
    }


def _protocols(models: Path, plan: Plan, fp: str) -> list[Path]:
    """Reserve a single final review per candidate and per local test pool."""
    paths = [storage(models, "locks", fp + ".json")]
    if plan.source.source == "pdebench":
        key = digest(encode(["PDEBench training partition", plan.source.dataset]))
        paths.append(storage(models, "locks", "data-" + key + ".json"))
    elif plan.manifest is not None:
        paths.extend(
            storage(models, "locks", "query-" + q + ".json")
            for q in sorted(_declared_inputs(plan))
        )
        for split in plan.partitions:
            entries = plan.manifest["splits"][split]
            key = digest(encode(sorted(v["query"] for v in entries)))
            paths.append(storage(models, "locks", "data-" + key + ".json"))
    return paths


def _check(
    models: Path, directory: Path | None, raw: Record
) -> tuple[Plan, FieldNetwork | None, Record]:
    if type(raw) is not dict:
        raise ValueError("Provide an operator plan.")
    model = None
    parent: Record = {}
    if "target" in raw:
        model, parent = resolve(models, raw["target"])
    try:
        plan = prepare(raw, model=model, directory=data_root(raw, models, directory))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            "Check the problem, source, grid and training fields."
        ) from exc
    final = plan.request["operation"] == "finalize"
    if model and final:
        for path in _protocols(models, plan, model.fingerprint):
            if path.exists():
                previous = load_record(path)
                raise ValueError(
                    f"This model or test pool is already locked. Open final run {previous['id'][:8]}."
                )
    if queries := _declared_inputs(plan):
        check_roles(models, queries, final=final)
    return plan, model, parent


def preview(raw: Record, *, models: Path, directory: Path | None = None) -> Record:
    plan, _, parent = _check(models, directory, raw)
    return {"request": plan.request, "summary": plan.summary, "parent": parent or None}


def _provenance(models: Path, parent: Record) -> tuple[Record | None, Record]:
    previous: Record
    if "trial" in parent:
        run = read(folder(models, parent["trial"]))
    else:
        card = version_path(models, parent["fingerprint"]).with_name("model.json")
        fp = parent["fingerprint"]
        if card.exists():
            info = load_record(card)
            if info.get("fingerprint") != fp:
                raise ValueError("The model card belongs to different weights.")
            if not info.get("training"):
                return None, {}
            run = info["training"]
        elif imported_path(models, fp).is_file():
            # Re-importing a local checkpoint must not discard its known exclusions.
            origin = next(
                (
                    r
                    for r in history(models)
                    if r["operation"] == "train"
                    and fp in (r.get("fingerprint"), r.get("latest"))
                ),
                None,
            )
            if origin is None:
                return None, {}
            run = read(folder(models, origin["id"]))
        else:
            return None, {}
        if fp not in (run.get("fingerprint"), run.get("latest")):
            raise ValueError("The retained training record differs from this model.")
    previous = {
        k: run[k]
        for k in (
            "id",
            "name",
            "request",
            "summary",
            "parent",
            "created",
            "seconds",
            "framework",
            "device",
            "history",
            "lineage",
            "lineage_known",
            "partitions",
            "context",
            "best_epoch",
            "epoch",
            "best_loss",
            "fingerprint",
            "latest",
            "early_stop",
        )
        if k in run
    }
    return previous, run.get("lineage", {})


def initialize(raw: Record, *, models: Path, directory: Path | None = None) -> Record:
    """Snapshot the exact parent parameters before any training or test access."""
    plan, model, parent = _check(models, directory, raw)
    op = plan.request["operation"]
    key = token_hex(16)
    root = folder(models, key)
    state: Record = {
        "schema": "scientific-solvers/operator-run/1",
        "owner": os.getpid(),
        "id": key,
        "name": plan.request["name"],
        "created": now(),
        "operation": op,
        "family": plan.problem.family,
        "summary": plan.summary,
        "request": plan.request,
        "parent": parent or None,
        "history": [],
        "phase": "Queued",
        "fraction": 0.0,
        "seconds": 0.0,
        "status": "queued",
        "attempts": 1,
        "lineage_known": not bool(model),
    }
    if model:
        previous, state["lineage"] = _provenance(models, parent)
        state["lineage_known"] = bool(previous and previous.get("lineage_known"))
        if op == "finalize":
            state["training_record"] = previous
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    reserved = []
    try:
        if model:
            model.save(root / "frozen.npz")
            load_checked(root / "frozen.npz", parent["fingerprint"])
            if op == "finalize":
                # The immutable candidate and protocol exist before reading any final labels.
                lock = {
                    "id": key,
                    "model": parent["fingerprint"],
                    "plan": digest(encode(plan.request)),
                }
                write(root / "protocol.json", lock)
                for path in _protocols(models, plan, parent["fingerprint"]):
                    path.parent.mkdir(mode=0o700, exist_ok=True)
                    try:
                        os.link(root / "protocol.json", path)
                    except FileExistsError as exc:
                        raise ValueError(
                            "A final evaluation already owns this candidate or dataset."
                        ) from exc
                    reserved.append(path)
        update(root, state)
    except Exception:
        for path in reserved:
            path.unlink(missing_ok=True)
        for part in ("protocol.json", "frozen.npz", "record.json"):
            (root / part).unlink(missing_ok=True)
        if not any(root.iterdir()):
            root.rmdir()
        raise
    return state


def resume_run(models: Path, key: str) -> Record:
    root = folder(models, key)
    state = read(root)
    if orphaned(state):
        state["status"] = "interrupted"
    if state["status"] not in (
        "cancelled",
        "paused",
        "interrupted",
        "failed",
    ) or state.get("cleaned"):
        raise ValueError("Resume an interrupted run with its recovery files intact.")
    for marker in ("stop", "pause"):
        (root / marker).unlink(missing_ok=True)
    state.pop("error", None)
    update(
        root,
        state,
        status="queued",
        phase="Resuming",
        attempts=state["attempts"] + 1,
        owner=os.getpid(),
    )
    return state


def run(raw: Record, *, models: Path, directory: Path | None = None) -> Record:
    """Run a synchronous experiment. Framework imports remain confined to training."""
    state = initialize(raw, models=models, directory=directory)
    execute(models, directory, state["id"])
    return read(folder(models, state["id"]))
