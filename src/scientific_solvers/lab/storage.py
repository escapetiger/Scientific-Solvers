"""Local immutable model versions and recoverable, bounded trial artifacts."""

import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from .._codec import decode, digest, encode, identity, mapping
from ..mesh import frozen, real
from ..neural.epochs import Checkpoint
from ..neural.field import FieldNetwork, signature
from ..neural.library import load_checked, selected_path, storage, version_path
from .data import Record

ACTIVE = ("queued", "running")
TERMINAL = ("success", "paused", "cancelled", "failed", "interrupted")
_RUN = re.compile("[a-f0-9]{32}")
_SCRATCH = re.compile(
    r"(?:weights-[0-9]+\.npz|moments-[0-9]+\.npz|field-[0-9]+\.npz|truth-[0-9]+\.npy|frozen\.npz|\.partial-[a-z0-9_]+)"
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def folder(models: Path, key: str) -> Path:
    if type(key) is not str or not _RUN.fullmatch(key):
        raise ValueError("Invalid operator run identifier.")
    return storage(models, "runs", key)


def _file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Operator artifact is unavailable.")
    return path


def load_record(path: Path) -> Record:
    value = decode(_file(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Invalid operator record.")
    return value


def read(root: Path) -> Record:
    state = load_record(root / "record.json")
    if (
        state.get("id") != root.name
        or state.get("schema") != "scientific-solvers/operator-run/1"
    ):
        raise ValueError("Mismatched operator record.")
    return state


def write(path: Path, row: Record) -> None:
    content = encode(row)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as f:
        f.write(content)
    os.replace(f.name, path)


def update(root: Path, state: Record, **changes: object) -> None:
    state.update(changes, updated=now())
    write(root / "record.json", state)


def check_roles(
    models: Path, queries: set[str], *, final: bool, run: str | None = None
) -> None:
    """Keep exact development inputs out of final pools across sources and runs.

    Store one small list of hashes per run. No reference values are needed.
    A local manifest allows the same check before a candidate is locked.
    """
    locks = storage(models, "locks")
    if not final and any((locks / f"query-{q}.json").exists() for q in queries):
        raise ValueError("An input is reserved for an independent final evaluation.")
    roles = ("development", "final") if final else ("final",)
    for role in roles:
        for path in locks.glob(role + "-*.json"):
            previous = load_record(path)
            if previous["id"] == run or queries.isdisjoint(previous["queries"]):
                continue
            if role == "development":
                raise ValueError(
                    "A final input was already used for training or development. "
                    "Choose an unused final partition."
                )
            raise ValueError(
                "An input is reserved for an independent final evaluation."
            )
    if run is not None:
        locks.mkdir(mode=0o700, parents=True, exist_ok=True)
        purpose = "final" if final else "development"
        path = locks / f"{purpose}-{run}.json"
        record = {"id": run, "queries": sorted(queries)}
        if path.exists():
            if load_record(path) != record:
                raise ValueError(
                    "The recorded trajectory inputs changed. Restore the original data."
                )
        else:
            write(path, record)


def brief(state: Record) -> Record:
    return {
        k: v
        for k, v in state.items()
        if k
        in (
            "id",
            "name",
            "family",
            "operation",
            "created",
            "status",
            "phase",
            "fraction",
            "epoch",
            "best_epoch",
            "best_loss",
            "target",
            "fingerprint",
            "latest",
            "lineage_known",
            "saved",
            "cleaned",
            "seconds",
            "error",
            "parent",
            "source",
            "early_stop",
            "last_loss",
            "summary",
            "cohort",
        )
    }


def orphaned(state: Record) -> bool:
    if state["status"] not in ACTIVE or os.name != "posix":
        return False
    try:
        os.kill(state["owner"], 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def history(models: Path) -> list[Record]:
    path = storage(models, "runs")
    runs = []
    if path.is_dir():
        for root in path.iterdir():
            if not _RUN.fullmatch(root.name) or root.is_symlink() or not root.is_dir():
                continue
            try:
                state = read(root)
                if orphaned(state):
                    state.update(status="interrupted", phase="Interrupted")
                runs.append(brief(state))
            except OSError, TypeError, KeyError, ValueError:
                continue
    return sorted(runs, key=lambda row: row["created"], reverse=True)


def describe(model: FieldNetwork) -> Record:
    return {
        "target": {"model": model.fingerprint, "physics": signature(model.problem)},
        "problem": model.problem.to_dict(),
        "samples": model.samples,
        "frames": len(model.mean) + int(bool(model.problem.end)),
        "architecture": model.blueprint.to_dict(),
        "parameters": sum(v.size for v in model.weights.values()),
    }


@lru_cache(maxsize=256)
def _describe(path: Path, stamp: int, size: int) -> Record:
    return describe(load_checked(path))


def library(models: Path) -> tuple[list[Record], int]:
    """Expose data-only metadata. Check the actual weights again on selection."""
    result: list[Record] = []
    invalid = 0
    root = storage(models, "library")
    paths = [
        (f, "default")
        for f in models.glob("*.npz")
        if re.fullmatch("[0-9a-f]{64}", f.stem)
    ]
    if root.is_dir():
        paths.extend(
            (v / "model.npz", "saved")
            for v in root.iterdir()
            if re.fullmatch("[0-9a-f]{64}", v.name) and not v.is_symlink()
        )
    incoming = storage(models, "imports")
    if incoming.is_dir():
        paths.extend(
            (v, "imported")
            for v in incoming.glob("*.npz")
            if re.fullmatch("[0-9a-f]{64}", v.stem)
        )
    for path, origin in paths:
        try:
            stat = _file(path).stat()
            item = _describe(path, stat.st_mtime_ns, stat.st_size)
            if origin == "saved":
                card = load_record(path.with_name("model.json"))
                if (
                    item["target"]["model"] != path.parent.name
                    or card["fingerprint"] != path.parent.name
                ):
                    raise ValueError("Mismatched model card.")
                result.append(
                    {
                        **item,
                        "name": card["name"],
                        "saved": True,
                        "id": card["id"],
                        "created": card["created"],
                        "grid": card["evaluation"]["data"]["grid"],
                        "lineage_known": card.get("lineage_known", False),
                    }
                )
            elif origin == "imported":
                if item["target"]["model"] != path.stem:
                    raise ValueError("Mismatched imported model.")
                result.append(
                    {
                        **item,
                        "name": item["problem"]["family"] + " · " + path.stem[:8],
                        "saved": False,
                        "imported": True,
                    }
                )
            else:
                if item["target"]["physics"] != path.stem:
                    raise ValueError("Mismatched model signature.")
                result.append(
                    {
                        **item,
                        "name": item["problem"]["family"]
                        + " · "
                        + item["target"]["model"][:8],
                        "saved": False,
                    }
                )
        except OSError, KeyError, ValueError, TypeError:
            invalid += 1
    result.sort(key=lambda v: (v["problem"]["family"], v["name"]))
    result.sort(key=lambda v: v.get("created", ""), reverse=True)
    unique: dict[str, Record] = {}
    for row in result:
        unique.setdefault(row["target"]["model"], row)
    return list(unique.values()), invalid


def resolve(models: Path, target: Record) -> tuple[FieldNetwork, Record]:
    if not isinstance(target, dict):
        raise ValueError("Choose an operator or trial checkpoint.")
    if "trial" in target:
        if "fingerprint" in target:
            mapping(target, "trial", "checkpoint", "fingerprint")
        else:
            mapping(target, "trial", "checkpoint")
        root = folder(models, target["trial"])
        state = read(root)
        part = target["checkpoint"]
        if (
            part not in ("best", "latest")
            or state["operation"] != "train"
            or state["status"] not in TERMINAL
            or state.get("cleaned")
            or "epoch" not in state
        ):
            raise ValueError("Select an available best or latest checkpoint.")
        epoch = state["best_epoch"] if part == "best" else state["epoch"]
        fp = state["fingerprint"] if part == "best" else state["latest"]
        if "fingerprint" in target and identity(target["fingerprint"]) != fp:
            raise ValueError(
                "This trial checkpoint has changed. Select the weights again."
            )
        model = load_checked(root / f"weights-{epoch}.npz", fp)
        return model, {
            "trial": state["id"],
            "name": state["name"],
            "epoch": epoch,
            "fingerprint": fp,
            "checkpoint": part,
        }
    mapping(target, "model", "physics")
    fp = identity(target["model"])
    physics = identity(target["physics"])
    path = selected_path(models, fp, models / (physics + ".npz"))
    model = load_checked(path, fp)
    if signature(model.problem) != physics:
        raise ValueError("The selected model has different physics.")
    return model, {"fingerprint": fp}


def save_epoch(root: Path, state: Record, cp: Checkpoint) -> None:
    """Publish both files before moving the record pointer. Keep best and last."""
    with NamedTemporaryFile(dir=root, prefix=".partial-", delete=False) as tmp:
        np.savez(tmp, allow_pickle=False, **cp.moments)
    moment_path = root / f"moments-{cp.epoch}.npz"
    os.replace(tmp.name, moment_path)
    with NamedTemporaryFile(dir=root, prefix=".partial-", delete=False) as tmp:
        temp = Path(tmp.name)
    cp.model.save(temp)
    os.replace(temp, root / f"weights-{cp.epoch}.npz")
    fp = cp.model.fingerprint
    state["history"].append(cp.row)
    update(
        root,
        state,
        epoch=cp.epoch,
        best_epoch=cp.best_epoch,
        best_loss=cp.best_loss,
        last_loss=cp.row["validation"],
        early_stop=cp.row["early_stop"],
        context=cp.context,
        moments=digest(moment_path.read_bytes()),
        latest=fp,
        fingerprint=fp if cp.best_epoch == cp.epoch else state["fingerprint"],
    )
    keep = {moment_path.name, f"weights-{cp.epoch}.npz", f"weights-{cp.best_epoch}.npz"}
    for path in root.iterdir():
        if (
            path.name.startswith(("weights-", "moments-"))
            and path.name not in keep
            and _SCRATCH.fullmatch(path.name)
        ):
            path.unlink()


def restore_epoch(root: Path, state: Record) -> Checkpoint:
    epoch = state["epoch"]
    model = load_checked(root / f"weights-{epoch}.npz", state["latest"])
    moments = _file(root / f"moments-{epoch}.npz")
    if digest(moments.read_bytes()) != state["moments"]:
        raise ValueError("Optimizer state has changed.")
    with np.load(moments, allow_pickle=False) as data:
        arrays = {k: frozen(real(data[k], k)) for k in data.files}
    return Checkpoint(
        model,
        state["context"],
        epoch,
        state["best_epoch"],
        state["best_loss"],
        arrays,
        state["history"][-1],
    )


def persist(models: Path, root: Path, state: Record) -> None:
    """Publish one fully verified directory. Never replace a different version."""
    fp = identity(state["parent"]["fingerprint"])
    dest = version_path(models, fp).parent
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if dest.exists():
        previous = load_record(dest / "model.json")
        if previous.get("id") != state["id"]:
            raise ValueError("This model already has a final evaluation.")
        load_checked(dest / "model.npz", fp)
        return
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "version"
        staging.mkdir(mode=0o700)
        path = staging / "model.npz"
        path.write_bytes(_file(root / "frozen.npz").read_bytes())
        model = load_checked(path, fp)
        card = {
            "schema": "scientific-solvers/operator-card/1",
            "fingerprint": fp,
            "id": state["id"],
            "created": state["created"],
            "name": state["name"],
            "parent": state["parent"],
            "training": state.get("training_record"),
            "lineage_known": state["lineage_known"],
            "evaluation": state["request"],
            "report": state["report"],
            **describe(model),
        }
        write(staging / "model.json", card)
        staging.rename(dest)


def scratch(root: Path) -> list[Path]:
    return [
        path
        for path in root.iterdir()
        if _SCRATCH.fullmatch(path.name) and not path.is_symlink() and path.is_file()
    ]


def cleanup(root: Path, *, apply: bool = False) -> Record:
    state = read(root)
    if state["status"] not in TERMINAL or (
        state["operation"] == "finalize" and not state.get("saved")
    ):
        raise ValueError(
            "Active jobs and pending final evaluations keep their recovery data."
        )
    paths = scratch(root)
    summary = {"files": len(paths), "bytes": sum(path.stat().st_size for path in paths)}
    if apply and paths:
        update(root, state, cleaned=True)
        for path in paths:
            path.unlink()
    return {**summary, "cleaned": bool(state.get("cleaned"))}
