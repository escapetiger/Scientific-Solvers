"""Resolve explicitly selected model versions without replacing quick fits."""

from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from .._codec import identity
from ..problems import Problem
from .field import FieldNetwork, signature


def storage(models: Path, *parts: str) -> Path:
    path = models
    for part in (".operators", *parts):
        path = path / part
        if path.is_symlink():
            raise ValueError(
                "Use regular files and directories in the operator workspace."
            )
    return path


def model_path(models: Path, p: Problem) -> Path:
    return models / (signature(p) + ".npz")


def version_path(models: Path, fingerprint: str) -> Path:
    return storage(models, "library", identity(fingerprint), "model.npz")


def imported_path(models: Path, fingerprint: str) -> Path:
    return storage(models, "imports", identity(fingerprint) + ".npz")


def selected_path(models: Path, fingerprint: str, default: Path) -> Path:
    for path in (version_path(models, fingerprint), imported_path(models, fingerprint)):
        if path.exists() or path.is_symlink():
            return path
    return default


def load_checked(path: Path, expected: str | None = None) -> FieldNetwork:
    if path.is_symlink() or not path.is_file():
        raise ValueError(
            "Expected a regular operator file. Choose a different models directory."
        )
    try:
        return FieldNetwork.load(path, expected=expected)
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        ArithmeticError,
        EOFError,
        OSError,
        BadZipFile,
        ZlibError,
    ) as exc:
        raise ValueError(
            f"Invalid or mismatched operator {path.name}. Restore it or choose a fresh directory with --models."
        ) from exc


def local_model(
    models: Path, p: Problem, fingerprint: str | None = None
) -> FieldNetwork | None:
    """Distinguish a missing model from invalid or misplaced parameters."""
    path = model_path(models, p)
    if fingerprint is not None:
        path = selected_path(models, fingerprint, path)
    if not path.exists() and not path.is_symlink():
        return None
    model = load_checked(path, fingerprint)
    if signature(model.problem) != signature(p):
        raise ValueError(
            f"Invalid or mismatched operator {path.name}. Select a model for the same physics."
        )
    return model
