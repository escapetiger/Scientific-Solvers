"""Validate portable Scientific Solvers weight archives before local retention."""

import os
from io import BytesIO
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np

from .._codec import mapping
from ..catalog import PDEBENCH_EQUATIONS
from ..neural.library import imported_path, load_checked
from .data import Record
from .storage import describe, folder, library, resolve

MAX_MODEL_BYTES = 48 * 1024**2


def _check_arrays(data: bytes) -> None:
    """Bound the decoded sizes, including dimensions embedded inside NPY headers."""
    if not 0 < len(data) <= MAX_MODEL_BYTES:
        raise ValueError("Choose an operator NPZ up to 48 MiB.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if (
                not 1 <= len(entries) <= 24
                or len(set(archive.namelist())) != len(entries)
                or sum(e.file_size for e in entries) > MAX_MODEL_BYTES
            ):
                raise ValueError("Unexpected array count or total size.")
            for e in entries:
                if (
                    e.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                    or e.flag_bits & 1
                    or not e.filename.endswith(".npy")
                ):
                    raise ValueError("Unexpected archive member.")
                with archive.open(e) as stream:
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError("Unsupported array format.")
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    if len(shape) > 5 or any(
                        type(n) is not int or not 0 <= n <= 4_000_000 for n in shape
                    ):
                        raise ValueError("Invalid tensor dimensions.")
                    if e.filename == "metadata.npy":
                        if shape or dtype.kind != "U" or dtype.itemsize > 256_000:
                            raise ValueError("Invalid operator description.")
                    elif dtype.kind != "f" or dtype.itemsize != 8:
                        raise ValueError("Expected real binary64 arrays.")
                    if stream.tell() + prod(shape) * dtype.itemsize != e.file_size:
                        raise ValueError("Invalid array size.")
    except (
        BadZipFile,
        ZlibError,
        ValueError,
        TypeError,
        EOFError,
        OverflowError,
        RuntimeError,
        RecursionError,
        KeyError,
        OSError,
        IndexError,
        AttributeError,
        NotImplementedError,
    ) as exc:
        raise ValueError(
            "Choose an intact Scientific Solvers operator NPZ with numeric weights."
        ) from exc


def register(models: Path, data: bytes, *, expected: str | None = None) -> Record:
    """Validate first, then publish a fresh numeric archive without replacing any model."""
    _check_arrays(data)
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "weights.npz"
        path.write_bytes(data)
        model = load_checked(path, expected)
    item = describe(model)
    if (
        model.problem.family not in PDEBENCH_EQUATIONS
        or item["frames"] > 65
        or item["parameters"] > 4_000_000
        or len(model.frequencies) > 512
    ):
        raise ValueError("This model exceeds the interactive limits.")
    fp = model.fingerprint
    existing = next((m for m in library(models)[0] if m["target"]["model"] == fp), None)
    if existing is not None:
        return existing
    dest = imported_path(models, fp)
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=dest.parent) as folder:
        path = Path(folder) / "checked.npz"
        model.save(path)
        load_checked(path, fp)
        try:
            os.link(path, dest)
        except FileExistsError:
            load_checked(dest, fp)
    return {
        **item,
        "name": model.problem.family + " · " + fp[:8],
        "saved": False,
        "imported": True,
    }


def import_model(path: Path, *, models: Path, expected: str | None = None) -> Record:
    """Add trusted data-only weights to a local library. The source remains untouched."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Choose a regular operator NPZ file.")
    with path.open("rb") as stream:
        return register(models, stream.read(MAX_MODEL_BYTES + 1), expected=expected)


def reuse_checkpoint(target: Record, *, models: Path) -> Record:
    """Keep one exact trial version available for later solves without final tests."""
    mapping(target, "trial", "checkpoint", "fingerprint")
    model, source = resolve(models, target)
    weights = folder(models, source["trial"]) / f"weights-{source['epoch']}.npz"
    item = import_model(weights, models=models, expected=model.fingerprint)
    return {**item, "source": source}
