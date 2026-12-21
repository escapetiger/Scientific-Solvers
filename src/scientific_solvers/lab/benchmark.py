"""Bounded supervised access to explicitly designated PDEBench training files."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .._codec import digest, encode
from ..catalog import PRESETS
from ..mesh import Array, Indices, Mesh
from ..neural.field import signature
from ..pdebench import read_frame
from ..problems import Problem
from ..studies.catalogue import preset_file

# Partition whole trajectories before shuffling. Changing size or seed
# never moves a query into another role, including in a later experiment.
_LANES = {
    "train": (0, 1, 2, 3, 4),
    "validation": (5,),
    "id": (6,),
    "ood": (7,),
    "final_id": (8,),
    "final_ood": (9,),
}


def _ids(n: int, split: str, seed: int) -> Indices:
    rows = np.arange(0, n, 10, dtype=np.int64)
    indices = (rows[:, None] + np.array(_LANES[split])).ravel()
    ids: Indices = indices[indices < n]
    np.random.default_rng((seed, _LANES[split][0])).shuffle(ids)
    return ids


def source_file(directory: Path | None, name: str, p: Problem) -> Path:
    if (
        not isinstance(name, str)
        or name not in PRESETS
        or PRESETS[name].split != "train"
    ):
        raise ValueError("Only designated PDEBench training files can supply labels.")
    file = preset_file(directory, name)
    if not file:
        raise ValueError("The selected PDEBench training file is unavailable.")
    original = Problem.from_filename(name)
    if (
        p.preset not in (None, name)
        or p.end > original.end
        or signature(replace(original, end=p.end)) != signature(p)
    ):
        raise ValueError(
            "Use the selected file's physics. A shorter observation horizon is allowed."
        )
    return file


def inspect_file(
    directory: Path | None, name: str, p: Problem, parts: dict[str, int], seed: int
) -> dict[str, Any]:
    """Read only the header and coordinates. Never inspect a label to choose examples."""
    path = source_file(directory, name, p)
    import h5py

    d = len(p.bounds)
    primary = "density" if p.family.endswith("_cfd") else "tensor"
    stat = path.stat()
    with h5py.File(path, "r") as h:

        def array(key: str) -> Any:
            if (
                key not in h
                or not isinstance(h[key], h5py.Dataset)
                or h[key].dtype.kind not in "fiu"
            ):
                raise ValueError(
                    f"Expected a numeric {key} array in this training file."
                )
            return h[key]

        block = array(primary)
        if block.ndim != (d + 2) and not (p.family == "darcy" and block.ndim == d + 1):
            raise ValueError("Supervised training needs a batched PDEBench archive.")
        n = int(block.shape[0])
        if n < 1 or n > 1_000_000:
            raise ValueError("Choose a file with up to one million trajectories.")
        shape = block.shape[-d:]
        if np.prod(shape, dtype=object) * len(p.equation.fields) > 12_000_000:
            raise ValueError("A single PDEBench frame is too large for this workbench.")
        for axis, length in zip("xyz"[:d], shape, strict=True):
            if length < 2 or array(f"{axis}-coordinate").shape != (length,):
                raise ValueError("The spatial axes must match the training fields.")
        if p.family.endswith("_cfd"):
            for key in ["pressure", *("V" + c for c in "xyz"[:d])]:
                if array(key).shape != block.shape:
                    raise ValueError(
                        "All gas fields must share a batch, time and spatial grid."
                    )
        if p.family == "darcy":
            valid = ((n, *shape), (n, 1, *shape))
            if block.shape not in valid or array("nu").shape not in valid:
                raise ValueError(
                    "Use a single Darcy solution and permeability per input."
                )
        if p.end:
            frames = int(block.shape[1])
            if not 2 <= frames <= 1_000_000:
                raise ValueError("Invalid number of time samples in the training file.")
            t = array("t-coordinate")
            if t.ndim != 1 or len(t) < frames:
                raise ValueError(
                    "Expected one common time axis for the training trajectories."
                )
            times = np.asarray(t[:frames], dtype=np.float64)
            if (
                not np.isfinite(times).all()
                or times[0] != 0
                or np.any(np.diff(times) <= 0)
                or times[-1] + 1e-6 * max(p.end, 1.0) < p.end
            ):
                raise ValueError(
                    "The file must start at zero and cover the requested time horizon."
                )
        else:
            times = np.zeros(1)
    selected = {}
    for part, k in parts.items():
        candidates = _ids(n, part, seed)
        if len(candidates) < k:
            raise ValueError(
                f"This archive provides {len(candidates)} {part} trajectories. Reduce the requested count or choose another dataset."
            )
        selected[part] = [int(v) for v in candidates[:k]]
    return {
        "name": name,
        "indices": selected,
        "times": times,
        "digest": digest(
            encode(
                [
                    name,
                    stat.st_size,
                    stat.st_mtime_ns,
                    [n, *map(int, shape)],
                    digest(times.tobytes()),
                ]
            )
        ),
    }


def trajectory(
    path: Path, p: Problem, mesh: Mesh, sample: int, times: Array, frames: int
) -> Array:
    """Interpolate each requested time using only its two enclosing snapshots."""
    output = []
    cache: dict[int, Array] = {}

    def values(i: int) -> Array:
        if i not in cache:
            stored = read_frame(path, family=p.family, sample=sample, frame=i)
            if stored.time != times[i] or stored.frames != len(times):
                raise ValueError("Inconsistent time coordinates in this trajectory.")
            cache[i] = np.column_stack(
                [
                    stored.interpolate(
                        k, mesh.points, periodic=p.periodic, bounds=p.bounds
                    )
                    for k in p.equation.fields
                ]
            )
        return cache[i]

    for moment in np.linspace(0, p.end, frames):
        right = min(int(np.searchsorted(times, moment)), len(times) - 1)
        left = max(0, right - 1)
        cache = {k: v for k, v in cache.items() if k >= left}
        if left == right or np.isclose(times[right], moment, rtol=1e-6, atol=1e-12):
            output.append(values(right))
        else:
            alpha = (moment - times[left]) / (times[right] - times[left])
            if not 0 <= alpha <= 1:
                raise ValueError("The requested time lies outside the archive.")
            output.append((1 - alpha) * values(left) + alpha * values(right))
    return np.stack(output)
