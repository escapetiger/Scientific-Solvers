"""Trajectory-level partitions for operator development and independent evaluation."""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from .._checks import count, number
from .._codec import decode, digest, encode, identity, mapping
from ..catalog import PDEBENCH_EQUATIONS
from ..inputs import Inputs
from ..mesh import Array, Mesh, generated_counts, make_mesh, real
from ..neural.field import signature
from ..neural.fit import Pairs
from ..neural.library import storage
from ..numerical.evolve import Progress as SolveProgress
from ..pdebench import read_inputs
from ..problems import Problem
from ..schemes import Scheme, nodal_observations
from ..training import _example
from .benchmark import source_file, trajectory

type Record = dict[str, Any]
type Pair = tuple[Inputs, Array]
SPLITS = ("train", "validation", "id", "ood", "final_id", "final_ood")
_DATASET = "scientific-solvers/operator-data/1"
_GENERATED = "scientific-solvers/operator-data/2"
_MAX_FILE = 128 * 1024**2


def bounded(value: int, name: str, minimum: int, maximum: int) -> int:
    if count(value, name, minimum) > maximum:
        raise ValueError(f"Choose {name} from {minimum} to {maximum}.")
    return value


def _name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        "[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value
    ):
        raise ValueError(
            "Use a short dataset name with letters, digits, hyphens and underscores."
        )
    return value


@dataclass(frozen=True, slots=True)
class Grid:
    """One reproducible mesh and uniform observation grid."""

    resolution: int
    frames: int
    kind: str = "structured"
    grid_seed: int = 0

    def validate(self, p: Problem) -> None:
        if p.family not in PDEBENCH_EQUATIONS:
            raise ValueError(
                "Field operators require a PDEBench family with variable inputs."
            )
        d = len(p.bounds)
        bounded(self.resolution, "intervals per axis", 2, (2048, 64, 12)[d - 1])
        bounded(self.frames, "frames", 2 if p.end else 1, 65 if p.end else 1)
        bounded(self.grid_seed, "mesh seed", 0, 2**32 - 1)
        if self.kind not in ("structured", "unstructured"):
            raise ValueError("Select a structured or unstructured grid.")
        if self.counts(p)[0] * self.frames * len(p.equation.fields) > 1_000_000:
            raise ValueError(
                "Reduce the grid or frame count for interactive observations."
            )

    def counts(self, p: Problem) -> tuple[int, int]:
        return generated_counts((self.resolution,) * len(p.bounds), self.kind)

    def build(self, p: Problem) -> Mesh:
        self.validate(p)
        return make_mesh(p.bounds, self.resolution, kind=self.kind, seed=self.grid_seed)


def query_digest(data: Inputs) -> str:
    key = sha256()
    for name in ("state", "force", "permeability"):
        value = getattr(data, name)
        if value is not None:
            key.update(encode([name, value.shape]))
            key.update(value.astype("<f8", copy=False).tobytes())
    return key.hexdigest()


def shifted(data: Inputs, p: Problem, factor: float) -> Inputs:
    """Explicit covariate shift with the same field signature and boundary data."""
    if data.permeability is not None:
        return Inputs(permeability=data.permeability * factor)
    assert data.state is not None
    state = data.state.copy()
    if p.family == "1d_reacdiff":
        state /= factor
    elif p.family == "swe":
        state[:, 0] *= factor
    elif p.family.endswith("_cfd"):
        state[:, -1] *= factor
    else:
        state *= factor
    return Inputs(state, force=data.force)


def shift_description(p: Problem) -> str:
    if p.family.endswith("_cfd"):
        return "Multiply initial pressure"
    return {
        "1d_reacdiff": "Divide initial population",
        "darcy": "Multiply permeability",
        "swe": "Multiply initial water depth",
    }.get(p.family, "Multiply initial state")


def _translation(p: Problem, mesh: Mesh, data: Inputs, frames: int) -> Array:
    """Exact periodic translation of the supplied piecewise linear initial field."""
    assert data.state is not None
    lo, hi = p.bounds[0]
    x = mesh.points[:, 0]
    order = np.argsort(x)
    t = np.linspace(0, p.end, frames)
    foot = (x[None, :] - lo - p.parameters["beta"] * t[:, None]) % (hi - lo) + lo
    result: Array = np.interp(foot, x[order], data.state[order, 0])[:, :, None]
    result[0] = data.state
    return result


def synthetic_input(
    p: Problem,
    mesh: Mesh,
    split: str,
    index: int,
    seed: int,
    shift: float = 1.6,
    *,
    seal: str = "",
) -> Inputs:
    """Changing a split size cannot move a trajectory between partitions."""
    if split not in (*SPLITS, "inference") or split.startswith("final_") != bool(seal):
        raise ValueError("Use a dedicated stream for the requested partition.")
    key = digest(encode(["operator-inputs/1", signature(p), split, index, seed, seal]))
    rng = np.random.default_rng(int(key, 16))
    data = _example(p, mesh, rng)
    if split.endswith("ood"):
        data = shifted(data, p, shift)
    data.check(p, mesh)
    return data


@dataclass(frozen=True, slots=True)
class Source:
    """The grid and reference source are independent of the neural architecture."""

    grid: Grid
    source: str = "cg"
    seed: int = 811
    dt: float | None = None
    dataset: str | None = None
    scheme: Scheme | None = None

    def to_dict(self) -> Record:
        info = {
            "source": self.source,
            "grid": asdict(self.grid),
            "seed": self.seed,
            "dt": self.dt,
            "dataset": self.dataset,
        }
        return {**info, **({"scheme": self.scheme.to_dict()} if self.scheme else {})}

    def validate(self, p: Problem) -> None:
        self.grid.validate(p)
        bounded(self.seed, "dataset seed", 0, 2**32 - 1)
        if self.source not in (
            "cg",
            "scheme",
            "translation",
            "local",
            "library",
            "pdebench",
        ):
            raise ValueError(
                "Choose a scheme, translation, PDEBench or local reference source."
            )
        if (self.source == "scheme") != (self.scheme is not None) or (
            self.scheme is not None and not isinstance(self.scheme, Scheme)
        ):
            raise ValueError(
                "Choose a finite element scheme only for scheme-generated data."
            )
        if self.source == "translation" and (
            p.family != "advection" or p.boundary != "periodic"
        ):
            raise ValueError(
                "Exact translation requires periodic one-dimensional advection."
            )
        if self.dt is not None and (
            self.source not in ("cg", "scheme")
            or not p.end
            or not 0 < number(self.dt, "time step")
            or p.end / self.dt > 50_000
        ):
            raise ValueError(
                "Use a positive scheme step with at most 50000 nominal steps."
            )
        if self.source in ("local", "library"):
            _name(self.dataset or "")
        elif self.source == "pdebench":
            if not isinstance(self.dataset, str):
                raise ValueError("Choose a PDEBench training file.")
        elif self.dataset is not None:
            raise ValueError("Only a local dataset takes a dataset name.")

    def pairs(
        self,
        p: Problem,
        mesh: Mesh,
        split: str,
        n: int,
        *,
        shift: float = 1.6,
        directory: Path | None = None,
        seal: str = "",
        manifest: Record | None = None,
        progress: SolveProgress | None = None,
    ) -> Iterator[Pair]:
        """Yield split trajectories. Report substeps of generated solver references."""
        self.validate(p)
        teacher = (
            self.scheme.bind(p, mesh, self.grid.frames) if self.scheme else Scheme()
        )
        if split not in SPLITS or split.startswith("final_") != bool(seal):
            raise ValueError("Use an independent evaluation partition after freezing.")
        if self.source in ("local", "library"):
            if manifest is None or directory is None or self.dataset is None:
                raise ValueError("Check the local data directory and dataset manifest.")
            yield from _read_split(directory, self.dataset, manifest, split, n, p, mesh)
            return
        for i in range(n):
            if self.source == "pdebench":
                if manifest is None or self.dataset is None:
                    raise ValueError(
                        "Verify the training file before reading trajectories."
                    )
                path = source_file(directory, self.dataset, p)
                index = manifest["indices"][split][i]
                data = read_inputs(path, p, mesh, sample=index)
                if not split.endswith("ood"):
                    values = trajectory(
                        path, p, mesh, index, manifest["times"], self.grid.frames
                    )
                    yield data, _validate_pair(p, mesh, self.grid.frames, data, values)
                    continue
                # A shifted input no longer has the file's target. Use an
                # independent solve of the explicitly transformed query.
                data = shifted(data, p, shift)
                data.check(p, mesh)
            else:
                data = synthetic_input(p, mesh, split, i, self.seed, shift, seal=seal)
            if self.source == "translation":
                label = _translation(p, mesh, data, self.grid.frames)
            else:

                def advance(phase: str, fraction: float, steps: int) -> None:
                    if progress:
                        progress(
                            f"{split} {i + 1}/{n} · {phase}", (i + fraction) / n, steps
                        )

                solution = teacher.solve(
                    p,
                    mesh,
                    inputs=data,
                    frames=self.grid.frames,
                    dt=self.dt,
                    progress=advance if progress else None,
                )
                label = nodal_observations(solution)
                # For transient training the input is supplied exactly. Only
                # positive-time observations are targets, even for DG0.
                if data.state is not None and self.scheme:
                    label = label.copy()
                    label[0, :, : data.state.shape[1]] = data.state
            yield data, label


def data_root(raw: Record, models: Path, directory: Path | None) -> Path | None:
    """Resolve generated datasets below the model store. External files remain read-only."""
    data = raw.get("data")
    if raw.get("operation") == "generate" or (
        isinstance(data, dict) and data.get("source") == "library"
    ):
        return storage(models, "datasets")
    return directory


def destination(directory: Path | None, name: str) -> str:
    if directory is None or _dataset_dir(directory, name).exists():
        raise ValueError("Choose an unused dataset name.")
    return name


def _dataset_dir(directory: Path, name: str) -> Path:
    root = directory / "operator-data"
    path = root / _name(name)
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Expected a local dataset directory.")
    return path


def _validate_pair(
    p: Problem, mesh: Mesh, frames: int, data: Inputs, target: Array
) -> Array:
    data.check(p, mesh)
    values = real(target, "trajectory")
    if values.shape != (frames, len(mesh.points), len(p.equation.fields)):
        raise ValueError("Expected a trajectory with shape [time, vertex, field].")
    if data.state is not None and not np.allclose(
        values[0, :, : data.state.shape[1]], data.state, rtol=1e-6, atol=1e-8
    ):
        raise ValueError("The initial label must match the supplied field.")
    return values


def write_dataset(
    directory: Path,
    name: str,
    problem: Problem,
    grid: Grid,
    partitions: Mapping[str, Pairs],
    *,
    shift: str = "",
    teacher: Source | None = None,
    progress: Callable[[int], None] | None = None,
) -> Path:
    """Write an explicitly partitioned dataset below the workbench data root.

    Each trajectory has its own small data-only file. No split is inferred
    from a filename or frame ordering. Existing datasets are never overwritten.
    """
    dest = _dataset_dir(directory, name)
    if teacher is not None:
        teacher.validate(problem)
        if (
            teacher.grid != grid
            or teacher.source != "scheme"
            or any(k.startswith("final_") for k in partitions)
        ):
            raise ValueError(
                "Record a scheme teacher on its own grid for development data only."
            )
    if dest.exists():
        raise ValueError("Choose an unused dataset name.")
    if not partitions or set(partitions) - set(SPLITS):
        raise ValueError(f"Supply named trajectory partitions from {SPLITS}.")
    if (
        not isinstance(shift, str)
        or len(shift) > 200
        or (any(k.endswith("ood") for k in partitions) and not shift.strip())
    ):
        raise ValueError("Describe the OOD shift in 1 to 200 characters.")
    mesh = grid.build(problem)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    splits: dict[str, list[Record]] = {}
    seen: set[str] = set()
    with TemporaryDirectory(dir=dest.parent) as folder:
        staging = Path(folder) / "dataset"
        staging.mkdir(mode=0o700)
        for split, pairs in partitions.items():
            bounded(len(pairs), f"{split} trajectories", 1, 4096)
            splits[split] = []
            for i, (data, target) in enumerate(pairs):
                values = _validate_pair(problem, mesh, grid.frames, data, target)
                q = query_digest(data)
                if q in seen:
                    raise ValueError(
                        "Repeated trajectory inputs across or within partitions."
                    )
                seen.add(q)
                arrays: Record = {
                    k: getattr(data, k)
                    for k in ("state", "force", "permeability")
                    if getattr(data, k) is not None
                }
                path = staging / f"{split}-{i}.npz"
                np.savez_compressed(path, allow_pickle=False, values=values, **arrays)
                splits[split].append({"query": q, "sha256": digest(path.read_bytes())})
                if progress:
                    progress(len(seen))
        manifest = {
            "schema": _GENERATED if teacher else _DATASET,
            **({"teacher": teacher.to_dict()} if teacher else {}),
            "problem": problem.to_dict(),
            "grid": asdict(grid),
            "mesh": mesh.fingerprint,
            "shift": shift.strip(),
            "splits": splits,
        }
        (staging / "manifest.json").write_bytes(encode(manifest))
        staging.rename(dest)
    return dest


def dataset_manifest(directory: Path | None, name: str) -> Record:
    if directory is None:
        raise ValueError("Start the workbench with --data-dir to use a local dataset.")
    path = _dataset_dir(directory, name) / "manifest.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 5_000_000:
        raise ValueError("Local dataset manifest is unavailable.")
    raw = path.read_bytes()
    payload = decode(raw)
    generated = isinstance(payload, dict) and payload.get("schema") == _GENERATED
    info = mapping(
        payload,
        "schema",
        "problem",
        "grid",
        "mesh",
        "shift",
        "splits",
        *(["teacher"] if generated else []),
    )
    if (
        info["schema"] not in (_DATASET, _GENERATED)
        or type(info["splits"]) is not dict
        or not info["splits"]
    ):
        raise ValueError("Unsupported operator dataset.")
    problem = Problem(**info["problem"])
    grid = Grid(**info["grid"])
    grid.validate(problem)
    if generated:
        spec = mapping(
            info["teacher"], "source", "grid", "scheme", "seed", "dt", "dataset"
        )
        if (
            spec["source"] != "scheme"
            or spec["grid"] != info["grid"]
            or any(key.startswith("final_") for key in info["splits"])
        ):
            raise ValueError("Invalid development dataset provenance.")
        Source(
            grid,
            "scheme",
            spec["seed"],
            spec["dt"],
            spec["dataset"],
            Scheme.from_dict(spec["scheme"]),
        ).validate(problem)
    identity(info["mesh"])
    if type(info["shift"]) is not str or len(info["shift"]) > 200:
        raise ValueError("Invalid shift description.")
    seen: set[str] = set()
    for name, entries in info["splits"].items():
        if (
            name not in SPLITS
            or type(entries) is not list
            or not 1 <= len(entries) <= 4096
        ):
            raise ValueError("Invalid partition name or trajectory count.")
        if name.endswith("ood") and not info["shift"].strip():
            raise ValueError("Missing local OOD description.")
        for entry in entries:
            row = mapping(entry, "query", "sha256")
            identity(row["sha256"])
            q = identity(row["query"])
            if q in seen:
                raise ValueError(
                    "Repeated trajectory inputs across or within partitions."
                )
            seen.add(q)
    return {**info, "digest": digest(raw)}


def datasets(directory: Path | None) -> list[Record]:
    result: list[Record] = []
    if directory is None:
        return result
    root = directory / "operator-data"
    if root.is_symlink() or not root.is_dir():
        return result
    for path in sorted(root.iterdir()):
        if path.is_symlink() or not path.is_dir() or path.name.startswith("."):
            continue
        try:
            info = dataset_manifest(directory, path.name)
            result.append(
                {
                    "name": path.name,
                    "problem": info["problem"],
                    "grid": info["grid"],
                    "shift": info["shift"],
                    "digest": info["digest"],
                    **({"teacher": info["teacher"]} if "teacher" in info else {}),
                    "splits": {k: len(v) for k, v in info["splits"].items()},
                }
            )
        except ValueError, TypeError, KeyError, OSError, RecursionError:
            continue
    return result


def _read_split(
    directory: Path, name: str, info: Record, split: str, n: int, p: Problem, mesh: Mesh
) -> Iterator[Pair]:
    if info["mesh"] != mesh.fingerprint or signature(
        Problem(**info["problem"])
    ) != signature(p):
        raise ValueError(
            "The dataset mesh or physics differs from the selected source."
        )
    if len(info["splits"].get(split, [])) < n:
        raise ValueError(f"Insufficient {split} trajectories in this dataset.")
    root = _dataset_dir(directory, name)
    for i, entry in enumerate(info["splits"][split][:n]):
        path = root / f"{split}-{i}.npz"
        if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_FILE:
            raise ValueError("Missing or oversized local trajectory.")
        with path.open("rb") as stream:
            if digest(stream.read()) != entry["sha256"]:
                raise ValueError(
                    "A local trajectory has changed. Restore the original dataset."
                )
            stream.seek(0)
            try:
                with ZipFile(stream) as archive:
                    if (
                        len(archive.infolist()) > 3
                        or sum(v.file_size for v in archive.infolist()) > _MAX_FILE
                    ):
                        raise ValueError("Oversized trajectory arrays.")
                stream.seek(0)
                with np.load(stream, allow_pickle=False) as arrays:
                    if set(arrays.files) - {"values", "state", "force", "permeability"}:
                        raise ValueError("Unexpected trajectory arrays.")
                    fields = {k: arrays[k] for k in arrays.files if k != "values"}
                    data = Inputs(**fields)
                    target = _validate_pair(
                        p, mesh, info["grid"]["frames"], data, arrays["values"]
                    )
            except (BadZipFile, EOFError, KeyError, TypeError) as exc:
                raise ValueError("Invalid local trajectory file.") from exc
        if query_digest(data) != entry["query"]:
            raise ValueError(
                "A local trajectory does not match its declared partition."
            )
        yield data, target
