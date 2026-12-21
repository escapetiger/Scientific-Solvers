"""Bounded HDF5 access for PDEBench. No automatic downloads or split selection."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ._checks import count
from .catalog import EQUATIONS, PRESETS, Bounds
from .inputs import InputOrigin, Inputs, check_state, conserved, primitive
from .mesh import Array, Mesh, frozen, real
from .problems import Problem
from .sampling import grid_values, project_to_nodes

type Source = Path | str | BinaryIO


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """One physical snapshot, axes ordered x, y, z. No implied velocity or pressure."""

    family: str
    sample: int
    index: int
    frames: int
    time: float
    axes: tuple[Array, ...]
    fields: Mapping[str, Array]

    def check_domain(self, bounds: Bounds) -> None:
        """Allow the half-cell margins of a cell-centered file."""
        for (lo, hi), axis in zip(bounds, self.axes, strict=True):
            dx = max(axis[1] - axis[0], axis[-1] - axis[-2])
            if max(abs(lo - axis[0]), abs(hi - axis[-1])) > 1.01 * dx:
                raise ValueError("The file coordinates and problem domain disagree.")

    def interpolate(
        self,
        name: str,
        points: Array,
        *,
        periodic: tuple[int, ...] = (),
        bounds: Bounds | None = None,
        nearest: bool = False,
    ) -> Array:
        """Extend cell centers constantly to walls and wrap periodic endpoints."""
        x = real(points, "observation points").copy()
        if x.ndim != 2 or x.shape[1] != len(self.axes):
            raise ValueError("Unexpected coordinate dimensions.")
        if bounds is not None:
            self.check_domain(bounds)
        values = self.fields[name]
        axes = list(self.axes)
        for i, axis in enumerate(axes):
            if i in periodic:
                dx = float(np.median(np.diff(axis)))
                period = (
                    (axis[-1] - axis[0] + dx)
                    if bounds is None
                    else bounds[i][1] - bounds[i][0]
                )
                x[:, i] = (x[:, i] - axis[0]) % period + axis[0]
                if axis[-1] < axis[0] + period:
                    axes[i] = np.r_[axis, axis[0] + period]
                    values = np.concatenate(
                        (values, np.take(values, [0], axis=i)), axis=i
                    )
            else:
                x[:, i] = np.clip(x[:, i], axis[0], axis[-1])
        fn = RegularGridInterpolator(
            axes, values, method="nearest" if nearest else "linear"
        )
        result: Array = np.asarray(fn(x), dtype=np.float64)
        return result

    def grid_errors(
        self, mesh: Mesh, local: Array, names: tuple[str, ...]
    ) -> dict[str, dict[str, float | None]]:
        """Compare simplex-local fields on the physical file grid, channel by channel."""
        self.check_domain(mesh.bounds)
        if local.shape != (*mesh.cells.shape, len(names)):
            raise ValueError("Expected one vertex value per cell and field.")
        return self.sample_errors(grid_values(mesh, local, self.axes), names)

    def sample_errors(
        self, sampled: Array, names: tuple[str, ...]
    ) -> dict[str, dict[str, float | None]]:
        """Compare samples evaluated on the file axes, including native high-order fields."""
        result: dict[str, dict[str, float | None]] = {}
        for j, name in enumerate(names):
            ref = self.fields[name]
            prediction = sampled[..., j]
            if prediction.shape != ref.shape:
                raise ValueError(
                    "Observed field shape differs from its coordinate axes."
                )
            rms = float(np.sqrt(np.mean(ref**2)))
            rmse = float(np.sqrt(np.mean((prediction - ref) ** 2)))
            result[name] = {
                "rmse": rmse,
                "reference_rms": rms,
                "relative_l2": rmse / rms if rms else None,
            }
        return result


def _index(i: int, n: int, label: str) -> int:
    count(i, label, 0)
    if i >= n:
        raise IndexError(f"{label} {i} is outside 0 to {n - 1}.")
    return i


def _time(dataset: Any, index: int, sample: int = 0) -> float:
    raw = dataset[sample, index] if dataset.ndim == 2 else dataset[index]
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError("Invalid time coordinate.")
    return value


def _read(
    source: Source,
    family: str | None,
    sample: int,
    index: int,
    stride: int,
    *,
    inputs_only: bool,
) -> Frame:
    import h5py

    if isinstance(source, (str, Path)):
        name = Path(source).name
        if name in PRESETS:
            known = PRESETS[name].family
            if family is not None and family != known:
                raise ValueError("File preset and equation family differ.")
            family = known
    if family is None or family not in EQUATIONS:
        raise ValueError("Specify a known PDEBench family for unnamed samples.")
    count(sample, "sample", 0)
    count(index, "frame", -1)

    def frame_index(length: int) -> int:
        return _index(length - 1 if index == -1 else index, length, "frame")

    count(stride, "stride")
    d = EQUATIONS[family].dimension
    spatial = (slice(None, None, stride),) * d
    coords = "xyz"[:d]
    fields: dict[str, Array] = {}
    with h5py.File(source, "r") as f:
        if family in ("diff_sorp", "2d_reacdiff", "swe"):
            key = next((k for k in (f"{sample:04d}", str(sample)) if k in f), None)
            if key is None:
                raise IndexError("Unknown sample group.")
            group = f[key]
            block = group["data"]
            frames = block.shape[0]
            index = frame_index(frames)
            raw = block[index, *spatial]
            if raw.ndim == d:
                raw = raw[..., None]
            # The FitzHugh–Nagumo generator stores [time, Ny, Nx, channel].
            # The other grouped arrays already use x before y.
            if family == "2d_reacdiff":
                raw = raw.swapaxes(0, 1)
            channels = EQUATIONS[family].fields
            if family == "swe" and raw.shape[-1] == 1:
                channels = ("height",)
            if raw.ndim != d + 1 or raw.shape[-1] != len(channels):
                raise ValueError("Unexpected grouped channel layout.")
            fields.update((k, raw[..., j]) for j, k in enumerate(channels))
            axes = tuple(group["grid"][k][::stride] for k in coords)
            time = _time(group["grid"]["t"], index)
        elif family == "ns_incom":
            v = f["velocity"]
            _index(sample, v.shape[0], "sample")
            frames = v.shape[1]
            index = frame_index(frames)
            if v.ndim != 5 or v.shape[-1] != 2:
                raise ValueError("Expected two velocity components.")
            velocity = v[sample, index, *spatial, :]
            particles = f["particles"][sample, index, *spatial]
            if particles.ndim == 3 and particles.shape[-1] == 1:
                particles = particles[..., 0]
            fields.update(vx=velocity[..., 0], vy=velocity[..., 1], tracer=particles)
            force = f["force"]
            if force.ndim != 4 or force.shape[-1] != 2:
                raise ValueError("Expected a time-independent vector force.")
            forcing = force[sample, *spatial, :]
            fields.update(fx=forcing[..., 0], fy=forcing[..., 1])
            axes = tuple(
                (np.arange(0, n, stride, dtype=np.float64) + 0.5) / n
                for n in v.shape[2:4]
            )
            time = _time(f["t"], index, sample)
        else:
            axes = tuple(f[f"{c}-coordinate"][::stride] for c in coords)
            frames = 1
            time = 0.0
            if family == "darcy":
                coeff = f["nu"]
                _index(sample, coeff.shape[0], "sample")
                index = frame_index(1)
                fields["permeability"] = (
                    coeff[sample, *spatial]
                    if coeff.ndim == d + 1
                    else coeff[sample, 0, *spatial]
                )
            if family != "darcy" or not inputs_only:
                datasets = {"tensor": EQUATIONS[family].fields[0]}
                if family.endswith("_cfd"):
                    datasets = {
                        "density": "density",
                        **{"V" + a: "v" + a for a in coords},
                        "pressure": "pressure",
                    }
                for dataset, channel in datasets.items():
                    block = f[dataset]
                    if block.ndim == d + 2:
                        _index(sample, block.shape[0], "sample")
                        n = block.shape[1]
                        index = frame_index(n)
                        raw = block[sample, index, *spatial]
                    elif block.ndim == d + 1:
                        if family == "darcy":
                            _index(sample, block.shape[0], "sample")
                            n = 1
                            raw = block[sample, *spatial]
                        else:
                            _index(sample, 1, "sample")
                            n = block.shape[0]
                            index = frame_index(n)
                            raw = block[index, *spatial]
                    else:
                        raise ValueError(f"Unknown dimensions for {dataset}.")
                    if fields and family != "darcy" and n != frames:
                        raise ValueError("CFD channels have different frame counts.")
                    frames = n
                    fields[channel] = raw
                if family != "darcy":
                    time = _time(f["t-coordinate"], index)
    grid = tuple(frozen(real(x, "axis")) for x in axes)
    if any(x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0.0) for x in grid):
        raise ValueError("Coordinate axes must have at least two increasing samples.")
    shape = tuple(len(x) for x in grid)
    if any(field.shape != shape for field in fields.values()):
        raise ValueError("Field and coordinate shapes disagree.")
    return Frame(
        family,
        sample,
        index,
        frames,
        time,
        grid,
        MappingProxyType({k: frozen(real(v, k)) for k, v in fields.items()}),
    )


def read_frame(
    source: Source,
    *,
    family: str | None = None,
    sample: int = 0,
    frame: int = 0,
    stride: int = 1,
) -> Frame:
    """Read one selected observation for offline viewing or evaluation.

    Use frame=-1 for the last stored field. Some files have an extra
    timestamp beyond that field. No intermediate fields are read.
    """
    return _read(source, family, sample, frame, stride, inputs_only=False)


def _input_digest(frame: Frame) -> str:
    """Hash the unprojected, canonical input axes and fields in little endian."""
    digest = sha256(
        f"scientific-solvers/input/1/{frame.family}/{frame.sample}/{frame.time}".encode()
    )

    def add(key: str, a: Array) -> None:
        digest.update(f"/{key}/{a.shape}/".encode())
        digest.update(np.ascontiguousarray(a, dtype="<f8"))

    for j, x in enumerate(frame.axes):
        add(str(j), x)
    for name in sorted(frame.fields):
        add(name, frame.fields[name])
    return digest.hexdigest()


def verify_inputs(source: Source, family: str, sample: int, expected: str) -> None:
    """Check the original query before allowing an offline observation."""
    frame = _read(source, family, sample, 0, 1, inputs_only=True)
    if _input_digest(frame) != expected:
        raise ValueError("The file inputs have changed since this simulation.")


def read_inputs(
    source: Source,
    problem: Problem,
    mesh: Mesh,
    *,
    sample: int = 0,
    project: bool = False,
) -> Inputs:
    """Load initial conditions or Darcy coefficients only, never later targets.

    Transient inputs use point interpolation by default. Choose project=True
    for a lumped P1 projection from finer file coordinates. Gas and water
    states are averaged in conserved variables. No method is selected implicitly.
    """
    data, _ = _input_sample(source, problem, mesh, sample, project)
    return data


def measure_transfer(
    source: Source,
    problem: Problem,
    mesh: Mesh,
    *,
    sample: int = 0,
    project: bool = False,
) -> dict[str, object]:
    """Measure file-to-mesh-to-file differences before solving, using inputs only.

    Compare the initial primitive fields and any prescribed force, or the
    cellwise permeability for Darcy. Fields absent in the file are omitted.
    Shared points average the incident traces. No later frame is opened.
    """
    data, frame = _input_sample(source, problem, mesh, sample, project)
    if data.permeability is not None:
        names: tuple[str, ...] = ("permeability",)
        local = np.broadcast_to(
            data.permeability[:, None, None], (*mesh.cells.shape, 1)
        )
    else:
        assert data.state is not None
        values = data.state
        channels = problem.equation.fields[: values.shape[1]]
        if data.force is not None:
            values = np.column_stack((values, data.force))
            channels = (*channels, "fx", "fy")
        names = tuple(k for k in channels if k in frame.fields)
        local = values[:, [channels.index(k) for k in names]][mesh.cells]
    return {
        **data.source_metadata(),
        "archive_grid": [len(x) for x in frame.axes],
        "errors": frame.grid_errors(mesh, local, names),
    }


def _input_sample(
    source: Source, problem: Problem, mesh: Mesh, sample: int, project: bool
) -> tuple[Inputs, Frame]:
    if not isinstance(project, bool) or (project and problem.family == "darcy"):
        raise ValueError("Projection is available only for transient initial fields.")
    if isinstance(source, (str, Path)) and problem.preset is not None:
        filename = Path(source).name
        if filename in PRESETS and filename != problem.preset:
            raise ValueError("File and requested preset differ.")
    frame = _read(source, problem.family, sample, 0, 1, inputs_only=True)
    if frame.time != 0.0:
        raise ValueError("An initial field must start at time zero.")
    frame.check_domain(problem.bounds)
    transfer = (
        "cell_nearest"
        if problem.family == "darcy"
        else "lumped_p1"
        if project
        else "nodal"
    )
    origin = InputOrigin(sample, transfer, _input_digest(frame))
    if problem.family == "darcy":
        data = Inputs(
            permeability=frame.interpolate("permeability", mesh.centers, nearest=True),
            origin=origin,
        )
    else:

        def field(name: str) -> Array:
            if project:
                return frame.fields[name].ravel()
            return frame.interpolate(
                name, mesh.points, periodic=problem.periodic, bounds=problem.bounds
            )

        keys = problem.equation.fields
        force = None
        if problem.family == "ns_incom":
            keys = keys[:-1]
            force = np.column_stack((field("fx"), field("fy")))
        if problem.family == "swe" and "vx" not in frame.fields:
            # The radial dam starts at rest. The archive observes height alone.
            height = field("height")
            state = np.column_stack((height, np.zeros((len(height), 2))))
        else:
            state = np.column_stack([field(k) for k in keys])
        if project:
            check_state(problem, state)
            samples = conserved(problem, state)
            if force is not None:
                samples = np.column_stack((samples, force))
            averaged = project_to_nodes(mesh, frame.axes, samples, problem.periodic)
            if force is not None:
                averaged, force = averaged[:, :-2], averaged[:, -2:]
            state = primitive(problem, averaged)
        data = Inputs(state, force=force, origin=origin)
    data.check(problem, mesh)
    return data, frame
