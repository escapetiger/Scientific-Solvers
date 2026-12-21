"""Offline observations against an independent solve or measurement."""

from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from . import basics
from .catalog import BASIC_EQUATIONS, GATES, PRESETS, participant_method
from .discretizations import series_method
from .fem import quadrature
from .fem.algebra import batches
from .inputs import Inputs, prolong
from .mesh import Array, Indices, Mesh, frozen, indices, split_cells
from .numerical.condensation import element_mesh, element_splits
from .numerical.evolve import Progress
from .pdebench import Frame, Source, read_frame, verify_inputs
from .problems import Problem
from .representation import barycentric, display_levels, subdivide
from .solution import Solution
from .solve import solve


def result_series(result: Solution) -> str:
    """Identify the configured participant separately from its returned field."""
    key = result.diagnostics.get("route_strategy")
    if key is None:
        key = result.method
    elif (
        not isinstance(key, str)
        or key not in GATES
        or result.diagnostics.get("route_method") != result.method
        or result.method not in ("neural", result.diagnostics.get("route_scheme"))
    ):
        raise ValueError("Invalid routing record.")
    label = result.diagnostics.get("participant", key)
    if type(label) is not str or participant_method(label) != key:
        raise ValueError("Invalid participant record.")
    return label


class MatchedFields:
    """Compare native methods on a common partition, retaining all broken traces.

    The caller supplies results from the same query. Recorded file identities
    are checked when present. A custom generated input must be shared by the
    caller. No labels or new solves are used here.
    """

    def __init__(
        self,
        solutions: Sequence[Solution],
        *,
        elements: ArrayLike | None = None,
        names: Sequence[str] | None = None,
    ) -> None:
        self.results = tuple(solutions)
        methods = [r.method for r in self.results]
        keys = [
            (result_series(r), int(r.diagnostics.get("degree", 1)))
            for r in self.results
        ]
        # The fixed P1 control may coincide with a participant on purpose.
        if names is not None and len(names) == len(keys):
            for i, name in enumerate(names):
                if name == "cg_control" and keys[i] == ("cg", 1):
                    keys[i] = ("cg_control", 1)
        if len(set(keys)) != len(self.results) or len(keys) < 2:
            raise ValueError(
                "Compare at least two distinct methods or polynomial degrees."
            )
        configured = [key for key, _ in keys]
        self.names = (
            tuple(names)
            if names is not None
            else tuple(
                f"{method}@{degree}" if configured.count(method) > 1 else method
                for method, degree in keys
            )
        )
        if len(self.names) != len(keys) or len(set(self.names)) != len(keys):
            raise ValueError("Supply one distinct label per result.")
        for label, (method, degree) in zip(self.names, keys, strict=True):
            base, tag = series_method(label)
            if base != method or (tag is not None and tag != degree):
                raise ValueError("Result labels must match each method and degree.")
        common = next(r for r in self.results if r.method != "noem")
        self.fields, self.times, self.mesh = common.fields, common.times, common.mesh
        identity = ("input_sha256", "input_sample", "input_transfer")
        self._splits: tuple[Indices, ...] = ()
        for result in self.results:
            if (
                result.problem != common.problem
                or not np.array_equal(result.times, self.times)
                or any(
                    result.diagnostics.get(k) != common.diagnostics.get(k)
                    for k in identity
                )
            ):
                raise ValueError(
                    "Methods must share the same problem, input and frame times."
                )
            if result.method == "noem":
                ids = (
                    np.arange(len(common.mesh.cells), dtype=np.int64)
                    if elements is None
                    else frozen(indices(elements, len(common.mesh.cells), "element"))
                )
                expected = element_mesh(common.mesh, ids)
                if expected.fingerprint != result.mesh.fingerprint:
                    raise ValueError(
                        "NOEM requires the original coarse cells and selected region."
                    )
                self._splits = element_splits(common.mesh, ids)
                self.mesh = result.mesh
            elif result.mesh.fingerprint != common.mesh.fingerprint:
                raise ValueError("Methods must use the same coarse mesh.")
        if elements is not None and "noem" not in methods:
            raise ValueError("Only NOEM supports a cell selection.")

        self.native = any(r.native is not None for r in self.results)
        self.integration_mesh = self.mesh
        parents = np.arange(len(common.mesh.cells), dtype=np.int64)
        for group in self._splits:
            parents = np.concatenate(
                (
                    np.delete(parents, group),
                    np.repeat(parents[group], self.mesh.dimension + 1),
                )
            )
        self._parents = {
            name: (np.arange(len(s.mesh.cells)) if s.method == "noem" else parents)
            for name, s in zip(self.names, self.results, strict=True)
        }
        degree = _degree(self.results)
        levels = display_levels(self.mesh, degree, 1, 1)
        self.subdivisions = 2**levels
        self.mesh, self._display = subdivide(self.mesh, levels)

    def probe_geometry(self) -> dict[str, object]:
        return {
            name: r.native.probe_geometry(
                r.mesh, self._parents[name] if self._splits else None
            )
            for name, r in zip(self.names, self.results, strict=True)
            if r.native is not None and r.native.polynomial_degree > 1
        }

    def probe_samples(self, field: str, frame: int) -> dict[str, Array]:
        return {
            name: r.native.probe_samples(r.mesh, frame)[..., r.fields.index(field)]
            for name, r in zip(self.names, self.results, strict=True)
            if r.native is not None and r.native.polynomial_degree > 1
        }

    def metrics(
        self,
        field: str,
        frame: int = -1,
        *,
        samples: dict[str, Array] | None = None,
        ranges: dict[str, tuple[float, float]] | None = None,
        analytic: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        """Full-domain L² metrics, independent of display subdivision or zoom.

        Pass a fresh ranges dict to also collect quadrature-site ranges
        for native fields and signed differences against each baseline.
        An optional analytic dict receives the per-method spatial errors
        at this frame when the problem has a closed form.
        """
        names = self.names
        if self.native:
            forms = (
                basics.modes(self.results[0].problem, float(self.times[frame]))
                if analytic is not None
                else ()
            )
            mode = forms[self.fields.index(field)] if forms else None
            values = _native_metrics(
                self.integration_mesh,
                self.results,
                [self._parents[k] for k in names],
                field,
                frame,
                ranges=ranges,
                names=names,
                reference=mode,
            )
            if mode is not None and analytic is not None:
                analytic.update({k: float(values[i, -1]) for i, k in enumerate(names)})
                analytic["reference_l2"] = float(values[-1, -1])
            norms = {k: float(values[i, i]) for i, k in enumerate(names)}
            distances = {
                name: {
                    other: float(values[i, j]) if i != j else 0.0
                    for j, other in enumerate(names)
                }
                for i, name in enumerate(names)
            }
            return norms, distances
        local = self.local(field, frame) if samples is None else samples
        norms = {k: self.norm(v) for k, v in local.items()}
        distances = {k: {k: 0.0} for k in local}
        for a, b in combinations(local, 2):
            distances[a][b] = distances[b][a] = self.norm(local[a] - local[b])
        return norms, distances

    def local(self, field: str, frame: int = -1) -> dict[str, Array]:
        """Return one scalar field per method, indexed by cell and local vertex."""
        if self.native:
            points = self.mesh.points[self.mesh.cells]
            return {
                name: _sample(
                    s, field, frame, self._parents[name][self._display], points
                )
                for name, s in zip(self.names, self.results, strict=True)
            }
        values = {}
        for name, result in zip(self.names, self.results, strict=True):
            v = result.local(field, frame)
            if result.method != "noem":
                for ids in self._splits:
                    # Each centroid inherits the affine mean of its own parent.
                    # Never average the incident traces of distinct DG cells.
                    v = split_cells(v, ids, v[ids].mean(axis=1))
            values[name] = v
        return values

    def norm(self, local: Array) -> float:
        """Spatial L2 norm with exact simplex mass for one P1 scalar field."""
        if local.shape != self.mesh.cells.shape or not np.isfinite(local).all():
            raise ValueError("Expected finite cell traces on the comparison mesh.")
        scale = float(np.max(np.abs(local)))
        if not scale:
            return 0.0
        v = local / scale
        q = self.mesh.dimension + 1
        square = self.mesh.volumes @ (np.sum(v * v, axis=1) + v.sum(axis=1) ** 2)
        return float(scale * np.sqrt(square / (q * (q + 1))))


def _degree(results: Sequence[Solution]) -> int:
    return max(
        1,
        max(
            (s.native.polynomial_degree for s in results if s.native is not None),
            default=1,
        ),
    )


def _sample(
    s: Solution,
    field: str,
    frame: int,
    parents: Indices,
    x: Array,
    *,
    bary: Array | None = None,
) -> Array:
    if s.native is not None:
        return np.asarray(
            s.native.sample(s.mesh, parents, x, frame, bary=bary)[
                ..., s.fields.index(field)
            ]
        )
    local = s.local(field, frame)[parents]
    if bary is not None:
        return np.asarray(local @ bary.T)
    weights = barycentric(s.mesh, parents, x)
    return np.asarray(np.einsum("cqj,cj->cq", weights, local))


def _native_metrics(
    m: Mesh,
    results: Sequence[Solution],
    parents: Sequence[Indices],
    field: str,
    frame: int,
    *,
    ranges: dict[str, tuple[float, float]] | None = None,
    names: Sequence[str] | None = None,
    reference: basics.Mode | None = None,
) -> Array:
    """Diagonal norms and distances on a shared rule with optional overintegration."""
    degree = _degree(results)
    b, w = quadrature(
        m.dimension, 2 * degree if reference is None else 2 * max(degree, 3) + 6
    )
    if names is None:
        names = tuple(s.method for s in results)
    if reference is not None:
        names = (*names, "analytic")
    n = len(names)
    squares = np.zeros((n, n))
    if ranges is not None:
        ranges["fields"] = (np.inf, -np.inf)
        ranges.update({name: (0.0, 0.0) for name in names})
    for ids in batches(len(m.cells), len(b) * (n + m.dimension)):
        x = b @ m.points[m.cells[ids]]
        weights = m.volumes[ids, None] * w
        values = [
            # Basics comparisons use the same parent cells. A NOEM
            # partition instead needs a physical map to each parent.
            _sample(
                s, field, frame, p[ids], x, bary=b if reference is not None else None
            )
            for s, p in zip(results, parents, strict=True)
        ]
        if reference is not None:
            values.append(reference(x))
        for i, v in enumerate(values):
            squares[i, i] += np.sum(weights * v**2)
            if ranges is not None and i < len(results):
                low, high = ranges["fields"]
                ranges["fields"] = (min(low, float(v.min())), max(high, float(v.max())))
            for j in range(i):
                difference = v - values[j]
                squares[i, j] += np.sum(weights * difference**2)
                squares[j, i] = squares[i, j]
                if ranges is not None:
                    peak = float(np.abs(difference).max())
                    # Keep differences against a method independent of
                    # the separate scale used for the analytic error.
                    for k in (names[i],) if i == len(results) else (names[i], names[j]):
                        peak_k = max(peak, ranges[k][1])
                        ranges[k] = (-peak_k, peak_k)
    if not np.all(np.isfinite(squares)):
        raise ValueError("Nonfinite native field norm.")
    return np.asarray(np.sqrt(squares))


def observed_order(
    coarse_h: float,
    fine_h: float,
    coarse_error: float,
    fine_error: float,
    *,
    scale: float = 0.0,
) -> float | None:
    """Empirical error slope on two meshes, using the actual diameter ratio.

    Zero errors, changes below binary64 resolution and nondecreasing mesh
    diameters have no meaningful order. Negative observed orders are retained.
    """
    from math import log

    from ._checks import number, positive

    h0, h1 = positive(coarse_h, "coarse h"), positive(fine_h, "fine h")
    a, b = number(coarse_error, "coarse error"), number(fine_error, "fine error")
    scale = number(scale, "reference norm")
    if min(a, b, scale) < 0.0:
        raise ValueError("Norms must be nonnegative.")
    if min(a, b) <= 256 * np.finfo(float).eps * scale or h1 >= h0:
        return None
    denominator = log(h0) - log(h1)
    if denominator < 1e-12:
        return None
    return (log(a) - log(b)) / denominator


def compare_analytic(
    solution: Solution, *, frame: int = -1
) -> dict[str, dict[str, float | None]] | None:
    """Spatial L² errors on a saved frame, or None without a known analytic solution.

    Integrate the native field against the closed form using an overintegrated
    rule. The comparison never observes a PDEBench label or affects a solve.
    """
    s = solution
    if s.native is None or s.problem.family not in BASIC_EQUATIONS:
        return None
    v = s.native
    modes = basics.modes(s.problem, float(s.times[frame]))
    if not modes:
        return None

    def reference(ids: Indices, b: Array, x: Array) -> Array:
        return np.stack([mode(x) for mode in modes], axis=-1)

    order = 2 * max(v.polynomial_degree, 3) + 6
    return _integrated_errors(s, s.fields, order, reference, frame, frame, 0.0)


def _integrated_errors(
    s: Solution,
    fields: tuple[str, ...],
    order: int,
    reference: Callable[[Indices, Array, Array], Array],
    left: int,
    right: int,
    fraction: float,
) -> dict[str, dict[str, float | None]]:
    """One bounded integration over all components and any two time slices."""
    m, v = s.mesh, s.native
    assert v is not None
    b, w = quadrature(m.dimension, order)
    channels = [s.fields.index(name) for name in fields]
    errors = np.zeros(len(fields))
    norms = np.zeros_like(errors)
    work = len(b) * max(len(s.fields), m.dimension, v.space.local_size)
    for ids in batches(len(m.cells), work):
        x = b @ m.points[m.cells[ids]]
        target = reference(ids, b, x)
        value = v.sample(m, ids, x, left, bary=b)[..., channels]
        if left != right:
            second = v.sample(m, ids, x, right, bary=b)[..., channels]
            value = (1 - fraction) * value + fraction * second
        weights = m.volumes[ids, None, None] * w[None, :, None]
        errors += np.sum(weights * (value - target) ** 2, axis=(0, 1))
        norms += np.sum(weights * target**2, axis=(0, 1))
    if not np.all(np.isfinite([errors, norms])):
        raise ValueError("Nonfinite spatial comparison.")
    return {
        name: {
            "l2": float(error),
            "reference_l2": float(norm),
            "relative_l2": float(error / norm) if norm else None,
        }
        for name, error, norm in zip(
            fields, np.sqrt(errors), np.sqrt(norms), strict=True
        )
    }


def _local(solution: Solution) -> Array:
    v = solution.values
    m = solution.mesh
    if solution.broken:
        return v.reshape(len(v), *m.cells.shape, v.shape[-1])
    return v[:, m.cells, :]


def compare(
    solution: Solution, reference: Solution
) -> dict[str, dict[str, float | None]]:
    """Native space-time L2 errors with trapezoidal saved-time weights."""
    if (
        solution.mesh.fingerprint != reference.mesh.fingerprint
        or solution.fields != reference.fields
        or not np.array_equal(solution.times, reference.times)
    ):
        raise ValueError(
            "Comparison requires matched meshes, observation times and fields."
        )

    if solution.native is not None or reference.native is not None:
        metrics: dict[str, dict[str, float | None]] = {}
        parents = np.arange(len(solution.mesh.cells))
        for name in solution.fields:
            m = np.stack(
                [
                    _native_metrics(
                        solution.mesh,
                        (solution, reference),
                        (parents, parents),
                        name,
                        i,
                    )
                    for i in range(len(solution.times))
                ]
            )
            integrated = (
                m[0]
                if len(m) == 1
                else np.sqrt(np.trapezoid(m * m, x=solution.times, axis=0))
            )
            gap, ref = float(integrated[0, 1]), float(integrated[1, 1])
            metrics[name] = {
                "l2": gap,
                "reference_l2": ref,
                "relative_l2": gap / ref if ref else None,
            }
        return metrics
    return _differences(
        solution.mesh,
        solution.times,
        solution.fields,
        _local(solution),
        _local(reference),
    )


def compare_frame(
    solution: Solution, observed: Frame, *, frame: int | None = -1
) -> dict[str, dict[str, float | None]]:
    """Compare common channels of a saved result to one explicit offline observation.

    Observed samples are interpolated to the solution's physical vertices.
    The caller selects the matching realization. Pass frame=None to interpolate
    the prediction at the observation time. No extrapolation, missing channel
    synthesis or access to any other observations occurs.
    """
    return _snapshot(solution, observed, *_match(solution, observed, frame))


def compare_grid(
    solution: Solution, observed: Frame, *, frame: int | None = -1
) -> dict[str, dict[str, float | None]]:
    """Compare predictions at every stored spatial coordinate of a snapshot.

    RMS values give each file point equal weight. At a DG interface, average
    incident traces. Use frame=None for linear interpolation of saved fields.
    """
    return _snapshot(
        solution, observed, *_match(solution, observed, frame), archive=True
    )


def _match(
    solution: Solution, observed: Frame, frame: int | None
) -> tuple[int, int, float]:
    if solution.diagnostics.get("input_sample", observed.sample) != observed.sample:
        raise ValueError("Select the original input sample.")
    if observed.family != solution.problem.family:
        raise ValueError("Observation and result must match family and time.")
    if frame is None:
        return _bracket(solution.times, observed.time)
    if not np.isclose(solution.times[frame], observed.time, rtol=2e-6, atol=0.0):
        raise ValueError("Observation and result must match family and time.")
    return frame, frame, 0.0


def matches_preset(p: Problem) -> bool:
    """Check that a named setup still has its published physical conditions."""
    if p.preset is None:
        return False
    preset = Problem.from_filename(p.preset)
    return (
        p.boundary == preset.boundary
        and p.bounds == preset.bounds
        and p.parameters == preset.parameters
        and p.profile == preset.profile
    )


def compare_file(
    solution: Solution,
    source: Source,
    *,
    sample: int = 0,
    frame: int = -1,
) -> dict[str, object]:
    """Read exactly one field after solving and compare at its stored time.

    For a time between two saved frames, interpolate the prediction linearly.
    Check recorded input identities against the original sample first.
    Report differences from the observed P1 interpolant on the mesh and RMS at the original file
    coordinates. Never extrapolate in time or infer a sample number.
    """
    if solution.diagnostics.get("input_sample", sample) != sample:
        raise ValueError("Select the original input sample.")
    digest = solution.diagnostics.get("input_sha256")
    observed = read_observation(
        solution.problem, source, sample, frame, None if digest is None else str(digest)
    )
    return measure_observation(solution, observed)


def read_observation(
    p: Problem, source: Source, sample: int, frame: int, digest: str | None
) -> Frame:
    """Verify the query before reading one snapshot shared by the case."""
    if (
        isinstance(source, (Path, str))
        and Path(source).name in PRESETS
        and Path(source).name != p.preset
    ):
        raise ValueError("The file must match the solved preset.")
    if p.preset and not matches_preset(p):
        raise ValueError(
            "The setup changes physical conditions of the published preset."
        )
    if digest is not None:
        verify_inputs(source, p.family, sample, digest)
    return read_frame(source, family=p.family, sample=sample, frame=frame)


def measure_observation(solution: Solution, observed: Frame) -> dict[str, object]:
    """Align a completed participant with a verified frame without another read."""
    if (
        solution.problem.family != observed.family
        or solution.diagnostics.get("input_sample", observed.sample) != observed.sample
    ):
        raise ValueError("Use the original problem and input sample.")
    t = observed.time
    left, right, fraction = _bracket(solution.times, t)
    return {
        "sample": observed.sample,
        "frame": observed.index,
        "time": t,
        "archive_grid": [len(axis) for axis in observed.axes],
        "solution_frames": [left] if left == right else [left, right],
        "interpolation_weight": fraction,
        "errors": _snapshot(solution, observed, left, right, fraction),
        "archive_errors": _snapshot(
            solution, observed, left, right, fraction, archive=True
        ),
    }


def _bracket(times: Array, t: float) -> tuple[int, int, float]:
    near = int(np.argmin(np.abs(times - t)))
    if np.isclose(times[near], t, rtol=2e-6, atol=0.0):
        return near, near, 0.0
    right = int(np.searchsorted(times, t))
    if not 0 < right < len(times):
        raise ValueError("The observation time is outside the saved interval.")
    left = right - 1
    return left, right, float((t - times[left]) / (times[right] - times[left]))


def _snapshot(
    solution: Solution,
    observed: Frame,
    left: int,
    right: int,
    fraction: float,
    *,
    archive: bool = False,
) -> dict[str, dict[str, float | None]]:
    p = solution.problem
    names = tuple(k for k in solution.fields if k in observed.fields)
    if not names:
        raise ValueError("No matching observed fields.")
    m = solution.mesh
    if solution.native is None:
        values = np.stack([solution.local(k, left) for k in names], axis=-1)
        if left != right:
            second = np.stack([solution.local(k, right) for k in names], axis=-1)
            values = (1 - fraction) * values + fraction * second
    if archive:
        if solution.native is not None:
            observed.check_domain(m.bounds)
            channels = [solution.fields.index(k) for k in names]
            sampled = solution.on_grid(observed.axes, frame=left)[..., channels]
            if left != right:
                other = solution.on_grid(observed.axes, frame=right)[..., channels]
                sampled = (1 - fraction) * sampled + fraction * other
            return observed.sample_errors(sampled, names)
        return observed.grid_errors(m, values, names)
    measured = np.column_stack(
        [
            observed.interpolate(k, m.points, periodic=p.periodic, bounds=p.bounds)
            for k in names
        ]
    )
    if solution.native is not None:

        def reference(ids: Indices, b: Array, x: Array) -> Array:
            return np.asarray(b @ measured[m.cells[ids]])

        return _integrated_errors(
            solution, names, 2 * _degree([solution]), reference, left, right, fraction
        )
    return _differences(
        m, np.array([observed.time]), names, values[None], measured[m.cells][None]
    )


def _differences(
    mesh: Mesh, times: Array, fields: tuple[str, ...], values: Array, ref: Array
) -> dict[str, dict[str, float | None]]:
    def norm(v: Array) -> Array:
        q = mesh.dimension + 1
        spatial = np.sum(v * v, axis=2) + np.sum(v, axis=2) ** 2
        square = np.einsum("tcf,c->tf", spatial, mesh.volumes) / (q * (q + 1))
        integral = (
            square[0] if len(square) == 1 else np.trapezoid(square, x=times, axis=0)
        )
        result: Array = np.sqrt(integral)
        return result

    error = norm(values - ref)
    scales = norm(ref)
    return {
        k: {
            "l2": float(e),
            "reference_l2": float(s),
            "relative_l2": float(e / s) if s else None,
        }
        for k, e, s in zip(fields, error, scales, strict=True)
    }


def cg_control(
    result: Solution,
    data: Inputs,
    *,
    coarse: Mesh | None = None,
    elements: Indices | None = None,
    dt: float | None = None,
    max_steps: int = 50_000,
    progress: Progress | None = None,
) -> Solution:
    """Re-solve on exactly the evaluation mesh. No control influences prediction."""
    query = data
    if result.method == "noem":
        if (
            coarse is None
            or elements is None
            or element_mesh(coarse, elements).fingerprint != result.mesh.fingerprint
        ):
            raise ValueError(
                "Supply the same coarse mesh and selected cells for the NOEM control."
            )
        query = prolong(data, coarse, elements)
    return solve(
        result.problem,
        result.mesh,
        method="cg",
        inputs=query,
        dt=dt,
        max_steps=max_steps,
        progress=progress,
        frames=len(result.times),
    )
