"""Mesh-native field operators. NumPy inference on real CPU fields."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit, ndtr

from .._checks import count
from .._codec import encode
from ..inputs import Inputs
from ..mesh import Array, Mesh, frozen, real
from ..problems import Problem
from ..solution import Solution
from .architecture import Architecture, Block, channels, harmonics, neighborhood


def signature(p: Problem) -> str:
    """Fixed physics and horizon, independent of realization and query mesh."""
    params = p.to_dict()
    del params["seed"], params["preset"]
    return sha256(
        json.dumps(params, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _encode(p: Problem, values: Array) -> Array:
    encoded = values.copy()
    if p.family.endswith("_cfd"):
        encoded[..., [0, -1]] = np.log(values[..., [0, -1]])
    if p.family == "swe":
        encoded[..., 0] = np.log(values[..., 0])
    if p.family == "diff_sorp":
        encoded = np.sqrt(np.maximum(values, 0.0))
    if p.family == "1d_reacdiff":
        encoded = np.arcsin(np.sqrt(np.clip(values, 0.0, 1.0)))
    return encoded


def _decode(p: Problem, values: Array) -> Array:
    physical = values.copy()
    if p.family.endswith("_cfd"):
        physical[..., [0, -1]] = np.exp(values[..., [0, -1]])
    if p.family == "swe":
        physical[..., 0] = np.exp(values[..., 0])
    if p.family == "diff_sorp":
        physical = values**2
    if p.family == "1d_reacdiff":
        physical = np.sin(values) ** 2
    return physical


def _quadrature(mesh: Mesh) -> Array:
    w = np.bincount(
        mesh.cells.ravel(), weights=np.repeat(mesh.volumes, mesh.dimension + 1)
    )
    normalized: Array = w / w.sum()
    return normalized


def _conserve(p: Problem, mesh: Mesh, values: Array) -> None:
    """Match the conserved spatial means using only the supplied initial state.

    Constant velocity shifts impose momentum. A common positive scaling of
    thermal and fluctuating kinetic energies preserves pressure positivity.
    No spatial or temporal PDE is solved during prediction.
    """
    if p.boundary != "periodic" and not (p.family == "swe" and p.boundary == "wall"):
        return
    w = _quadrature(mesh)
    if p.family in ("advection", "burgers"):
        means = values[:, :, 0] @ w
        values[1:, :, 0] += (means[0] - means[1:])[:, None]
        return
    gas = p.family.endswith("_cfd")
    if not gas and p.family != "swe":
        return
    density = values[:, :, 0]
    mass = density @ w
    if np.min(density) <= 0.0:
        raise ArithmeticError("Nonpositive predicted density or water depth.")
    density[1:] *= (mass[0] / mass[1:])[:, None]
    if p.boundary == "wall":
        return
    velocity = values[:, :, 1 : mesh.dimension + 1]
    weight = density * w
    bulk = np.einsum("tv,tvc->tc", weight, velocity) / mass[0]
    fluctuating = velocity - bulk[:, None, :]
    if gas:
        pressure = values[:, :, -1]
        if np.min(pressure) <= 0.0:
            raise ArithmeticError("Nonpositive predicted gas pressure.")
        kinetic = 0.5 * np.einsum("tv,tvc,tvc->t", weight, fluctuating, fluctuating)
        internal = (pressure @ w) / (p.parameters["gamma"] - 1.0)
        total = kinetic + internal
        scale = total[0] / total[1:]
        pressure[1:] *= scale[:, None]
        fluctuating[1:] *= np.sqrt(scale)[:, None, None]
    velocity[1:] = fluctuating[1:] + bulk[0]


def _units(p: Problem, mesh: Mesh, data: Inputs) -> Array:
    """Physical scales known before inference, also used to encode targets."""
    if not p.family.endswith("_cfd"):
        return np.ones(len(p.equation.fields))
    assert data.state is not None
    weights = _quadrature(mesh)
    density, pressure = weights @ data.state[:, [0, -1]]
    sound = np.sqrt(p.parameters["gamma"] * pressure / density)
    scales = np.full(mesh.dimension + 2, sound, dtype=np.float64)
    scales[0], scales[-1] = density, pressure
    return scales


def _features(p: Problem, mesh: Mesh, data: Inputs) -> Array:
    coords = np.asarray(p.bounds)
    x = (mesh.points - coords[:, 0]) / (coords[:, 1] - coords[:, 0])
    extra = [
        2.0 * x[:, i, None] - 1.0 for i in range(mesh.dimension) if i not in p.periodic
    ]
    if data.permeability is not None:
        w = np.repeat(mesh.volumes, mesh.dimension + 1)
        ids = mesh.cells.ravel()
        material = np.repeat(np.log(data.permeability), mesh.dimension + 1)
        coeff = np.bincount(ids, weights=w * material) / np.bincount(ids, weights=w)
        return np.column_stack((coeff, *extra))
    assert data.state is not None
    if data.force is not None:
        extra.append(data.force)
    if p.family.endswith("_cfd"):
        units = _units(p, mesh, data)
        # Keep the acoustic time scale. Common changes of the density and
        # pressure units leave the kinematic equations invariant.
        extra.append(np.full((len(mesh.points), 1), np.log(units[1])))
        return np.column_stack((_encode(p, data.state / units), *extra))
    return np.column_stack((_encode(p, data.state), *extra))


def _basis(p: Problem, mesh: Mesh, frequencies: Array) -> tuple[Array, Array]:
    """Real Fourier synthesis and quadrature-weighted analysis on physical nodes."""
    if len(mesh.points) * len(frequencies) > 2**23:
        raise ValueError("Reduce the mesh or Fourier modes for the direct transform.")
    bounds = np.asarray(p.bounds)
    unit = (mesh.points - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    # Extend nonperiodic directions into a larger latent box so opposite
    # walls remain distinguishable. Periodic traces use integer harmonics.
    dilation = np.array(
        [1.0 if i in p.periodic else 0.75 for i in range(mesh.dimension)]
    )
    angles = 2.0 * np.pi * ((unit * dilation) @ frequencies.T)
    basis = np.stack((np.cos(angles), np.sin(angles)), axis=2)
    basis[:, 1:] *= np.sqrt(2.0)
    basis = basis.reshape(len(unit), -1)
    return basis, basis.T * _quadrature(mesh)


def _analysis(basis: Array, quadrature: Array, gram: Array, dimension: int) -> Array:
    """Match the training grid's discrete Fourier moments on another mesh.

    Let G = P B on the query grid. For each feature vector, estimate a
    regularized spectral fit (G + rI)^-1 P h. Correct its change of moments
    by (G_train - G). The correction vanishes on the original quadrature.
    The ridge keeps unresolved, conjugate and zero sine modes bounded.
    """
    query = quadrature @ basis
    delta = gram - query
    if np.max(np.abs(delta)) <= 1e-13:
        return quadrature
    ridge = 0.1 if dimension == 1 else 0.25
    adjust = np.linalg.solve((query + ridge * np.eye(len(query))).T, delta.T).T
    corrected: Array = quadrature + adjust @ quadrature
    return corrected


_ARRAYS = (
    "frequencies",
    "gram",
    "center",
    "scale",
    "mean",
    "deviation",
    "lift",
    "lift_bias",
    "local",
    "spectrum",
    "bias",
    "head",
    "head_bias",
)
_SCHEMA = "scientific-solvers/fourier/2"
_COMPOSED = "scientific-solvers/operator/3"
_WEIGHTS = _ARRAYS[6:]


def _activate(name: str, x: Array) -> Array:
    if name == "silu":
        return np.asarray(x * expit(x), dtype=np.float64)
    if name == "gelu":
        return np.asarray(x * ndtr(x), dtype=np.float64)
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    return x


@dataclass(frozen=True, slots=True, eq=False)
class FieldNetwork:
    """A fixed-physics neural operator with a simultaneous time readout."""

    problem: Problem
    samples: int
    frequencies: Array
    gram: Array
    center: Array
    scale: Array
    mean: Array
    deviation: Array
    lift: Array
    lift_bias: Array
    local: Array
    spectrum: Array
    bias: Array
    head: Array
    head_bias: Array
    architecture: Architecture | None = None
    extras: Mapping[str, Array] = field(default_factory=dict)
    fingerprint: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        count(self.samples, "training pairs", 2)
        p = self.problem
        for key in _ARRAYS:
            object.__setattr__(self, key, frozen(real(getattr(self, key), key)))
        c = len(p.equation.fields)
        nx = channels(p)
        extras = {k: frozen(real(v, k)) for k, v in self.extras.items()}
        object.__setattr__(self, "extras", MappingProxyType(extras))
        width = self.lift_bias.size
        if self.local.ndim != 3 or self.frequencies.ndim != 2 or self.mean.ndim != 2:
            raise ValueError("Invalid spectral network rank.")
        modes = len(self.frequencies)
        layers = len(self.local)
        ticks = len(self.mean)
        spectra = layers
        spec = self.architecture
        if spec is not None:
            spectra = spec.layers("fourier")
            expected = spec.shapes(p, ticks)
            if (
                extras.keys() != expected.keys() - set(_WEIGHTS)
                or {k: v.shape for k, v in self.weights.items()} != expected
                or not np.array_equal(
                    self.frequencies, harmonics(len(p.bounds), spec.radius)
                )
            ):
                raise ValueError("Parameters differ from the operator architecture.")
        elif extras:
            raise ValueError("Extra tensors require an architecture.")
        if not (
            width
            and layers
            and modes
            and ticks
            and self.lift_bias.shape == (width,)
            and self.frequencies.shape == (modes, len(p.bounds))
            and self.gram.shape == (2 * modes, 2 * modes)
            and np.allclose(self.gram, self.gram.T, atol=1.0e-12, rtol=0.0)
            and np.isclose(self.gram[0, 0], 1.0)
            and np.all(self.frequencies[0] == 0.0)
            and np.all(self.frequencies == np.rint(self.frequencies))
            and self.center.shape == self.scale.shape == (nx,)
            and np.all(self.scale > 0.0)
            and self.mean.shape == self.deviation.shape == (ticks, c)
            and np.all(self.deviation > 0.0)
            and (p.end > 0 or ticks == 1)
            and self.lift.shape == (nx, width)
            and self.local.shape == (layers, width, width)
            and self.spectrum.shape == (spectra, 2, modes, width, width)
            and self.bias.shape == (layers, width)
            and self.head.shape == (width, ticks * c)
            and self.head_bias.shape == (ticks * c,)
        ):
            raise ValueError("Inconsistent neural-operator dimensions.")
        # The detached read-only buffers and frozen architecture never change.
        object.__setattr__(self, "fingerprint", self._fingerprint())

    @classmethod
    def from_weights(
        cls,
        problem: Problem,
        samples: int,
        frequencies: Array,
        gram: Array,
        center: Array,
        scale: Array,
        mean: Array,
        deviation: Array,
        weights: Mapping[str, Array],
        architecture: Architecture | None = None,
    ) -> "FieldNetwork":
        return cls(
            problem,
            samples,
            frequencies,
            gram,
            center,
            scale,
            mean,
            deviation,
            weights["lift"],
            weights["lift_bias"],
            weights["local"],
            weights["spectrum"],
            weights["bias"],
            weights["head"],
            weights["head_bias"],
            architecture,
            {k: v for k, v in weights.items() if k not in _WEIGHTS},
        )

    @property
    def blueprint(self) -> Architecture:
        if self.architecture is not None:
            return self.architecture
        return Architecture(
            blocks=(Block(),) * len(self.local),
            width=len(self.lift_bias),
            radius=int(np.max(np.abs(self.frequencies))),
        )

    @property
    def weights(self) -> dict[str, Array]:
        return {**{k: getattr(self, k) for k in _WEIGHTS}, **self.extras}

    def _fingerprint(self) -> str:
        schema = _COMPOSED if self.architecture else _SCHEMA
        h = sha256((schema + signature(self.problem) + str(self.samples)).encode())
        if self.architecture:
            h.update(encode(self.architecture.to_dict()))
        for key in (*_ARRAYS, *sorted(self.extras)):
            if key in self.extras:
                h.update(key.encode())
            field = self.extras[key] if key in self.extras else getattr(self, key)
            h.update(str(field.shape).encode())
            h.update(field.astype("<f8", copy=False).tobytes())
        return h.hexdigest()

    def save(self, path: Path | str) -> None:
        meta = {
            "schema": _COMPOSED if self.architecture else _SCHEMA,
            **(
                {"architecture": self.architecture.to_dict()}
                if self.architecture
                else {}
            ),
            "problem": self.problem.to_dict(),
            "samples": self.samples,
            "fingerprint": self.fingerprint,
        }
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                metadata=json.dumps(meta, allow_nan=False),
                **{**{k: getattr(self, k) for k in _ARRAYS}, **self.extras},
            )

    @classmethod
    def load(cls, path: str | Path, *, expected: str | None = None) -> FieldNetwork:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            problem = Problem(**meta["problem"])
            architecture = None
            extras: set[str] = set()
            if meta.get("schema") == _COMPOSED:
                architecture = Architecture.from_dict(meta["architecture"])
                extras = architecture.shapes(problem, 1).keys() - set(_WEIGHTS)
            elif meta.get("schema") != _SCHEMA:
                raise ValueError("Unknown neural-operator format.")
            if sorted(data.files) != sorted(("metadata", *_ARRAYS, *extras)):
                raise ValueError("Unknown or missing neural-operator tensors.")
            model = cls(
                problem,
                meta["samples"],
                **{k: data[k] for k in _ARRAYS},
                architecture=architecture,
                extras={k: data[k] for k in extras},
            )
            if model.fingerprint != meta["fingerprint"] or (
                expected is not None and model.fingerprint != expected
            ):
                raise ValueError("Neural-operator fingerprint mismatch.")
            return model

    def input_rms(self, mesh: Mesh, inputs: Inputs) -> float:
        """Spatial RMS of standardized input features using training statistics.

        Include the encoded physical fields, force and geometry channels used by
        the operator. No prediction, reference field or test label is accessed.
        """
        if mesh.bounds != self.problem.bounds:
            raise ValueError(
                "Use the operator's physical domain for input diagnostics."
            )
        inputs.check(self.problem, mesh)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x = (_features(self.problem, mesh, inputs) - self.center) / self.scale
            return float(np.sqrt(_quadrature(mesh) @ (x * x).mean(axis=1)))

    def on_mesh(self, mesh: Mesh) -> "_MeshPredictor":
        """Reuse geometry across queries. No inputs, labels or hidden global cache."""
        if mesh.bounds != self.problem.bounds:
            raise ValueError("Mesh and operator bounds differ.")
        basis, quadrature = _basis(self.problem, mesh, self.frequencies)
        projection = _analysis(basis, quadrature, self.gram, mesh.dimension)
        graph = (
            neighborhood(mesh, self.problem.periodic)
            if "message" in self.extras
            else None
        )
        basis.setflags(write=False)
        projection.setflags(write=False)
        return _MeshPredictor(self, mesh, basis, projection, graph)

    def predict(
        self,
        problem: Problem,
        mesh: Mesh,
        inputs: Inputs,
        *,
        frames: int,
        progress: Callable[[str, float, int], None],
    ) -> Solution:
        return self.on_mesh(mesh).predict(
            problem, mesh, inputs, frames=frames, progress=progress
        )


@dataclass(frozen=True, slots=True, eq=False)
class _MeshPredictor:
    """CPU projections and sparse messages for one particular model and mesh."""

    model: FieldNetwork
    mesh: Mesh
    _basis: Array
    _projection: Array
    _graph: csr_matrix | None

    def _forward(
        self, data: Inputs, progress: Callable[[str, float, int], None]
    ) -> Array:
        model, mesh = self.model, self.mesh
        basis, projection, graph = self._basis, self._projection, self._graph
        x = (_features(model.problem, mesh, data) - model.center) / model.scale
        h = x @ model.lift + model.lift_bias
        blocks = (
            model.architecture.blocks
            if model.architecture
            else (Block(),) * len(model.local)
        )
        f = g = b = 0
        for j, block in enumerate(blocks):
            label = "Spectral" if block.kind == "fourier" else block.kind.title()
            progress(f"{label} layer", 0.05 + 0.8 * j / len(blocks), 0)
            change = h @ model.local[j] + model.bias[j]
            if block.kind == "fourier":
                real_part, imag_part = model.spectrum[f]
                coeff = (projection @ h).reshape(len(model.frequencies), 2, -1)
                rc = np.einsum("mci,mij->mcj", coeff, real_part)
                ic = np.einsum("mci,mij->mcj", coeff, imag_part)
                filtered = rc + ic[:, ::-1] * np.array([1.0, -1.0])[None, :, None]
                change += basis @ filtered.reshape(len(projection), -1)
                f += 1
            elif block.kind == "graph":
                assert graph is not None
                change += (graph @ h).reshape(len(h), -1) @ model.extras["message"][g]
                g += 1
            elif block.kind == "branch":
                e = model.extras
                branch = np.tanh(
                    (projection @ h).ravel() @ e["branch"][b] + e["branch_bias"][b]
                )
                trunk = np.tanh(basis @ e["trunk"][b] + e["trunk_bias"][b])
                change += (branch * trunk) @ e["mix"][b]
                b += 1
            h = block.skip * h + _activate(block.activation, change)
        output = (h @ model.head + model.head_bias).reshape(len(h), *model.mean.shape)
        result: Array = output * model.deviation + model.mean
        return result

    def predict(
        self,
        problem: Problem,
        mesh: Mesh,
        inputs: Inputs,
        *,
        frames: int,
        progress: Callable[[str, float, int], None],
    ) -> Solution:
        if mesh.fingerprint != self.mesh.fingerprint:
            raise ValueError(
                "Use the original mesh or prepare the model on the new mesh."
            )
        p = problem
        if signature(p) != signature(self.model.problem):
            raise ValueError(
                "Model physics or horizon differs. Train a matching operator."
            )
        inputs.check(p, mesh)
        with np.errstate(over="raise", invalid="raise"):
            units = _units(p, mesh, inputs)
            field = self._forward(inputs, progress).transpose(1, 0, 2)
            if inputs.state is not None:
                initial = inputs.state
                if p.family == "ns_incom":
                    initial = np.column_stack((initial, np.zeros(len(initial))))
                field = np.concatenate(
                    (_encode(p, initial / units)[None, :, :], field), axis=0
                )
            progress("Reconstructing", 0.88, 0)
            t = np.linspace(0, len(field) - 1, frames)
            alpha = (t - np.floor(t))[:, None, None]
            values = (
                _decode(
                    p,
                    (1 - alpha) * field[np.floor(t).astype(int)]
                    + alpha * field[np.ceil(t).astype(int)],
                )
                * units
            )
        if inputs.state is not None:
            values[0, :, : inputs.state.shape[1]] = inputs.state
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _conserve(p, mesh, values)
        if p.family == "darcy":
            values[:, mesh.boundary_nodes, :] = p.parameters["boundary_value"]
        elif p.family == "ns_incom":
            if p.boundary == "no_slip":
                values[:, mesh.boundary_nodes, :2] = 0.0
            values[:, :, 3] -= values[:, :, 3].mean(axis=1, keepdims=True)
        elif p.family == "diff_sorp":
            values[:, mesh.points[:, 0] == p.bounds[0][0], 0] = p.parameters["inlet"]
        progress("Collecting", 1.0, 0)
        return Solution(
            p,
            mesh,
            "neural",
            np.linspace(0, p.end, frames),
            values,
            {
                **inputs.source_metadata(),
                "operator": self.model.fingerprint,
                "samples": self.model.samples,
                "training_frames": len(field),
                "modes": len(self.model.frequencies),
                "layers": len(self.model.local),
                "spatial_dofs": len(mesh.points),
                "steps": 0,
                "cells": len(mesh.cells),
            },
        )
