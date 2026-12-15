"""Optional CPU float64 spectral neural operators on the Stage 1 input spaces.

Only physical input coefficients, space and time enter prediction. Networks
learn a shared modal response. No reference evaluator or dataset reader runs.
"""

import io
import math
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from scientific_solvers import dataset as ds

VERSION = "spectral-response-v1"


def network(family: str) -> nn.Sequential:
    """Create one scalar or two-channel response with CPU binary64 weights."""
    if family not in ds.BENCHMARKS:
        raise ValueError("Unsupported spectral family")

    def linear(m: int, n: int) -> nn.Linear:
        return nn.Linear(m, n, dtype=torch.float64, device="cpu")

    model = nn.Sequential(
        linear(1, 32),
        nn.Tanh(),
        linear(32, 32),
        nn.Tanh(),
        linear(32, 2 if family == "transport" else 1),
    )
    setattr(model, "family", family)
    return model


def _tensor(values: object) -> Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def features(
    family: str, inputs: list[dict[str, float]], times: list[float]
) -> tuple[Tensor, Tensor, Tensor]:
    """Build response arguments, input modes and offsets for [batch,time,mode]."""
    if not inputs or family not in ds.BENCHMARKS:
        raise ValueError("Expected physical inputs for a supported family")
    for p in inputs:
        ds.parameters({"benchmark": family, "parameters": p})
        if (
            p["L"] <= 0
            or p["A"] <= 0
            or (p["c"] == 0 if family == "transport" else p["kappa"] <= 0)
        ):
            raise ValueError("Invalid physical parameters")
    if family == "poisson":
        if times:
            raise ValueError("Poisson has no time coordinate")
    elif (
        not times
        or any(not 0 <= ds.number(t) <= 0.25 for t in times)
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        raise ValueError("Expected increasing physical times in [0,0.25]")

    def channel(key: str) -> Tensor:
        return _tensor([p[key] for p in inputs])[:, None, None]

    t = _tensor(times or [0.0])[None, :, None]
    length = channel("L")
    a = channel("A")
    initial = [a, a * channel("beta")]
    if family == "transport":
        m = _tensor([1, 2, 3])
        argument = m * channel("c") * t / length
        angle = math.tau * m * channel("phase")
        amplitudes = torch.cat([*initial, channel("gamma")], dim=-1)
        modes = torch.cat([amplitudes * angle.cos(), -amplitudes * angle.sin()], dim=-1)
        return argument, modes, torch.zeros_like(a)

    lam = math.pi**2 * (1 + (_tensor([1, 2]) / length).square())
    modes = torch.cat(initial, dim=-1)
    frequency = lam * channel("kappa")
    if family == "poisson":
        return torch.log(frequency / 20), modes * lam / 20, channel("b")
    return frequency * t, modes, channel("b")


def coefficients(
    family: str, model: nn.Sequential, data: tuple[Tensor, Tensor, Tensor]
) -> Tensor:
    """Learn a real or complex multiplier, preserving the initial trace."""
    if getattr(model, "family", None) != family:
        raise ValueError("Spectral model family mismatch")
    z, modes, _ = data
    response = cast(Tensor, model(z[..., None]))
    if family == "poisson":
        return modes * response[..., 0]
    real = 1 + z * response[..., 0]
    if family == "heat":
        return modes * real
    if family != "transport":
        raise ValueError("Unsupported spectral family")
    imag = z * response[..., 1]
    sine, cosine = modes.chunk(2, dim=-1)
    return torch.cat([real * sine - imag * cosine, imag * sine + real * cosine], dim=-1)


def basis(family: str, length: float, grid: Tensor) -> Tensor:
    """Use physical P1 vertices [Q,2] or increasing P0 edges [Q+1]."""
    if (
        grid.dtype != torch.float64
        or grid.device.type != "cpu"
        or not bool(grid.isfinite().all())
        or ds.number(length) <= 0
    ):
        raise ValueError("Finite CPU float64 grid and positive length required")
    if family == "transport":
        if (
            grid.ndim != 1
            or grid.numel() < 3
            or grid[0] != 0
            or grid[-1] != length
            or not bool((grid.diff() > 0).all())
        ):
            raise ValueError("Expected strictly increasing physical edges on [0,L]")
        m = _tensor([1, 2, 3])
        angle = math.pi * (grid[1:] + grid[:-1])[:, None] * m / length
        factor = torch.sinc(grid.diff()[:, None] * m / length)
        return torch.cat([factor * angle.sin(), factor * angle.cos()], dim=-1)
    if (
        family not in ("poisson", "heat")
        or grid.ndim != 2
        or grid.shape[1] != 2
        or not grid.shape[0]
    ):
        raise ValueError("Expected physical P1 points")
    xy = grid / _tensor([length, 1.0])
    if bool(((xy < -2e-14) | (xy > 1 + 2e-14)).any()):
        raise ValueError("Points outside physical rectangle")
    edge = ((xy.abs() <= 2e-14) | ((xy - 1).abs() <= 2e-14)).any(dim=-1, keepdim=True)
    sine = (math.pi * xy[:, 0:1] * _tensor([1, 2])).sin() * (math.pi * xy[:, 1:2]).sin()
    return torch.where(edge, torch.zeros_like(sine), sine)


def predict(
    family: str,
    model: nn.Sequential,
    p: dict[str, float],
    grid: Tensor,
    times: list[float],
) -> Tensor:
    """Return owned detached physical values [Q] or [T,Q] on the caller's grid."""
    with torch.no_grad():
        data = features(family, [p], times)
        values = (
            coefficients(family, model, data) @ basis(family, p["L"], grid).T + data[2]
        )
        if not bool(values.isfinite().all()):
            raise ArithmeticError("Non-finite spectral prediction")
        return (values[0, 0] if family == "poisson" else values[0]).clone()


def load_model(
    path: Path, sha256: str, family: str, dataset_sha256: str
) -> tuple[nn.Sequential, ds.Record]:
    """Restore a trusted CPU checkpoint without mutating the caller's RNG."""
    raw = path.read_bytes()
    if ds.digest(raw) != sha256:
        raise ValueError("Model hash mismatch")
    state = ds.obj(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    if (
        state["version"] != VERSION
        or state["family"] != family
        or state["dataset_sha256"] != dataset_sha256
        or state["dtype"] != "float64"
        or state["device"] != "cpu"
    ):
        raise ValueError("Incompatible checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = network(family)
    weights = state["weights"]
    if not isinstance(weights, dict) or any(
        not isinstance(w, Tensor)
        or w.dtype != torch.float64
        or not bool(w.isfinite().all())
        for w in weights.values()
    ):
        raise ValueError("Invalid model weights")
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, state
