"""Hard-trace network for a fixed family of perforated plate elements."""

from dataclasses import dataclass
from math import tanh
from typing import Any

from .._checks import Row, count, number, row
from .._codec import decode, encode, mapping, sequence, verified
from ..elements import LAYERS, RAYS, RingSamples


@dataclass(frozen=True, slots=True)
class RingNetwork:
    """A linear trace branch and nonlinear radial trunk with shared weights.

    Each readout row maps the centered sensor values to all angular channels
    for one radial feature. P1 basis functions interpolate the channels on
    triangles. The model stores no mesh matrix or local training examples.
    """

    slopes: Row
    centers: Row
    readout: bytes

    def __post_init__(self) -> None:
        import numpy as np

        width = len(self.slopes)
        if (
            not 4 <= width < LAYERS
            or type(self.readout) is not bytes
            or len(self.readout) != 8 * (width + 1) * RAYS * RAYS
            or not np.isfinite(np.frombuffer(self.readout, dtype="<f8")).all()
        ):
            raise ValueError("Invalid ring feature count.")
        row(self.slopes, width, "ring slopes")
        row(self.centers, width, "ring centers")

    def __call__(self, depth: float) -> tuple[Row, ...]:
        """Trace sensitivities on a ring from outside (0) to insulated wall (1)."""
        import numpy as np

        t = number(depth, "radial position")
        if not 0 <= t <= 1:
            raise ValueError("Stay within the square-to-circle ring.")
        h = (1.0,) + tuple(
            tanh(w * (t - c)) for w, c in zip(self.slopes, self.centers, strict=True)
        )
        weights: Any = np.frombuffer(self.readout, dtype="<f8").reshape(len(h), -1)
        response = (np.array(h) @ weights).reshape(RAYS, RAYS)
        # Exactly lift the given sensor values at t=0. Constant fields remain
        # constant at any depth because the correction sees centered inputs.
        result = np.eye(RAYS) + t * (response - response.mean(axis=1, keepdims=True))
        return tuple(map(tuple, result.tolist()))

    def to_bytes(self) -> bytes:
        return (
            encode(
                dict(
                    format="noem-ring-1",
                    slopes=self.slopes,
                    centers=self.centers,
                )
            )
            + self.readout
        )

    @classmethod
    def from_bytes(cls, data: bytes, *, sha256: str) -> "RingNetwork":
        if type(data) is not bytes or len(data) > 1024 * 1024:
            raise ValueError("Invalid ring model size.")
        header, sep, weights = verified(data, sha256).partition(b"\n")
        if not sep or len(header) > 4096:
            raise ValueError("Invalid ring header.")
        obj = mapping(decode(header + sep), "format", "slopes", "centers")
        if obj["format"] != "noem-ring-1":
            raise ValueError("Unsupported ring operator.")
        return cls(
            tuple(sequence(obj["slopes"])),
            tuple(sequence(obj["centers"])),
            weights,
        )


def fit_ring(data: RingSamples, *, seed: int, width: int = 18) -> RingNetwork:
    """Train a nonlinear radial basis readout on random local trace problems.

    Fit all layers jointly using fewer features than observed rings. Each
    feature contributes to each ray. No global plate solution enters fitting.
    """
    import numpy as np

    if not isinstance(data, RingSamples) or count(width, "width", 4) >= LAYERS:
        raise ValueError("Provide ring observations and a valid hidden width.")
    rng = np.random.default_rng(count(seed, "seed", 0))
    slopes = rng.uniform(2.5, 6.0, width)
    centers = np.linspace(-0.08, 1.08, width) + rng.uniform(
        -0.25 / width, 0.25 / width, width
    )
    t = np.arange(1, LAYERS + 1) / LAYERS
    trunk = t[:, None] * np.column_stack(
        (np.ones(LAYERS), np.tanh((t[:, None] - centers) * slopes))
    )
    g = np.array(data.inputs)
    u = np.array(data.values).reshape(len(g), LAYERS, RAYS)
    delta = (u - g[:, None, :]).reshape(len(g), -1)
    response, _, rank, _ = np.linalg.lstsq(g, delta, rcond=1e-12)
    if rank != RAYS:
        raise ValueError("Independent boundary traces are required.")
    targets = response.T.reshape(LAYERS, -1)
    readout = np.linalg.lstsq(trunk, targets, rcond=1e-11)[0]
    return RingNetwork(
        tuple(slopes.tolist()),
        tuple(centers.tolist()),
        readout.astype("<f8").tobytes(),
    )
