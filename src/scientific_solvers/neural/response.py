"""Learned scalar and complex multipliers for linear constant-coefficient PDEs.

A shared tanh network sees one dimensionless frequency at a time. Scaling
and composition keep its input in a compact interval at any spatial order.
Only the readout is fitted. All arrays are real NumPy CPU float64, including
the two channels of a complex gain. No caller buffer is retained or changed.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .._checks import count
from .._codec import decode, digest, encode, mapping, verified
from ..mesh import Array, frozen, real

_SCHEMA = "scientific-solvers/spectral-response/1"
_FAMILIES = ("poisson", "heat", "transport")
_WIDTH = 64
_BATCH = 32_768


def _channels(family: str) -> int:
    if type(family) is not str or family not in _FAMILIES:
        raise ValueError("Choose poisson, heat or transport.")
    return 2 if family == "transport" else 1


def _hidden(x: Array, slopes: Array, centers: Array) -> Array:
    layer = np.tanh((x[:, None] - centers) * slopes)
    return np.column_stack((np.ones(len(x)), layer))


def _frequency(z: Array) -> tuple[Array, Array]:
    """Factor a positive frequency as scale times (1+x) with 0 <= x < 1."""
    if np.any(z <= 0):
        raise ValueError("Poisson frequencies must be positive.")
    fraction, exponent = np.frexp(z)
    return 2 * fraction - 1, np.ldexp(np.ones_like(z), exponent - 1)


@dataclass(frozen=True, slots=True, eq=False)
class SpectralResponse:
    """A fitted multiplier. Poisson uses kappa*lambda, heat uses kappa*lambda*t.

    Transport uses signed cycles m*c*t/L. The channels are the real and
    imaginary parts acting on the positive-frequency NumPy FFT coefficient.
    """

    family: str
    slopes: Array
    centers: Array
    readout: Array

    def __post_init__(self) -> None:
        channels = _channels(self.family)
        for key in ("slopes", "centers", "readout"):
            object.__setattr__(self, key, frozen(real(getattr(self, key), key)))
        width = self.slopes.size
        if (
            not 2 <= width <= _WIDTH
            or self.slopes.shape != (width,)
            or self.centers.shape != (width,)
            or self.readout.shape != (width + 1, channels)
        ):
            raise ValueError("Invalid spectral network dimensions.")

    def _local(self, x: Array) -> Array:
        return np.asarray(_hidden(x, self.slopes, self.centers) @ self.readout)

    def _apply(self, z: Array) -> Array:
        if self.family == "poisson":
            x, scale = _frequency(z)
            return self._local(x) / scale[:, None]
        if self.family == "heat":
            if np.any(z < 0):
                raise ValueError("Heat frequencies must be nonnegative.")
            # Learn a short step, enforce contraction, then compose it.
            steps = np.maximum(1, np.ceil(2 * z))
            h = z / steps
            value = 1 + h * self._local(2 * h)[:, 0]
            return np.power(np.clip(value, 0, 1), steps)[:, None]

        # A full period is the identity. Reflect negative cycles by complex
        # conjugation. Two equal steps suffice for any reduced phase.
        reduced = z - np.rint(z)
        twice = np.abs(reduced) > 0.25
        h = np.where(twice, 0.5, 1.0) * np.abs(reduced)
        gain = self._local(4 * h) * h[:, None]
        gain[:, 0] += 1
        gain[:, 1] *= np.sign(reduced)
        length = np.hypot(gain[:, 0], gain[:, 1])
        if np.any(length < 1e-12):
            raise ArithmeticError("Undefined transport phase.")
        gain /= length[:, None]
        a, b = gain[twice].T
        gain[twice, 0] = a * a - b * b
        gain[twice, 1] = 2 * a * b
        return gain

    def gain(self, argument: ArrayLike) -> Array:
        """Return a new array with a final axis of one or two real channels."""
        z = real(argument, "spectral arguments")
        if not z.size:
            raise ValueError("Supply at least one spectral argument.")
        flat = z.ravel()
        out = np.empty((len(flat), _channels(self.family)))
        with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
            for start in range(0, len(flat), _BATCH):
                block = slice(start, start + _BATCH)
                out[block] = self._apply(flat[block])
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite spectral response.")
        return out.reshape((*z.shape, out.shape[-1]))

    def to_bytes(self) -> bytes:
        """A small, versioned data-only checkpoint, without executable objects."""
        return encode(
            dict(
                format=_SCHEMA,
                family=self.family,
                slopes=self.slopes.tolist(),
                centers=self.centers.tolist(),
                readout=self.readout.tolist(),
            )
        )

    @property
    def fingerprint(self) -> str:
        return digest(self.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes, *, sha256: str) -> "SpectralResponse":
        if type(data) is not bytes or len(data) > 32768:
            raise ValueError("Invalid spectral checkpoint size.")
        item = mapping(
            decode(verified(data, sha256)),
            "format",
            "family",
            "slopes",
            "centers",
            "readout",
        )
        if item.pop("format") != _SCHEMA:
            raise ValueError("Unknown spectral response format.")
        model = cls(**item)
        if model.to_bytes() != data:
            raise ValueError("Noncanonical spectral weights.")
        return model


def fit_response(
    family: str,
    arguments: ArrayLike,
    gains: ArrayLike,
    *,
    width: int = 16,
    seed: int = 1702,
) -> SpectralResponse:
    """Fit modal output/input ratios from training data with equal row weights.

    Each row is a nonzero input mode. Supply arguments [N] and measured
    gains [N,1] or [N,2] in the convention of SpectralResponse. Time-dependent
    rows must be short steps, 0 < kappa*lambda*t <= 1/2 for heat or
    0 < |m*c*t/L| <= 1/4 for transport. Do not mix in zero modes or
    long-step targets when fitting the local map.
    """
    channels = _channels(family)
    if count(width, "hidden width", 2) > _WIDTH:
        raise ValueError("Use at most 64 hidden units.")
    z = real(arguments, "training arguments")
    y = real(gains, "measured gains").copy()
    if z.ndim != 1 or y.shape != (z.size, channels) or z.size < width + 1:
        raise ValueError("Supply aligned training rows for the spectral network.")
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        if family == "poisson":
            x, scale = _frequency(z)
            y *= scale[:, None]
            h = np.ones_like(x)
        else:
            h = np.abs(z)
            if family == "heat":
                if np.any((z <= 0) | (z > 0.5)):
                    raise ValueError("Train heat on positive steps through 0.5.")
                x = 2 * z
            else:
                if np.any((h <= 0) | (h > 0.25)):
                    raise ValueError(
                        "Train transport on nonzero steps up to a quarter turn."
                    )
                y[:, 1] *= np.sign(z)
                x = 4 * h
            y[:, 0] -= 1
        rng = np.random.default_rng(count(seed, "seed", 0))
        slopes = rng.uniform(0.75, 2.25, width)
        centers = (np.arange(width) + rng.uniform(0.0, 1.0, width)) / width
        design = _hidden(x, slopes, centers) * h[:, None]
        readout, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-12)
        if rank < min(width + 1, 6):
            raise ValueError("Training arguments do not resolve the local response.")
    return SpectralResponse(family, slopes, centers, readout)
