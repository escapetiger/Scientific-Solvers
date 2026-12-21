"""Train reusable two-interior-node response operators on isolated positive forms."""

from dataclasses import dataclass
from hashlib import sha256
from math import atanh

import numpy as np

from .._checks import count
from ..mesh import Array, frozen, real

_LIMIT = 0.985


@dataclass(frozen=True, slots=True, eq=False)
class ElementOperator:
    """A symmetric, two-output neural response with fixed trace rows.

    The branch coordinate is the coupling of the two diagonally scaled
    interior basis functions. Its readout acts linearly on loads and traces.
    """

    centers: Array
    readout: Array

    def __post_init__(self) -> None:
        centers = real(self.centers, "centers")
        readout = real(self.readout, "readout")
        if (
            centers.ndim != 1
            or len(centers) < 4
            or readout.shape != (len(centers) + 1, 2)
        ):
            raise ValueError("Invalid element network dimensions.")
        object.__setattr__(self, "centers", frozen(centers))
        object.__setattr__(self, "readout", frozen(readout))

    @property
    def fingerprint(self) -> str:
        return sha256(self.centers.tobytes() + self.readout.tobytes()).hexdigest()

    def response(self, coupling: Array) -> Array:
        if (
            coupling.ndim != 1
            or not np.isfinite(coupling).all()
            or np.max(np.abs(coupling)) > _LIMIT
        ):
            raise ValueError(
                "Interior coupling lies outside the trained interval. Improve mesh quality."
            )
        z = np.arctanh(coupling)
        raw = _features(z, self.centers) @ self.readout
        reflected = _features(-z, self.centers) @ self.readout
        scale = 0.5 * (raw[:, 0] + reflected[:, 0])
        cross = 0.5 * (raw[:, 1] - reflected[:, 1])
        if np.any(scale <= np.abs(cross)) or not np.isfinite(raw).all():
            raise ValueError("The learned response is not positive definite.")
        return np.stack((scale, cross, cross, scale), axis=1).reshape(-1, 2, 2)


def _features(z: Array, centers: Array) -> Array:
    return np.column_stack(
        (np.ones(len(z)), np.tanh(2.5 * (z[:, None] - centers[None, :])))
    )


def fit_element(
    *, samples: int = 512, width: int = 64, seed: int = 1701
) -> ElementOperator:
    """Fit once, independently of any global problem, mesh, or test data.

    Supervision comes from independent local Dirichlet solves for random
    combinations of boundary-induced and volume loads. The same readout is
    shared by both interior vertices and all physical components.
    """
    count(width, "width", 4)
    count(samples, "samples", 2 * width)
    count(seed, "training seed", 0)
    rng = np.random.default_rng(seed)
    bound = atanh(_LIMIT)
    centers = np.linspace(-bound - 0.85, bound + 0.85, width)
    z = rng.uniform(-bound, bound, samples)
    forms = np.broadcast_to(np.eye(2), (samples, 2, 2)).copy()
    forms[:, 0, 1] = forms[:, 1, 0] = np.tanh(z)
    load = rng.normal(size=(samples, 2))
    labels = np.linalg.solve(forms, load[:, :, None])[:, :, 0]
    phi = _features(z, centers)
    design = np.concatenate(
        (load[:, :, None] * phi[:, None, :], load[:, ::-1, None] * phi[:, None, :]),
        axis=2,
    )
    weights = np.linalg.lstsq(
        design.reshape(2 * samples, -1), labels.ravel(), rcond=1.0e-14
    )[0]
    return ElementOperator(centers, weights.reshape(2, -1).T)
