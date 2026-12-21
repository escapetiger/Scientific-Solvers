"""Learned local trial functions. No reference solver is imported here."""

from dataclasses import dataclass
from math import fsum, tanh

from .._checks import Row, count, number, row
from .._codec import decode, encode, identity, mapping, sequence, verified
from ..elements import LineBasis, LineSamples


@dataclass(frozen=True, slots=True)
class LineNetwork:
    """Hard-boundary DeepONet with an affine branch and trained tanh trunk.

    The branch coordinates are (right − left, h² f). The trunk returns
    two shapes and their exact derivatives with respect to the unit coordinate.
    Inference uses only immutable Python floats and makes no backend calls.
    """

    material: str
    slopes: Row
    centers: Row
    difference: Row
    load: Row

    def __post_init__(self) -> None:
        identity(self.material)
        n = len(self.slopes)
        if not 4 <= n <= 256:
            raise ValueError("Invalid line network width.")
        for weights in (self.slopes, self.centers, self.difference, self.load):
            row(weights, n, "network weights")

    def __call__(self, t: float) -> LineBasis:
        t = number(t, "coordinate")
        if not 0 <= t <= 1:
            raise ValueError("Line operator requires t in [0,1].")
        bubble = t * (1 - t)
        v = tuple(
            tanh(w * (t - c)) for w, c in zip(self.slopes, self.centers, strict=True)
        )
        dv = tuple(w * (1 - u * u) for w, u in zip(self.slopes, v, strict=True))

        def evaluate(weights: Row) -> tuple[float, float]:
            z = fsum(a * b for a, b in zip(weights, v, strict=True))
            dz = fsum(a * b for a, b in zip(weights, dv, strict=True))
            return bubble * z, (1 - 2 * t) * z + bubble * dz

        p, dp = evaluate(self.difference)
        s, ds = evaluate(self.load)
        return t + p, s, 1 + dp, ds

    def to_bytes(self) -> bytes:
        """Return a versioned canonical data-only representation."""
        return encode(
            dict(
                format="noem-line-1",
                material=self.material,
                slopes=self.slopes,
                centers=self.centers,
                difference=self.difference,
                load=self.load,
            )
        )

    @classmethod
    def from_bytes(cls, data: bytes, *, sha256: str) -> "LineNetwork":
        if type(data) is not bytes or len(data) > 65536:
            raise ValueError("Invalid line model size.")
        obj = mapping(
            decode(verified(data, sha256)),
            "format",
            "material",
            "slopes",
            "centers",
            "difference",
            "load",
        )
        if obj["format"] != "noem-line-1":
            raise ValueError("Unsupported line network.")
        return cls(
            identity(obj["material"]),
            *(
                tuple(sequence(obj[k]))
                for k in ("slopes", "centers", "difference", "load")
            ),
        )


def fit_line(data: LineSamples, *, seed: int, width: int = 80) -> LineNetwork:
    """Fit the output of a nonlinear random-feature trunk by least squares.

    Parameters
    ----------
    data
        Trace, source and field values on matching interior sites.
    seed, width
        Private NumPy generator seed and number of hidden tanh units. The
        branch is linear in the two independent physical input coordinates.

    Returns
    -------
    LineNetwork
        Detached CPU binary64 weights. NumPy is needed only for training.
    """
    import numpy as np

    if not isinstance(data, LineSamples) or not 4 <= count(width, "width") <= min(
        len(data.sites), 256
    ):
        raise ValueError("Choose 4 to 256 features, at most the site count.")
    rng = np.random.default_rng(count(seed, "seed", 0))
    slopes = rng.uniform(6, 23, size=width)
    centers = np.linspace(-0.08, 1.08, width) + rng.uniform(
        -0.3 / width, 0.3 / width, size=width
    )
    t = np.asarray(data.sites)
    left, right, q = np.asarray(data.inputs).T
    inputs = np.column_stack((right - left, q))
    targets = np.asarray(data.values) - left[:, None] - (right - left)[:, None] * t
    # The tensor-product design separates. Two small least-squares solves
    # give the joint readout without allocating a dense Kronecker matrix.
    responses, _, rank, _ = np.linalg.lstsq(inputs, targets, rcond=1e-12)
    if rank != 2:
        raise ValueError("Independent trace and source examples are required.")
    hidden = np.tanh(slopes * (t[:, None] - centers)) * (t * (1 - t))[:, None]
    weights = np.linalg.lstsq(hidden, responses.T, rcond=1e-11)[0].T
    return LineNetwork(
        data.material,
        tuple(slopes.tolist()),
        tuple(centers.tolist()),
        tuple(weights[0].tolist()),
        tuple(weights[1].tolist()),
    )
