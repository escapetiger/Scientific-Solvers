"""Train a frozen multi-input neural operator for reusable 2D elements.

The two coefficient features are nonlinear tanh networks. Their tensor
product drives a learned low-rank readout for the trace and load branch.
The spatial decoder has continuous P1 interpolation and an exact trace.
No numerical solver, grid factorization or training samples enter inference.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import cos, log, pi, tanh
from typing import Any

from .._checks import Row, count, row
from .._codec import decode, encode, mapping, sequence, verified
from ..elements import (
    EDGE,
    INSIDE,
    NODES,
    PatchResponse,
    PatchSamples,
    patch_coordinates,
)

_FORMAT = "noem-patch-1"
_MAX = 8 * 1024**2
_ROWS = len(INSIDE)
type Teacher = Callable[[float, float, int], PatchSamples]


def _geometry(aspect: float) -> float:
    return 2 * (aspect - 1)


def _mass(z: float) -> float:
    # Resolve the steeper variation of the inverse near the mass-only end.
    return 1 - log(1 + 19 * (1 - z)) / log(20)


def _features(t: float, slopes: Row, centers: Row) -> Row:
    return (1.0,) + tuple(
        tanh(w * (t - c)) for w, c in zip(slopes, centers, strict=True)
    )


@dataclass(frozen=True, slots=True)
class PatchNetwork:
    """Data-only operator. Arrays are immutable little-endian CPU binary64 bytes.

    At inference the coefficients are evaluated once per distinct aspect
    and normalized mass fraction. Trace/load evaluation is then linear.
    The readout axes are [aspect feature, mass feature, rank]. Decoder axes
    are [rank, interior degree of freedom, trace or load sensor].
    """

    x_slopes: Row
    x_centers: Row
    z_slopes: Row
    z_centers: Row
    rank: int
    readout: bytes
    decoder: bytes

    def __post_init__(self) -> None:
        import numpy as np

        for slopes, centers in (
            (self.x_slopes, self.x_centers),
            (self.z_slopes, self.z_centers),
        ):
            n = len(slopes)
            if not 4 <= n <= 64:
                raise ValueError("Invalid feature count.")
            row(slopes, n, "feature slopes")
            row(centers, n, "feature centers")
        if count(self.rank, "network rank") > 96:
            raise ValueError("Invalid decoder rank.")
        for data, features in (
            (self.readout, (len(self.x_slopes) + 1) * (len(self.z_slopes) + 1)),
            (self.decoder, _ROWS * NODES),
        ):
            if (
                type(data) is not bytes
                or len(data) != 8 * features * self.rank
                or not np.isfinite(np.frombuffer(data, dtype="<f8")).all()
            ):
                raise ValueError("Invalid model values or shape.")

    def __call__(self, aspect: float, mass_weight: float) -> PatchResponse:
        """Evaluate all local trace and weak load sensitivities in one pass."""
        import numpy as np

        aspect, z = patch_coordinates(aspect, mass_weight)
        x = _features(_geometry(aspect), self.x_slopes, self.x_centers)
        y = _features(_mass(z), self.z_slopes, self.z_centers)
        readout: Any = np.frombuffer(self.readout, dtype="<f8").reshape(
            len(x), len(y), self.rank
        )
        decoder: Any = np.frombuffer(self.decoder, dtype="<f8").reshape(self.rank, -1)
        latent = np.einsum("i,j,ijk->k", x, y, readout)
        matrix = (latent @ decoder).reshape(_ROWS, NODES)
        # Lift the trace's affine component exactly. K annihilates each
        # plane at interior nodes. The unit-spaced interior P1 mass rows
        # integrate linear data to that same nodal value by symmetry.
        # The three centered trace columns are pairwise orthogonal.
        from ..elements import PATCH

        j, i = np.divmod(np.arange(NODES), PATCH + 1)
        planes = np.column_stack((np.ones(NODES), i - PATCH / 2, j - PATCH / 2))
        edge = planes[list(EDGE)]
        inside = planes[list(INSIDE)]
        delta = inside - matrix @ np.vstack((edge, z * inside))
        matrix[:, : len(EDGE)] += (delta / (edge * edge).sum(axis=0)) @ edge.T
        return PatchResponse(tuple(map(tuple, matrix.tolist())))

    def to_bytes(self) -> bytes:
        """Encode a bounded canonical header and two uncompressed float buffers."""
        return (
            encode(
                dict(
                    format=_FORMAT,
                    rank=self.rank,
                    x_slopes=self.x_slopes,
                    x_centers=self.x_centers,
                    z_slopes=self.z_slopes,
                    z_centers=self.z_centers,
                )
            )
            + self.readout
            + self.decoder
        )

    @classmethod
    def from_bytes(cls, data: bytes, *, sha256: str) -> "PatchNetwork":
        """Require a separately trusted digest. Never execute serialized code."""
        if type(data) is not bytes or len(data) > _MAX:
            raise ValueError("Invalid network size.")
        header, sep, weights = verified(data, sha256).partition(b"\n")
        if not sep or len(header) > 32768:
            raise ValueError("Missing or excessive model header.")
        names = ("x_slopes", "x_centers", "z_slopes", "z_centers")
        meta = mapping(decode(header + sep), "format", "rank", *names)
        if meta["format"] != _FORMAT:
            raise ValueError("Unsupported patch network.")
        arrays = [tuple(sequence(meta[k])) for k in names]
        rank = count(meta["rank"], "rank")
        size = 8 * (len(arrays[0]) + 1) * (len(arrays[2]) + 1) * rank
        return cls(
            arrays[0],
            arrays[1],
            arrays[2],
            arrays[3],
            rank,
            weights[:size],
            weights[size:],
        )


def _centers(rng: Any, width: int, scale: float) -> tuple[Row, Row]:
    import numpy as np

    slopes = rng.uniform(0.65, 1.35, width) * scale
    centers = np.linspace(-0.08, 1.08, width) + rng.uniform(
        -0.31 / width, 0.31 / width, size=width
    )
    return tuple(slopes.tolist()), tuple(centers.tolist())


def _sites(n: int) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * cos(pi * i / (n - 1)) for i in range(n))


def fit_patch(
    teacher: Teacher, *, seed: int, progress: Callable[[int, int], None] | None = None
) -> PatchNetwork:
    """Fit nonlinear parameter branches and a spatial readout from local fields.

    Parameters
    ----------
    teacher
        Offline, independently supplied data source. Called with aspect ratio,
        normalized mass weight and a fresh seed for every training pair.
    seed
        Seed for the two random feature banks and training examples.
    progress
        Optional callback after each completed row of training pairs.

    Returns
    -------
    PatchNetwork
        Detached response network. Intermediate responses and observations
        are discarded. No solver or teacher object is carried into inference.
    """
    import numpy as np

    rng = np.random.default_rng(count(seed, "seed", 0))
    xs, xc = _centers(rng, 24, 3.2)
    zs, zc = _centers(rng, 42, 4.5)
    aspect = tuple(1 + 0.5 * t for t in _sites(32))
    mass = tuple(1 - (20 ** (1 - t) - 1) / 19 for t in _sites(68))
    snapshots = np.empty((len(aspect) * len(mass), _ROWS * NODES))
    for i, r in enumerate(aspect):
        for j, z in enumerate(mass):
            batch = teacher(r, z, int(rng.integers(0, 2**63)))
            if not isinstance(batch, PatchSamples):
                raise TypeError("Expected PatchSamples.")
            linear, _, rank, _ = np.linalg.lstsq(
                np.asarray(batch.inputs), np.asarray(batch.values), rcond=1e-12
            )
            if rank != NODES:
                raise ValueError("Training traces and loads must be independent.")
            snapshots[i * len(mass) + j] = linear.T.ravel()
        if progress is not None:
            progress(i + 1, len(aspect))
    # Learn a compact shared set of spatial/sensor responses from snapshots.
    # A randomized range projection bounds the size of the final small SVD.
    sketch = rng.standard_normal((snapshots.shape[1], 88))
    q = np.linalg.qr(snapshots @ sketch, mode="reduced")[0]
    _, sigma, v = np.linalg.svd(q.T @ snapshots, full_matrices=False)
    rank = min(80, int(np.count_nonzero(sigma > sigma[0] * 2e-13)))
    modes = v[:rank]
    # Choose a consistent sign for each mode.
    modes *= np.sign(modes[np.arange(rank), np.argmax(abs(modes), axis=1)])[:, None]
    target = (snapshots @ modes.T).reshape(len(aspect), len(mass), rank)
    h = np.array([_features(_geometry(x), xs, xc) for x in aspect])
    g = np.array([_features(_mass(z), zs, zc) for z in mass])
    # Solve the tensor least-squares problem in the joint singular basis.
    # Filtering products prevents amplification of measurement roundoff
    # by two separately ill-conditioned pseudoinverses.
    u, s, vt = np.linalg.svd(h, full_matrices=False)
    w, t, rt = np.linalg.svd(g, full_matrices=False)
    freq = np.outer(s, t)[:, :, None]
    coeff = np.einsum("pi,qj,pqr->ijr", u, w, target, optimize=True)
    fitted = np.divide(coeff, freq, out=np.zeros_like(coeff), where=freq > 1e-10)
    weights = np.einsum("ip,jq,ijr->pqr", vt, rt, fitted, optimize=True)
    return PatchNetwork(
        xs,
        xc,
        zs,
        zc,
        rank,
        weights.astype("<f8").tobytes(),
        modes.astype("<f8").tobytes(),
    )
