"""Trace spaces shared by finite elements and learned local trial functions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ._checks import Row, number, positive, row
from ._codec import digest, encode, identity

type Conductivity = Callable[[float], float]
type LineBasis = tuple[float, float, float, float]


def material_id(law: Conductivity) -> str:
    """Fingerprint a fixed reference coefficient at 257 points, including ends.

    This detects accidental use with another coefficient. The caller must
    supply the same deterministic function used for the training labels.
    """
    return digest(encode([positive(law(i / 256), "conductivity") for i in range(257)]))


class LineOperator(Protocol):
    """Two endpoint/load shapes and their derivatives in the unit coordinate."""

    @property
    def material(self) -> str: ...
    def __call__(self, t: float, /) -> LineBasis: ...


@dataclass(frozen=True, slots=True)
class LineSamples:
    """Independent trace/load triples and their values at common interior sites.

    Each row of inputs is (left value, right value, h² f) in a reference
    interval of unit length. All arrays are immutable CPU binary64 tuples.
    """

    material: str
    sites: Row
    inputs: tuple[Row, ...]
    values: tuple[Row, ...]

    def __post_init__(self) -> None:
        identity(self.material)
        row(self.sites, len(self.sites), "sites")
        if (
            len(self.sites) < 3
            or not 0 < self.sites[0]
            or self.sites[-1] >= 1
            or any(b <= a for a, b in zip(self.sites, self.sites[1:]))
        ):
            raise ValueError("Provide increasing interior sites in (0,1).")
        if (
            type(self.inputs) is not tuple
            or type(self.values) is not tuple
            or len(self.inputs) < 2
            or len(self.inputs) != len(self.values)
        ):
            raise ValueError("Require one field per trace and load.")
        for inputs, values in zip(self.inputs, self.values, strict=True):
            row(inputs, 3, "line inputs")
            row(values, len(self.sites), "training values")


# Local P1 lattice. Both lists are in y-major order, never clockwise.
PATCH = 8
NODES = (PATCH + 1) ** 2
EDGE = tuple(
    i
    for i in range(NODES)
    if i % (PATCH + 1) in (0, PATCH) or i // (PATCH + 1) in (0, PATCH)
)
INSIDE = tuple(i for i in range(NODES) if i not in EDGE)


@dataclass(frozen=True, slots=True)
class PatchResponse:
    """Frozen affine response of a rectangular element at one material and step.

    Each of 49 rows multiplies 32 edge values then 49 scaled weak loads.
    Entries are immutable CPU binary64. The 32 boundary output rows are
    the identity by construction. The space inside is interpolated on the
    reference lattice with the southwest-to-northeast diagonal.
    """

    rows: tuple[Row, ...]

    def __post_init__(self) -> None:
        if type(self.rows) is not tuple or len(self.rows) != len(INSIDE):
            raise ValueError("One response row per interior node is required.")
        for item in self.rows:
            row(item, NODES, "patch coefficients")

    def interior(self, trace: Row, load: Row) -> Row:
        """Evaluate the network response on given trace and normalized weak load."""
        from math import sumprod

        data = row(trace, len(EDGE), "trace") + row(load, len(INSIDE), "load")
        return row(
            tuple(sumprod(r, data) for r in self.rows), len(INSIDE), "prediction"
        )


type PatchOperator = Callable[[float, float], PatchResponse]


def patch_coordinates(aspect: float, mass_weight: float) -> tuple[float, float]:
    """Width/height and normalized mass fraction of a reference operator."""
    aspect = number(aspect, "aspect")
    mass_weight = number(mass_weight, "mass weight")
    if not (1 <= aspect <= 1.5 and 0 <= mass_weight <= 1):
        raise ValueError("Require aspect in [1,1.5] and mass weight in [0,1].")
    return aspect, mass_weight


@dataclass(frozen=True, slots=True)
class PatchSamples:
    """Independent loads and traces at one operator parameter pair.

    Rows use the same local sensor order and scaling as PatchResponse. Every
    row of values holds the corresponding 49 interior training observations.
    """

    inputs: tuple[Row, ...]
    values: tuple[Row, ...]

    def __post_init__(self) -> None:
        if (
            type(self.inputs) is not tuple
            or type(self.values) is not tuple
            or not NODES <= len(self.inputs) <= 1024
            or len(self.inputs) != len(self.values)
        ):
            raise ValueError("Invalid local training batch.")
        for inputs, values in zip(self.inputs, self.values, strict=True):
            row(inputs, NODES, "input observations")
            row(values, len(INSIDE), "training values")


# Fixed physical motif for insulated openings. Start at the lower-left
# corner, proceed counterclockwise, then inward along each ray.
RAYS = 32
LAYERS = 24
type RingOperator = Callable[[float], tuple[Row, ...]]


@dataclass(frozen=True, slots=True)
class RingSamples:
    """Square interface traces and observations on successive concentric rings.

    The square side is 0.8. The inner insulating boundary is the polygon
    obtained by projecting the sensors radially to the radius 0.15 circle.
    Sample order is [problem, layer, ray], with the last two axes flattened.
    """

    inputs: tuple[Row, ...]
    values: tuple[Row, ...]

    def __post_init__(self) -> None:
        if (
            type(self.inputs) is not tuple
            or type(self.values) is not tuple
            or not RAYS <= len(self.inputs) <= 1024
            or len(self.inputs) != len(self.values)
        ):
            raise ValueError("Invalid ring training batch.")
        for trace, v in zip(self.inputs, self.values, strict=True):
            row(trace, RAYS, "ring trace")
            row(v, RAYS * LAYERS, "ring observations")
