"""Composable mesh operators. Pure CPU geometry and parameter contracts."""

from dataclasses import asdict, dataclass
from itertools import product
from math import prod
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .._checks import count, number
from ..mesh import Array, Mesh
from ..problems import Problem

KINDS = ("fourier", "graph", "branch", "pointwise")
ACTIVATIONS = ("silu", "tanh", "relu", "gelu", "linear")


@dataclass(frozen=True, slots=True)
class Block:
    """One local affine map plus a mixing operation, activation and skip."""

    kind: str = "fourier"
    activation: str = "silu"
    skip: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in KINDS or self.activation not in ACTIVATIONS:
            raise ValueError("Choose a known operator block and activation.")
        skip = number(self.skip, "skip weight")
        if not 0 <= skip <= 1:
            raise ValueError("Skip weights must lie between 0 and 1.")
        object.__setattr__(self, "skip", skip)


def harmonics(d: int, radius: int) -> Array:
    """One representative of each real conjugate pair and the DC mode."""
    if count(radius, "frequency radius", 0) > (128, 20, 8)[d - 1]:
        raise ValueError("Too many Fourier modes for the direct transform.")
    zero = (0,) * d
    keep = [
        k
        for k in product(range(-radius, radius + 1), repeat=d)
        if k > zero and sum(i * i for i in k) <= radius**2
    ]
    return np.array([zero, *keep], dtype=np.float64)


def channels(p: Problem) -> int:
    """Input features at a vertex, including nonperiodic coordinates."""
    return (
        len(p.equation.fields)
        + int(p.family == "ns_incom" or p.family.endswith("_cfd"))
        + len(p.bounds)
        - len(p.periodic)
    )


@dataclass(frozen=True, slots=True)
class Architecture:
    """Feature lift, ordered constant-width blocks and simultaneous time readout."""

    blocks: tuple[Block, ...] = (Block(), Block(), Block())
    width: int = 16
    radius: int = 3
    rank: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.blocks, tuple)
            or not 1 <= len(self.blocks) <= 12
            or not all(isinstance(b, Block) for b in self.blocks)
        ):
            raise ValueError("Build a stack of 1 to 12 operator blocks.")
        if not any(b.kind != "pointwise" for b in self.blocks):
            raise ValueError(
                "Add at least one block that exchanges spatial information."
            )
        if count(self.width, "width", 2) > 128:
            raise ValueError("Hidden width cannot exceed 128.")
        if count(self.radius, "frequency radius", 0) > 128 or bool(self.radius) != bool(
            self.layers("fourier") or self.layers("branch")
        ):
            raise ValueError("Use a positive radius only for Fourier or branch blocks.")
        if count(self.rank, "branch rank", 0) > 256 or bool(self.rank) != bool(
            self.layers("branch")
        ):
            raise ValueError("Use rank 1 to 256 only for branch blocks.")

    def layers(self, kind: str) -> int:
        return sum(block.kind == kind for block in self.blocks)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "Architecture":
        if not isinstance(config, dict) or config.keys() - {
            "width",
            "blocks",
            "rank",
            "radius",
        }:
            raise ValueError("Check architecture, width, radius and branch rank.")
        options = dict(config)
        if "blocks" in config:
            if type(config["blocks"]) is not list:
                raise ValueError("Supply a list of operator blocks.")
            try:
                blocks = tuple(Block(**b) for b in config["blocks"])
            except TypeError as exc:
                raise ValueError(
                    "Each block has a kind, activation and skip weight."
                ) from exc
            options["blocks"] = blocks
            if not any(b.kind in ("fourier", "branch") for b in blocks):
                options.setdefault("radius", 0)
            if any(b.kind == "branch" for b in blocks):
                options.setdefault("rank", 16)
        return cls(**options)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "blocks": [asdict(b) for b in self.blocks]}

    def shapes(self, problem: Problem, ticks: int) -> dict[str, tuple[int, ...]]:
        """Only allocate nonlocal parameters for blocks that consume them."""
        d = len(problem.bounds)
        m = len(harmonics(d, self.radius))
        w, layers = self.width, len(self.blocks)
        out = count(ticks, "output times") * len(problem.equation.fields)
        sizes = {
            "lift": (channels(problem), w),
            "lift_bias": (w,),
            "local": (layers, w, w),
            "spectrum": (self.layers("fourier"), 2, m, w, w),
            "bias": (layers, w),
            "head": (w, out),
            "head_bias": (out,),
        }
        if n := self.layers("graph"):
            sizes["message"] = (n, (d + 1) * w, w)
        if n := self.layers("branch"):
            r = self.rank
            sizes.update(
                branch=(n, 2 * m * w, r),
                branch_bias=(n, r),
                trunk=(n, 2 * m, r),
                trunk_bias=(n, r),
                mix=(n, r, w),
            )
        return sizes

    def parameters(self, problem: Problem, ticks: int) -> int:
        return sum(map(prod, self.shapes(problem, ticks).values()))


def neighborhood(mesh: Mesh, periodic: tuple[int, ...]) -> csr_matrix:
    """Neighbor means and directional first moments on directed simplex edges.

    Pool incoming edges at each periodic equivalence class, using physical
    edge directions before identifying opposite faces. Weight incident
    simplices by volume. Rows interleave the mean and each direction.
    """
    nodes = mesh.identify(periodic)
    d, n = mesh.dimension, len(nodes)
    rows, cols = np.where(~np.eye(d + 1, dtype=bool))
    src = mesh.cells[:, cols].ravel()
    dst = mesh.cells[:, rows].ravel()
    dx = mesh.points[src] - mesh.points[dst]
    unit = dx / np.linalg.norm(dx, axis=1, keepdims=True)
    weight = np.repeat(mesh.volumes, len(rows))
    group = nodes[dst]
    scale = weight / np.bincount(group, weights=weight)[group]
    values = np.column_stack((scale, unit * scale[:, None]))
    offsets = np.arange(d + 1)
    pool = coo_matrix(
        (
            values.ravel(),
            ((group[:, None] * (d + 1) + offsets).ravel(), np.repeat(src, d + 1)),
        ),
        shape=((int(nodes.max()) + 1) * (d + 1), n),
    ).tocsr()
    matrix = pool[(nodes[:, None] * (d + 1) + offsets).ravel()]
    matrix.eliminate_zeros()
    return matrix
