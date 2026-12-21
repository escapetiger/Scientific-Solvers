"""Straight simplices on rectangular PDEBench domains with explicit connectivity."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from math import factorial, prod
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._checks import count
from .catalog import MESHES, Bounds
from .problems import check_bounds

type Array = NDArray[np.float64]
type Indices = NDArray[np.int64]
type Mask = NDArray[np.bool_]


def frozen[T: np.generic](a: NDArray[T]) -> NDArray[T]:
    """Detach into a C-contiguous read-only CPU buffer."""
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def real(data: ArrayLike, name: str) -> Array:
    source = np.asarray(data)
    if (
        source.dtype.kind not in "iuf"
        or source.dtype.itemsize > 8
        or not np.isfinite(source).all()
    ):
        raise ValueError(f"{name} must be finite real CPU values.")
    if source.dtype.kind in "iu" and np.any((source > 2**53) | (source < -(2**53))):
        raise ValueError(f"Unrepresentable integer in {name}.")
    return np.asarray(source, dtype=np.float64)


def indices(data: ArrayLike, stop: int, name: str) -> Indices:
    source = np.asarray(data)
    if source.dtype.kind not in "ui" or np.any(source < 0) or np.any(source >= stop):
        raise ValueError(f"Invalid {name} indices.")
    return np.asarray(source, dtype=np.int64)


def split_cells[T: np.generic](
    local: NDArray[T], selected: Indices, centers: NDArray[T]
) -> NDArray[T]:
    """Subdivide rows of cell-local indices or scalar traces in identical order."""
    q = local.shape[1]
    refined = np.repeat(local[selected, None, :], q, axis=1)
    refined[:, np.arange(q), np.arange(q)] = centers[:, None]
    return np.vstack((np.delete(local, selected, axis=0), refined.reshape(-1, q)))


def _offsets(d: int) -> Indices:
    """Freudenthal simplex corners, in the same order for every tensor cell."""
    return np.array(
        [
            [
                np.zeros(d, dtype=np.int64),
                *np.cumsum(np.eye(d, dtype=np.int64)[list(p)], axis=0),
            ]
            for p in permutations(range(d))
        ]
    )


def _split_boxes(points: Array, cells: Indices) -> Indices:
    """Split linear tensor cells without assuming a global vertex numbering."""
    d = points.shape[1]
    width = 2**d
    if cells.ndim != 2 or cells.shape[1] != width or not len(cells):
        raise ValueError("Invalid tensor cell size.")
    coordinates = np.column_stack(
        [np.unique(x, return_inverse=True)[1] for x in points.T]
    )
    corners = coordinates[cells]
    bits = corners - corners.min(axis=1, keepdims=True)
    powers = 1 << np.arange(d)
    codes = bits @ powers
    # In a linear quad or hex, every edge joins adjacent axis coordinates.
    pairs = [(i, (i // 4) * 4 + (i + 1) % 4) for i in range(width)]
    if d == 3:
        pairs.extend((i, i + 4) for i in range(4))
    a, b = np.asarray(pairs).T
    if (
        np.any(bits > 1)
        or np.any(np.sort(codes, axis=1) != np.arange(width))
        or np.any(np.abs(bits[:, a] - bits[:, b]).sum(axis=2) != 1)
    ):
        raise ValueError(
            "Use axis-aligned quadrilaterals or hexahedra on a tensor grid."
        )
    canonical = np.take_along_axis(cells, np.argsort(codes, axis=1), axis=1)
    split: Indices = canonical[:, _offsets(d) @ powers].reshape(-1, d + 1)
    return split


@dataclass(frozen=True, slots=True, eq=False)
class Faces:
    """Face neighbors and their aligned local nodes. A right cell of -1 denotes exterior."""

    left: Indices
    right: Indices
    left_nodes: Indices
    right_nodes: Indices
    normals: Array
    areas: Array
    tags: Indices


def _faces(
    x: Array,
    cells: Indices,
    vol: Array,
    grad: Array,
    box: Bounds,
    periodic: tuple[int, ...],
) -> Faces:
    n, q = cells.shape
    d = q - 1
    # Row (cell, i) describes the face opposite local vertex i.
    local = np.array(
        [[j for j in range(q) if j != i] for i in range(q)], dtype=np.int64
    )
    vertices = cells[:, local].reshape(-1, d)
    order = np.argsort(vertices, axis=1)
    ids = np.take_along_axis(vertices, order, axis=1)
    node = np.take_along_axis(np.tile(local, (n, 1)), order, axis=1)
    _, first, inv, counts = np.unique(
        ids, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Nonmanifold simplex face.")
    last = first.copy()
    np.maximum.at(last, inv.ravel(), np.arange(len(ids)))
    external = first == last
    tags = np.zeros(len(first), dtype=np.int64)
    boundary = np.flatnonzero(external)
    surface = x[ids[first[boundary]]]
    for axis, (lo, hi) in enumerate(box):
        for sign, w in ((-1, lo), (1, hi)):
            tags[boundary[np.all(surface[:, :, axis] == w, axis=1)]] = sign * (axis + 1)
    if np.any(tags[boundary] == 0):
        raise ValueError("Open interior faces or nonrectangular domain.")
    keep = np.ones(len(first), dtype=bool)
    right_node = node[last].copy()
    for axis in periodic:

        def key(i: int) -> tuple[tuple[float, ...], ...]:
            coord = np.delete(x[ids[first[i]]], axis, axis=1)
            return tuple(sorted(tuple(v) for v in coord))

        paired = {key(int(i)): int(i) for i in np.flatnonzero(tags == axis + 1)}
        for left in np.flatnonzero(tags == -(axis + 1)):
            right = paired.pop(key(int(left)), None)
            if right is None:
                raise ValueError(
                    "Opposite periodic facets need identical tangential coordinates."
                )
            last[left] = first[right]
            lcoord = np.delete(x[ids[first[left]]], axis, axis=1)
            rcoord = np.delete(x[ids[first[right]]], axis, axis=1)
            positions = np.argmax(
                np.all(lcoord[:, None, :] == rcoord[None, :, :], axis=2), axis=1
            )
            right_node[left] = node[first[right]][positions]
            keep[right] = False
            external[left] = False
            tags[left] = 0
        if paired:
            raise ValueError("Unmatched upper periodic facets.")
    first, last, external = first[keep], last[keep], external[keep]
    normals = -grad.reshape(-1, d)[first]
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / lengths[:, None]
    right_grad = grad.reshape(-1, d)[last[~external]]
    if not np.all(np.sum(normals[~external] * right_grad, axis=1) > 0.0):
        raise ValueError("Overlapping neighboring cells.")
    area = d * vol[first // q] * lengths
    return Faces(
        frozen(first // q),
        frozen(np.where(external, -1, last // q)),
        frozen(node[first]),
        frozen(right_node[keep]),
        frozen(normals),
        frozen(area),
        frozen(tags[keep]),
    )


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Mesh:
    """Coordinates [vertex, axis] and integer cell indices [simplex, local vertex].

    Orientation can vary. Imported meshes must tile one complete axis-aligned box.
    Coordinates are detached in binary64 and connectivity in signed 64-bit integers.
    """

    points: Array
    cells: Indices
    kind: str
    bounds: Bounds
    volumes: Array
    gradients: Array
    faces: Faces
    _periodic_faces: dict[tuple[int, ...], Faces]
    _quotients: dict[tuple[int, ...], Indices]
    fingerprint: str

    def __init__(
        self, points: ArrayLike, cells: ArrayLike, *, kind: str = "unstructured"
    ) -> None:
        if kind not in MESHES:
            raise ValueError("Choose a structured or unstructured mesh.")
        x = real(points, "mesh vertices")
        if x.ndim != 2 or x.shape[1] not in (1, 2, 3) or len(x) <= x.shape[1]:
            raise ValueError("Expected 1D, 2D or 3D vertex coordinates.")
        d = x.shape[1]
        t = indices(cells, len(x), "cell")
        if t.ndim != 2 or t.shape[1] != d + 1 or not len(t):
            raise ValueError(
                "Use segments, triangles or tetrahedra of the specified dimension."
            )
        if len(np.unique(t)) != len(x) or len(np.unique(x, axis=0)) != len(x):
            raise ValueError("Duplicate or unused vertices.")
        box = check_bounds(
            tuple(
                (float(lo), float(hi))
                for lo, hi in zip(x.min(0), x.max(0), strict=True)
            ),
            d,
        )
        if kind == "structured" and prod(len(np.unique(col)) for col in x.T) != len(x):
            raise ValueError("Structured vertices must form a tensor grid.")
        edges = x[t[:, 1:]] - x[t[:, :1]]
        jac = np.abs(np.linalg.det(edges))
        if not np.all(np.isfinite(jac)) or np.any(
            jac <= 1e-13 * np.max(np.abs(edges), axis=(1, 2)) ** d
        ):
            raise ValueError("Singular or degenerate simplex.")
        vol = jac / factorial(d)
        measure = prod(hi - lo for lo, hi in box)
        if not np.isclose(vol.sum(), measure, rtol=1.0e-10, atol=0.0):
            raise ValueError("Simplex volumes do not sum to the volume of the domain.")
        basis = np.linalg.inv(edges).transpose(0, 2, 1)
        grad = np.concatenate((-basis.sum(axis=1, keepdims=True), basis), axis=1)
        faces = _faces(x, t, vol, grad, box, ())
        digest = sha256(str((x.shape, t.shape)).encode())
        digest.update(x.astype("<f8", copy=False).tobytes())
        digest.update(t.astype("<i8", copy=False).tobytes())
        object.__setattr__(self, "points", frozen(x))
        object.__setattr__(self, "cells", frozen(t))
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "bounds", box)
        object.__setattr__(self, "volumes", frozen(vol))
        object.__setattr__(self, "gradients", frozen(grad))
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "_periodic_faces", {})
        object.__setattr__(self, "_quotients", {})
        object.__setattr__(self, "fingerprint", digest.hexdigest())

    @property
    def dimension(self) -> int:
        return len(self.bounds)

    @property
    def diameter(self) -> float:
        """Maximum cell diameter h in physical units."""
        vertices = self.points[self.cells]
        return max(
            float(np.max(np.linalg.norm(vertices[:, i] - vertices[:, j], axis=1)))
            for i in range(1, self.dimension + 1)
            for j in range(i)
        )

    @property
    def centers(self) -> Array:
        return self.points[self.cells].mean(axis=1)

    @property
    def boundary_nodes(self) -> Indices:
        f = self.faces
        rows = f.right < 0
        return np.unique(self.cells[f.left[rows, None], f.left_nodes[rows]])

    def facets(self, periodic: tuple[int, ...] = ()) -> Faces:
        if not periodic:
            return self.faces
        if len(set(periodic)) != len(periodic) or any(
            type(i) is not int or not 0 <= i < self.dimension for i in periodic
        ):
            raise ValueError("Invalid periodic axes.")
        # At most seven nonempty sets of axes. Scope caches to this immutable
        # mesh so completed studies and their geometry can be collected.
        key = tuple(sorted(periodic))
        if key not in self._periodic_faces:
            self._periodic_faces[key] = _faces(
                self.points, self.cells, self.volumes, self.gradients, self.bounds, key
            )
        return self._periodic_faces[key]

    def identify(self, periodic: tuple[int, ...] = ()) -> Indices:
        """Map physical vertices to a continuous periodic quotient."""
        if not periodic:
            return np.arange(len(self.points), dtype=np.int64)
        self.facets(periodic)
        key = tuple(sorted(periodic))
        if key in self._quotients:
            return self._quotients[key]
        coordinates = self.points.copy()
        for i in periodic:
            lo, hi = self.bounds[i]
            coordinates[coordinates[:, i] == hi, i] = lo
        result = frozen(np.unique(coordinates, axis=0, return_inverse=True)[1].ravel())
        self._quotients[key] = result
        return result

    def subdivide(self, selected: ArrayLike) -> Self:
        """Insert one private centroid per selected simplex in the supplied order."""
        ids = indices(selected, len(self.cells), "element")
        if ids.ndim != 1 or len(ids) == 0 or len(np.unique(ids)) != len(ids):
            raise ValueError("Select distinct cells.")
        vertices = np.arange(len(ids), dtype=np.int64) + len(self.points)
        return type(self)(
            np.vstack((self.points, self.centers[ids])),
            split_cells(self.cells, ids, vertices),
        )

    @classmethod
    def read(cls, filename: str | Path) -> Self:
        """Read workbench JSON or meshio geometry as simplices.

        Axis-aligned tensor quads and hexahedra split into two or six simplices
        per cell. Lower-dimensional boundary blocks and attached fields are ignored.
        """
        path = Path(filename)
        if path.suffix.lower() == ".json":
            info = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(info, dict) or not (
                {"points", "cells"} <= info.keys() <= {"points", "cells", "kind"}
            ):
                raise ValueError(
                    "Expected mesh JSON with points, cells and optional kind."
                )
            return cls(
                info["points"], info["cells"], kind=info.get("kind", "unstructured")
            )
        import meshio

        data = meshio.read(filename)
        if not data.cells:
            raise ValueError("Empty mesh file.")
        d = max(block.dim for block in data.cells)
        if d not in (1, 2, 3):
            raise ValueError("Unsupported mesh dimension.")
        cell_type = ("line", "triangle", "tetra")[d - 1]
        if data.points.shape[1] < d or np.any(data.points[:, d:] != 0):
            raise ValueError("Expected mesh coordinates in the leading axes.")
        points = real(data.points[:, :d], "mesh vertices")
        types = {b.type for b in data.cells if b.dim == d}
        if types == {cell_type}:
            return cls(points, data.get_cells_type(cell_type))
        tensor = {2: "quad", 3: "hexahedron"}.get(d)
        if tensor and types == {tensor}:
            boxes = indices(data.get_cells_type(tensor), len(points), "cell")
            return cls(points, _split_boxes(points, boxes), kind="structured")
        raise ValueError("Use one linear simplex or Cartesian tensor cell type.")

    def write(self, filename: str | Path) -> None:
        """Write native simplex connectivity as workbench JSON or a meshio file."""
        path = Path(filename)
        if path.suffix.lower() == ".json":
            payload = {
                "kind": self.kind,
                "points": self.points.tolist(),
                "cells": self.cells.tolist(),
            }
            path.write_text(
                json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return
        import meshio

        cell_type = ("line", "triangle", "tetra")[self.dimension - 1]
        meshio.write_points_cells(
            filename,
            np.pad(self.points, ((0, 0), (0, 3 - self.dimension))),
            [(cell_type, self.cells)],
        )


def _extra_vertices(tetrahedra: int) -> int:
    return max(1, tetrahedra // 10)


def generated_counts(intervals: Sequence[int], kind: str) -> tuple[int, int]:
    """Vertex and simplex counts for a validated generated mesh, before allocation."""
    d = len(intervals)
    cells = factorial(d) * prod(intervals)
    extra = _extra_vertices(cells) if d == 3 and kind == "unstructured" else 0
    return prod(n + 1 for n in intervals) + extra, cells + d * extra


def make_mesh(
    bounds: Sequence[Sequence[float]],
    resolution: int | Sequence[int],
    *,
    kind: str = "structured",
    seed: int = 0,
) -> Mesh:
    """Split Cartesian boxes or form a perturbed, conforming simplicial mesh."""
    d = len(bounds)
    if d not in (1, 2, 3) or kind not in MESHES:
        raise ValueError("Invalid mesh dimension or kind.")
    box = check_bounds(bounds, d)
    n = (resolution,) * d if isinstance(resolution, int) else tuple(resolution)
    if len(n) != d:
        raise ValueError("Provide the number of intervals on each axis.")
    for i in n:
        count(i, "intervals", 2)
    count(seed, "mesh seed", 0)
    axes = [np.linspace(a, b, r + 1) for (a, b), r in zip(box, n, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    shape = tuple(i + 1 for i in n)
    corner = np.stack(np.unravel_index(np.arange(prod(n)), n), axis=-1)
    offsets = _offsets(d)
    grid = (corner[:, None, None, :] + offsets[None, :, :, :]).reshape(-1, d + 1, d)
    cells = np.ravel_multi_index(tuple(np.moveaxis(grid, -1, 0)), shape)
    if kind == "structured":
        return Mesh(points, cells, kind=kind)
    # Keep opposite facets congruent, including their diagonals in 3D.
    rng = np.random.default_rng(seed)
    interior = np.all((points > points.min(0)) & (points < points.max(0)), axis=1)
    spacing = np.array([(b - a) / r for (a, b), r in zip(box, n, strict=True)])
    delta = (0.29, 0.21, 0.105)[d - 1]
    points[interior] += (
        rng.uniform(-delta, delta, size=(int(interior.sum()), d)) * spacing
    )
    if d == 2:
        from scipy.spatial import Delaunay

        cells = Delaunay(points).simplices
    mesh = Mesh(points, cells)
    if d == 3:
        # Change the tetrahedral graph as well as the metric.
        return mesh.subdivide(
            rng.choice(len(cells), _extra_vertices(len(cells)), replace=False)
        )
    return mesh
