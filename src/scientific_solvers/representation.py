"""Native coefficients for toolbox studies and conforming display refinements."""

from dataclasses import dataclass
from itertools import combinations
from math import prod
from typing import Any

import numpy as np

from .discretizations import canonical_method, primary_family, settings
from .fem import (
    Field,
    NURBSField,
    NURBSPatch,
    Space,
    TensorSpace,
    TraceField,
    TraceSpace,
)
from .fem.algebra import batches
from .fem.quadrature import lattice
from .fem.quadrature import lobatto as line_rule
from .mesh import Array, Indices, Mesh, frozen, real
from .problems import Problem


def _layout(p: Problem, method: str, degree: int) -> tuple[str, int]:
    """Primary polynomial family and order, shared by saving and restoration."""
    method = canonical_method(p.family, method)
    family = primary_family(p.family, method)
    settings(p.family, method, degree=degree)
    return family, degree - int(method in ("mixed", "hybrid", "q_mixed"))


def native_space(
    p: Problem, m: Mesh, method: str, degree: int, *, lobatto: bool | None = None
) -> Space | TensorSpace | NURBSPatch:
    """Reconstruct the native basis from the recorded discretization."""
    family, order = _layout(p, method, degree)
    if family == "NURBS":
        if m.kind != "structured":
            raise ValueError(
                "Isogeometric analysis requires a structured Cartesian mesh."
            )
        return NURBSPatch.from_axes([np.unique(axis) for axis in m.points.T], order)
    components = 1 if family in ("ND", "RT") else len(p.equation.fields)
    if method.startswith("q_"):
        return TensorSpace(m, family, order, components=components, periodic=p.periodic)
    return Space(
        m, family, order, components=components, periodic=p.periodic, lobatto=lobatto
    )


@dataclass(frozen=True, slots=True, eq=False)
class Native:
    """Primary coefficient history and optional steady auxiliary unknowns."""

    space: Space | TensorSpace | NURBSPatch
    coefficients: Array
    flux: Field | None = None
    trace: TraceField | None = None
    indicators: Array | None = None

    def __post_init__(self) -> None:
        c = real(self.coefficients, "native coefficients")
        if c.ndim != 2 or c.shape[1] != self.space.ndofs or not len(c):
            raise ValueError(
                "Native coefficients do not match the finite element space."
            )
        object.__setattr__(self, "coefficients", frozen(c))
        if self.indicators is not None:
            e = real(self.indicators, "local residual indicators")
            if (
                not isinstance(self.space, Space)
                or e.shape != (len(self.space.mesh.cells),)
                or np.any(e < 0)
            ):
                raise ValueError("Invalid local residual indicators.")
            object.__setattr__(self, "indicators", frozen(e))

    def check(self, p: Problem, m: Mesh, method: str, degree: int) -> None:
        """Check field layout, mesh association and required auxiliary spaces."""
        family, order = _layout(p, method, degree)
        v = self.space
        if isinstance(v, NURBSPatch):
            if (
                family != "NURBS"
                or m.kind != "structured"
                or v.degrees != (order,) * m.dimension
                or not np.all(v.weights == 1.0)
                or not np.array_equal(v.control.reshape(-1, m.dimension), v.greville)
                or any(
                    not np.array_equal(
                        t,
                        np.concatenate(
                            (
                                np.repeat(axis[0], order),
                                axis,
                                np.repeat(axis[-1], order),
                            )
                        ),
                    )
                    for t, axis in zip(
                        v.knots, (np.unique(col) for col in m.points.T), strict=True
                    )
                )
            ):
                raise ValueError(
                    "Study splines require an identity patch on the mesh axes."
                )
        elif (
            v.mesh.fingerprint != m.fingerprint
            or v.family != family
            or v.degree != order
            or v.components != len(p.equation.fields)
            or v.periodic != p.periodic
            or isinstance(v, TensorSpace) != method.startswith("q_")
        ):
            raise ValueError("Native field mesh or polynomial space mismatch.")
        if (
            (self.flux is not None) != (method in ("mixed", "hybrid", "q_mixed"))
            or (self.trace is not None) != (method in ("hybrid", "hdg", "dpg"))
            or (self.indicators is not None) != (method == "dpg")
        ):
            raise ValueError("Missing or unexpected auxiliary finite element data.")
        if self.flux:
            q = self.flux.space
            if (
                type(q) is not type(v)
                or q.mesh.fingerprint != m.fingerprint
                or q.family != "RT"
                or q.degree != degree
                or q.periodic
            ):
                raise ValueError("Incompatible flux space.")
        if self.trace:
            t = self.trace.space
            if (
                t.mesh.fingerprint != m.fingerprint
                or t.degree != degree - int(method != "hdg")
                or t.periodic
            ):
                raise ValueError("Incompatible trace space.")

    @property
    def broken(self) -> bool:
        return (
            isinstance(self.space, (Space, TensorSpace)) and self.space.family != "H1"
        )

    @property
    def polynomial_degree(self) -> int:
        # The toolbox's isogeometric studies use identity geometry and
        # unit weights. Restrict a tensor polynomial to a simplex.
        if isinstance(self.space, TensorSpace):
            return self.space.degree * self.space.mesh.dimension
        return (
            sum(self.space.degrees)
            if isinstance(self.space, NURBSPatch)
            else self.space.degree
        )

    def field(self, frame: int = -1) -> Field | NURBSField:
        c = self.coefficients[frame]
        if isinstance(self.space, NURBSPatch):
            return NURBSField(self.space, c)
        return Field(self.space, c)

    @property
    def lobatto(self) -> bool:
        return isinstance(self.space, Space) and self.space.lobatto

    def arrays(self) -> dict[str, Array]:
        values = {"coefficients": self.coefficients}
        if self.lobatto:
            values["line_nodes"] = line_rule(self.polynomial_degree)[0]
        if self.flux:
            values["flux"] = self.flux.coefficients
        if self.trace:
            values["trace"] = self.trace.coefficients
        if self.indicators is not None:
            values["indicators"] = self.indicators
        return values

    @classmethod
    def restore(
        cls,
        archive: Any,
        method: str,
        p: Problem,
        m: Mesh,
        degree: int,
        *,
        lobatto: bool = False,
    ) -> "Native":
        if type(degree) is not int or degree < 0:
            raise ValueError("Expected a valid recorded polynomial degree.")
        space = native_space(p, m, method, degree, lobatto=lobatto)
        if lobatto:
            sites = real(archive["line_nodes"], "Gauss–Lobatto interpolation nodes")
            if (
                not isinstance(space, Space)
                or not space.lobatto
                or sites.shape != (space.degree + 1,)
                or not np.allclose(
                    sites, line_rule(space.degree)[0], rtol=0.0, atol=2e-15
                )
            ):
                raise ValueError("Invalid Gauss–Lobatto interpolation nodes.")
        flux = trace = indicators = None
        if method in ("mixed", "hybrid", "q_mixed"):
            flux = Field(
                (TensorSpace if method == "q_mixed" else Space)(m, "RT", degree),
                archive["flux"],
            )
        if method in ("hybrid", "dpg", "hdg"):
            trace = TraceField(
                TraceSpace(m, degree if method == "hdg" else degree - 1),
                archive["trace"],
            )
        if method == "dpg":
            indicators = archive["indicators"]
        native = cls(space, archive["coefficients"], flux, trace, indicators)
        expected = {"metadata", "times", "values", "points", "cells", *native.arrays()}
        if set(archive.files) != expected or len(archive.files) != len(expected):
            raise ValueError("Unexpected entries in the native field archive.")
        return native

    def probe_geometry(
        self, mesh: Mesh, parents: Indices | None = None
    ) -> dict[str, Any]:
        """Lightweight polynomial evaluation data for offline plot probes."""
        degree = self.polynomial_degree
        if degree <= 1:
            return {}
        return {
            "degree": degree,
            **(
                {
                    "nodes": line_rule(degree)[0].tolist(),
                    "weights": line_rule(degree)[1].tolist(),
                }
                if self.lobatto
                else {}
            ),
            "powers": lattice(mesh.dimension + 1, degree).tolist(),
            "origins": mesh.points[mesh.cells[:, 0]].tolist(),
            "gradients": mesh.gradients.tolist(),
            **({"parents": parents.tolist()} if parents is not None else {}),
        }

    def probe_samples(self, mesh: Mesh, frame: int) -> Array:
        """Local cardinal data reproduce the exact polynomial on each parent."""
        d = mesh.dimension
        degree = self.polynomial_degree
        if degree <= 1:
            raise ValueError("Linear probes use the display traces directly.")
        if isinstance(self.space, Space) and self.space.family in ("H1", "L2"):
            # Lagrange coefficients already are the cardinal data. Keep
            # replicated components interleaved, including both DG traces.
            return np.asarray(
                self.coefficients[frame, self.space.dofs].reshape(
                    len(mesh.cells), -1, self.space.components
                )
            )
        bary = lattice(d + 1, degree) / degree
        v = self.field(frame)
        if isinstance(v, Field) and isinstance(v.space, TensorSpace):
            return self.sample(
                mesh, np.arange(len(mesh.cells)), bary @ mesh.points[mesh.cells], frame
            )
        if isinstance(v, Field):
            return v.evaluate(bary)
        samples = np.empty((len(mesh.cells), len(bary), 1))
        for ids in batches(len(mesh.cells), len(bary) * v.space.local_size * d):
            points = bary @ mesh.points[mesh.cells[ids]]
            samples[ids] = v.evaluate(points.reshape(-1, d)).reshape(
                len(ids), len(bary), 1
            )
        return samples

    def sample(
        self,
        mesh: Mesh,
        cells: Indices,
        points: Array,
        frame: int,
        *,
        bary: Array | None = None,
    ) -> Array:
        """Evaluate physical points on declared parents, reusing known simplex sites."""
        v = self.field(frame)
        if isinstance(v, NURBSField):
            return v.evaluate(points.reshape(-1, mesh.dimension)).reshape(
                *points.shape[:2], 1
            )
        if isinstance(v.space, TensorSpace):
            boxes = v.space.cell_boxes[cells]
            return v.evaluate(v.space.reference(boxes, points), cells=boxes)
        ref = bary if bary is not None else barycentric(mesh, cells, points)
        return v.evaluate(ref, cells=cells)

    def vertices(
        self,
        mesh: Mesh,
        target: Mesh,
        parents: Indices,
        frames: range | tuple[int, ...],
    ) -> Array:
        """Sample a plotting mesh without averaging any two broken traces."""
        components = 1 if isinstance(self.space, NURBSPatch) else self.space.components
        n = target.cells.size if self.broken else len(target.points)
        s = self.space
        out = np.empty((len(frames), n, components))
        if isinstance(s, NURBSPatch):
            for i, frame in enumerate(frames):
                field = NURBSField(s, self.coefficients[frame])
                for part in batches(n, s.local_size * mesh.dimension):
                    out[i, part] = field.evaluate(target.points[part])
            return out
        if (
            target is mesh
            and isinstance(s, Space)
            and s.family in ("H1", "L2")
            and np.array_equal(parents, np.arange(len(mesh.cells)))
        ):
            # Corners of a nodal basis can be gathered exactly. This also
            # handles cell constants, where every corner has the same slot.
            corners = np.argmax(lattice(mesh.dimension + 1, s.degree), axis=0)
            ids = s.dofs.reshape(len(s.dofs), -1, components)[:, corners]
            if self.broken:
                ids = ids.reshape(n, components)
            else:
                nodes = np.empty((n, components), dtype=np.int64)
                nodes[mesh.cells] = ids
                ids = nodes
            return np.asarray(
                self.coefficients[
                    np.asarray(frames, dtype=np.int64)[:, None, None], ids
                ]
            )
        # Each display cell has a single parent. Reuse its tabulation over
        # the entire time history, with a bounded temporary working set.
        width = target.cells.shape[1]
        work = width * s.local_size * components * mesh.dimension
        for part in batches(len(parents), work):
            cells = target.cells[part]
            x = target.points[cells]
            ids = parents[part]
            if isinstance(s, TensorSpace):
                ids = s.cell_boxes[ids]
                ref = s.reference(ids, x)
            else:
                ref = barycentric(mesh, ids, x)
            phi = s.tabulate(ref, cells=ids)
            dofs = s.dofs[ids]
            for i, frame in enumerate(frames):
                values = np.einsum("cqij,ci->cqj", phi, self.coefficients[frame, dofs])
                if self.broken:
                    out[i].reshape(-1, width, components)[part] = values
                else:
                    out[i, cells] = values
        return out


def barycentric(mesh: Mesh, cells: Indices, points: Array) -> Array:
    dx = points - mesh.points[mesh.cells[cells, 0]][:, None, :]
    weights = np.einsum("cqi,cji->cqj", dx, mesh.gradients[cells])
    weights[..., 0] += 1.0
    return np.asarray(weights)


def display_levels(m: Mesh, degree: int, frames: int, components: int) -> int:
    """Uniform dyadic subdivisions within the interactive array budget."""
    d = m.dimension
    if degree <= 1:
        return 0
    limit = min(48_000, 2_000_000 // ((d + 1) * frames * components))
    desired = (4, 2, 1)[d - 1] + int(degree >= 4)
    while desired and len(m.cells) * 2 ** (d * desired) > limit:
        desired -= 1
    return desired


def subdivide(m: Mesh, levels: int) -> tuple[Mesh, Indices]:
    """Split every simplex at edge midpoints, retaining parent-cell provenance."""
    ids = np.arange(len(m.cells), dtype=np.int64)
    if not levels:
        return m, ids
    d = m.dimension
    points, cells = m.points, m.cells
    template = np.array(
        (
            [[0, 2], [2, 1]],
            [[0, 3, 4], [1, 3, 5], [2, 4, 5], [3, 4, 5]],
            # Edge slots 4..9 are 01, 02, 03, 12, 13, 23.
            # The central octahedron is split along its 02--13 diagonal.
            [
                [0, 4, 5, 6],
                [1, 4, 7, 8],
                [2, 5, 7, 9],
                [3, 6, 8, 9],
                [5, 8, 4, 6],
                [5, 8, 6, 9],
                [5, 8, 9, 7],
                [5, 8, 7, 4],
            ],
        )[d - 1]
    )
    edges = np.array(list(combinations(range(d + 1), 2)))
    for _ in range(levels):
        both = np.sort(cells[:, edges], axis=2)
        pairs, inv = np.unique(both.reshape(-1, 2), axis=0, return_inverse=True)
        midpoints = len(points) + inv.reshape(both.shape[:2])
        points = np.vstack((points, points[pairs].mean(axis=1)))
        cells = np.column_stack((cells, midpoints))[:, template].reshape(-1, d + 1)
        ids = np.repeat(ids, len(template))
    structured = m.kind == "structured" and prod(
        len(np.unique(x)) for x in points.T
    ) == len(points)
    return Mesh(points, cells, kind="structured" if structured else "unstructured"), ids
