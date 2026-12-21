"""Detached finite-element fields and observations in physical coordinates."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .catalog import EQUATIONS
from .discretizations import FEM_METHODS, canonical_method
from .fem import Field, NURBSField, TensorSpace
from .mesh import Array, Mesh, frozen, real
from .problems import Problem
from .representation import Native, display_levels, subdivide
from .sampling import grid_values, locate

type Diagnostics = dict[str, int | float | str]


@dataclass(frozen=True, slots=True, eq=False)
class Solution:
    """Primitive values [frame, node, component] with explicit DG traces.

    For DG, node = cell * (dimension + 1) + local_vertex. For continuous
    output each physical vertex occurs once, including periodic endpoints.
    """

    problem: Problem
    mesh: Mesh
    method: str
    times: Array
    values: Array
    diagnostics: Mapping[str, int | float | str] = field(default_factory=dict)
    native: Native | None = None

    def __post_init__(self) -> None:
        method = canonical_method(self.problem.family, self.method)
        if self.mesh.bounds != self.problem.bounds:
            raise ValueError("Invalid solution method or mesh.")
        # Vertex-only field/1 archives store linear CG and DG directly.
        linear = (
            self.method in ("cg", "dg")
            and self.problem.family in EQUATIONS
            and self.diagnostics.get("degree", 1) == 1
        )
        if (method in FEM_METHODS) != (self.native is not None) and not linear:
            raise ValueError("This formulation requires matching native coefficients.")
        times = real(self.times, "observation times")
        values = real(self.values, "solution")
        n = self.mesh.cells.size if self.broken else len(self.mesh.points)
        if (
            times.ndim != 1
            or not len(times)
            or times[0] != 0
            or times[-1] != self.problem.end
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Inconsistent observation times.")
        if values.shape != (len(times), n, len(self.problem.equation.fields)):
            raise ValueError("Unexpected solution dimensions.")
        if self.native is not None:
            v = self.native
            if len(v.coefficients) != len(times) or "degree" not in self.diagnostics:
                raise ValueError("Native field history or degree is missing.")
            degree = self.diagnostics["degree"]
            if type(degree) is not int:
                raise ValueError("Expected an integer polynomial degree.")
            v.check(self.problem, self.mesh, self.method, degree)
        object.__setattr__(self, "times", frozen(times))
        object.__setattr__(self, "values", frozen(values))
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics))
        )

    @property
    def broken(self) -> bool:
        return self.method == "dg" or (self.native is not None and self.native.broken)

    def finite_element(self, frame: int = -1) -> Field | NURBSField:
        """Recover the native high-order field, including discontinuous DOFs."""
        if self.native is None:
            raise ValueError("This path stores its field directly at vertices.")
        return self.native.field(frame)

    def visualization(self, frame: int | None = None) -> tuple[Mesh, Array, int]:
        """Display samples and subdivisions per original edge. NPZ retains all coefficients."""
        v = self.native
        frames = range(len(self.times)) if frame is None else (frame,)
        levels = (
            0
            if v is None
            else display_levels(
                self.mesh,
                max(
                    v.polynomial_degree,
                    v.flux.space.degree
                    * (
                        self.mesh.dimension
                        if isinstance(v.flux.space, TensorSpace)
                        else 1
                    )
                    if v.flux
                    else 0,
                ),
                len(frames),
                max(len(self.fields), self.mesh.dimension if v.flux else 1),
            )
        )
        if v is None or not levels:
            return self.mesh, self.values if frame is None else self.values[[frame]], 1
        refined, parents = subdivide(self.mesh, levels)
        return refined, v.vertices(self.mesh, refined, parents, frames), 2**levels

    def auxiliary(
        self, display: Mesh, subdivisions: int
    ) -> tuple[tuple[str, ...], Array]:
        """Steady flux at each display cell vertex, or one DPG indicator per cell."""
        v = self.native
        if v is not None:
            repeats = subdivisions**self.mesh.dimension
            if len(display.cells) != repeats * len(self.mesh.cells):
                raise ValueError(
                    "Use the mesh and subdivision count from visualization()."
                )
            if v.flux:
                parents = np.arange(len(display.cells)) // repeats
                flux = Native(v.flux.space, v.flux.coefficients[None])
                names = tuple("q" + axis for axis in "xyz"[: self.mesh.dimension])
                return names, flux.vertices(self.mesh, display, parents, (0,))[0]
            if v.indicators is not None:
                return ("indicator",), np.repeat(v.indicators, repeats)[:, None]
        return (), np.empty((0, 0))

    @property
    def fields(self) -> tuple[str, ...]:
        return self.problem.equation.fields

    def field(self, name: str, frame: int = -1) -> Array:
        return self.values[frame, :, self.fields.index(name)]

    def local(self, name: str, frame: int = -1) -> Array:
        """Coarse samples indexed by cell and local vertex, retaining both traces."""
        values = self.field(name, frame)
        return (
            values.reshape(self.mesh.cells.shape)
            if self.broken
            else values[self.mesh.cells]
        )

    def integral(self, name: str, frame: int = -1) -> float:
        if self.native is not None:
            return float(self.native.field(frame).integral()[self.fields.index(name)])
        return float(self.mesh.volumes @ self.local(name, frame).mean(axis=1))

    def at(
        self, point: ArrayLike, *, frame: int = -1, cell: int | None = None
    ) -> Array:
        """Interpolate at a point. Select a side explicitly at a DG interface."""
        mesh = self.mesh
        if (
            self.native is not None
            and isinstance(self.native.space, TensorSpace)
            and cell is None
        ):
            # Sampling diagonals are interior to the same Cartesian element.
            return self.finite_element(frame).at(point)
        idx, weights = locate(mesh, point, cell=cell, broken=self.broken)
        if self.native is not None:
            field = self.native.field(frame)
            if isinstance(field, NURBSField):
                return np.asarray(field.evaluate(real(point, "point")[None])[0])
            if isinstance(field.space, TensorSpace):
                return field.at(point, cell=int(field.space.cell_boxes[idx]))
            return field.at(point, cell=idx)
        nodes = (
            idx * (mesh.dimension + 1) + np.arange(mesh.dimension + 1)
            if self.broken
            else mesh.cells[idx]
        )
        out: Array = weights @ self.values[frame, nodes]
        return out

    def on_grid(self, axes: Sequence[ArrayLike], *, frame: int = -1) -> Array:
        """Sample one frame in x, y, z, component order, omitting unused axes.

        At interfaces return the arithmetic mean of incident DG traces. Use
        at(point, cell=...) to select one side. The output is a detached array.
        """
        if self.native is not None:
            field = self.native.field(frame)
            if isinstance(field, Field):
                return field.on_grid(axes)
            from .sampling import _check_grid

            grid = _check_grid(self.mesh, axes)
            shape = tuple(len(a) for a in grid)
            points = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(
                -1, len(axes)
            )
            return field.evaluate(points).reshape(*shape, 1)
        local = self.values[frame]
        if self.broken:
            local = local.reshape(*self.mesh.cells.shape, len(self.fields))
        else:
            local = local[self.mesh.cells]
        return grid_values(self.mesh, local, axes)

    def metadata(self) -> dict[str, object]:
        return {
            "format": "scientific-solvers/field/1"
            if self.native is None
            else "scientific-solvers/field/3"
            if self.native.lobatto
            else "scientific-solvers/field/2",
            "problem": self.problem.to_dict(),
            "kind": self.mesh.kind,
            "mesh": self.mesh.fingerprint,
            "method": self.method,
            "fields": list(self.fields),
            "diagnostics": dict(self.diagnostics),
        }

    def save(self, path: Path | str) -> None:
        """Write a data-only NPZ. Include connectivity and all discontinuous values."""
        with Path(path).open("wb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                metadata=json.dumps(self.metadata(), allow_nan=False),
                times=self.times,
                values=self.values,
                points=self.mesh.points,
                cells=self.mesh.cells,
                **(self.native.arrays() if self.native is not None else {}),
            )

    @classmethod
    def load(cls, path: Path | str) -> Solution:
        with np.load(path, allow_pickle=False) as data:
            required = {"metadata", "times", "values", "points", "cells"}
            if not required.issubset(data.files):
                raise ValueError("Missing arrays in solution archive.")
            info = json.loads(str(data["metadata"]))
            if not isinstance(info, dict) or info.get("format") not in (
                "scientific-solvers/field/1",
                "scientific-solvers/field/2",
                "scientific-solvers/field/3",
            ):
                raise ValueError("Unknown solution format.")
            if (
                not {"problem", "fields", "kind", "mesh"}.issubset(info)
                or not isinstance(info.get("method"), str)
                or not isinstance(info["problem"], dict)
                or not isinstance(info.get("diagnostics"), dict)
            ):
                raise ValueError("Invalid solution metadata.")
            mesh = Mesh(data["points"], data["cells"], kind=info["kind"])
            try:
                p = Problem(**info["problem"])
            except (TypeError, KeyError) as exc:
                raise ValueError("Inconsistent solution problem data.") from exc
            if (
                mesh.fingerprint != info["mesh"]
                or list(p.equation.fields) != info["fields"]
            ):
                raise ValueError("Inconsistent solution metadata.")
            native = None
            times = data["times"]
            values = data["values"]
            if info["format"] != "scientific-solvers/field/1":
                try:
                    native = Native.restore(
                        data,
                        info["method"],
                        p,
                        mesh,
                        info["diagnostics"]["degree"],
                        lobatto=info["format"] == "scientific-solvers/field/3",
                    )
                except KeyError as exc:
                    raise ValueError("Missing native finite element data.") from exc
                if (
                    times.shape != (len(native.coefficients),)
                    or values.ndim != 3
                    or values.shape[0] != len(times)
                ):
                    raise ValueError("Native history and observation times disagree.")
                expected = native.vertices(
                    mesh,
                    mesh,
                    np.arange(len(mesh.cells)),
                    range(len(native.coefficients)),
                )
                if values.shape != expected.shape or not np.allclose(
                    values, expected, rtol=1.0e-12, atol=1.0e-13
                ):
                    raise ValueError("Native coefficients and coarse samples disagree.")
            return cls(
                p,
                mesh,
                info["method"],
                times,
                values,
                info["diagnostics"],
                native,
            )

    def write_vtu(self, path: Path | str, *, frame: int = -1) -> None:
        import meshio

        display, values, subdivisions = self.visualization(frame)
        names, extra = self.auxiliary(display, subdivisions)
        point_data = {k: values[0, :, j] for j, k in enumerate(self.fields)}
        cell_data = {}
        if names == ("indicator",):
            cell_data["indicator"] = [extra[:, 0]]
        else:
            point_data.update({k: extra[:, j] for j, k in enumerate(names)})
        points, cells = display.points, display.cells
        if self.broken:
            points = points[cells.ravel()]
            cells = np.arange(cells.size, dtype=np.int64).reshape(cells.shape)
        kind = ("line", "triangle", "tetra")[self.mesh.dimension - 1]
        meshio.write_points_cells(
            path,
            np.pad(points, ((0, 0), (0, 3 - self.mesh.dimension))),
            [(kind, cells)],
            point_data=point_data,
            cell_data=cell_data,
        )
