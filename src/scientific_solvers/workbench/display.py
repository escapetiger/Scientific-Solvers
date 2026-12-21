"""Prepare the same field views for files, notebooks and HTTP responses."""

import csv
import io
from dataclasses import asdict
from math import comb
from pathlib import Path

import numpy as np

from .. import basics
from .._codec import encode
from ..comparison import MatchedFields
from ..discretizations import canonical_method
from ..fem import NURBSPatch, TensorSpace
from ..fem.spaces import opposite
from ..mesh import Indices, Mesh
from ..representation import Native
from ..solution import Solution
from ..studies import Record
from ..studies.catalogue import max_degree


def mesh_fields(m: Mesh) -> Record:
    return {
        "points": m.points.tolist(),
        "cells": m.cells.tolist(),
        "kind": m.kind,
        "bounds": m.bounds,
        "fingerprint": m.fingerprint,
    }


def field_csv(sol: Solution) -> bytes:
    stream = io.StringIO()
    writer = csv.writer(stream)
    m, values, factor = sol.visualization()
    extra_names, extra = sol.auxiliary(m, factor)
    dg = sol.broken
    if extra_names == ("indicator",):
        # Represent the discontinuous estimator without vertex averaging.
        values = values[:, m.cells.ravel()]
        extra = np.repeat(extra, m.dimension + 1, axis=0)
        dg = True
    writer.writerow(
        [
            "frame",
            "time",
            "vertex",
            "cell",
            "local",
            *"xyz"[: m.dimension],
            *sol.fields,
            *extra_names,
        ]
    )
    nodes: list[int] = m.cells.ravel().tolist() if dg else list(range(len(m.points)))
    for i, frame in enumerate(values):
        for j, vertex in enumerate(nodes):
            cell, local = divmod(j, m.dimension + 1) if dg else ("", "")
            writer.writerow(
                [
                    i,
                    sol.times[i],
                    vertex,
                    cell,
                    local,
                    *m.points[vertex],
                    *frame[j],
                    *(extra[j] if extra_names else ()),
                ]
            )
    return stream.getvalue().encode()


def _facet_masks(display: Mesh, factor: int, owners: Indices) -> list[int]:
    """Mark the facets between different original elements."""
    f = display.faces
    partitions = np.repeat(owners, factor**display.dimension)
    external = (f.right < 0) | (partitions[f.right] != partitions[f.left])
    masks = np.zeros(len(display.cells), dtype=np.int64)
    for cells, nodes in ((f.left, f.left_nodes), (f.right, f.right_nodes)):
        idx = external & (cells >= 0)
        np.bitwise_or.at(masks, cells[idx], 1 << opposite(nodes[idx]))
    return masks.tolist()


def _box_owners(mesh: Mesh, sampling: Mesh) -> Indices:
    """Assign each observation simplex to a box or a nonempty knot span."""
    axes = [np.unique(axis) for axis in mesh.points.T]
    slots = np.stack(
        [
            np.clip(np.searchsorted(axis, x, side="right") - 1, 0, len(axis) - 2)
            for axis, x in zip(axes, sampling.centers.T, strict=True)
        ]
    )
    return np.asarray(np.ravel_multi_index(slots, tuple(len(a) - 1 for a in axes)))


def _display_mesh(
    display: Mesh, factor: int, solution: Solution | None = None
) -> Record:
    """Identify solver facets, excluding diagonals and display subdivisions."""
    description = mesh_fields(display)
    n = len(display.cells) // factor**display.dimension
    owners = np.arange(n)
    if solution is not None and solution.native:
        space = solution.native.space
        if isinstance(space, (NURBSPatch, TensorSpace)):
            owners = (
                space.cell_boxes
                if isinstance(space, TensorSpace)
                else _box_owners(solution.mesh, solution.mesh)
            )
            description["elements"] = owners.tolist()
    if factor > 1 or "elements" in description:
        description["facets"] = _facet_masks(display, factor, owners)
    return description


def comparison_mesh(matched: MatchedFields) -> Record:
    """Keep distinct box and simplex outlines on the shared plotting mesh."""
    result = _display_mesh(matched.mesh, matched.subdivisions)
    boxes = [
        (name, s)
        for name, s in zip(matched.names, matched.results, strict=True)
        if s.native and isinstance(s.native.space, (TensorSpace, NURBSPatch))
    ]
    if boxes and matched.mesh.dimension > 1:
        owners = _box_owners(boxes[0][1].mesh, matched.integration_mesh)
        result["boxes"] = {
            "methods": [name for name, _ in boxes],
            "elements": owners.tolist(),
            "facets": _facet_masks(matched.mesh, matched.subdivisions, owners),
        }
    return result


def _probes(native: Native | None, mesh: Mesh) -> Record:
    if native is None or native.polynomial_degree <= 1:
        return {}
    probe = native.probe_geometry(mesh)
    probe["samples"] = [
        native.probe_samples(mesh, i).tolist() for i in range(len(native.coefficients))
    ]
    return {"probe": probe}


def reference_data(sol: Solution) -> Record:
    """Closed-form parameters for exact resampling, including between plot nodes."""
    if not basics.has_reference(sol.problem):
        return {}
    return {
        "reference": [
            [asdict(v) for v in basics.modes(sol.problem, float(t))] for t in sol.times
        ]
    }


def field_data(sol: Solution, *, reference: bool = True) -> Record:
    """Read-only display samples, native probes and optional analytic modes."""
    mesh, values, factor = sol.visualization()
    result = {
        **sol.metadata(),
        **(reference_data(sol) if reference else {}),
        "mesh": _display_mesh(mesh, factor, sol),
        "times": sol.times.tolist(),
        "values": values.tolist(),
        "sampling": "dg" if sol.broken else "node",
    }
    if sol.native is not None:
        result["subdivisions"] = factor
        result.update(_probes(sol.native, sol.mesh))
        names, extra = sol.auxiliary(mesh, factor)
        if names:
            flux = sol.native.flux
            result["auxiliary"] = {
                "fields": names,
                "sampling": "dg" if flux else "cell",
                "values": [extra.tolist()],
                **(
                    _probes(Native(flux.space, flux.coefficients[None]), sol.mesh)
                    if flux
                    else {}
                ),
            }
    return result


def save_view(solution: Solution, path: str | Path) -> None:
    """Save a standalone JSON field for Open in the local workbench.

    NPZ remains the lossless format for numerical reuse. The viewer needs
    sampled traces and polynomial data, with bounded mesh and history sizes.
    """
    target = Path(path)
    if target.suffix.lower() != ".json":
        raise ValueError("Choose a .json file for the workbench view.")
    mesh, native = solution.mesh, solution.native
    if (
        len(solution.times) > 201
        or solution.values.size > 2_000_000
        or len(mesh.points) > 50_000
        or len(mesh.cells) > 80_000
    ):
        raise ValueError("Reduce the mesh or saved frames for a workbench view.")
    if native is not None:
        family = solution.problem.family
        method = canonical_method(family, solution.method)
        if not native.lobatto and int(solution.diagnostics["degree"]) > max_degree(
            family, method
        ):
            raise ValueError(
                "Choose a supported workbench degree or keep the native NPZ."
            )
        degree = native.polynomial_degree
        if native.flux:
            degree = native.flux.space.degree * (
                mesh.dimension if isinstance(native.flux.space, TensorSpace) else 1
            )
        samples = (
            len(mesh.cells)
            * comb(degree + mesh.dimension, mesh.dimension)
            * len(solution.times)
        )
        if (
            samples * (mesh.dimension if native.flux else len(solution.fields))
            > 2_000_000
        ):
            raise ValueError(
                "Reduce the degree, mesh or saved frames for workbench probes."
            )
    view = field_data(solution)
    if len(view["mesh"]["points"]) > 50_000 or len(view["mesh"]["cells"]) > 80_000:
        raise ValueError("Reduce the display mesh for a workbench view.")
    raw = encode(view)
    if len(raw) > 64_000_000:
        raise ValueError(
            "The workbench can open field JSON up to 64 MB. Save fewer frames or use NPZ."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(raw)
