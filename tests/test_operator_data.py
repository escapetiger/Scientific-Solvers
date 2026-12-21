"""Data provenance, resource checks and physical validation diagnostics."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_solvers import PDEBENCH_EQUATIONS, Problem, make_mesh
from scientific_solvers.catalog import PRESETS
from scientific_solvers.lab import Grid, Source, write_dataset
from scientific_solvers.lab.data import (
    SPLITS,
    dataset_manifest,
    datasets,
    query_digest,
    synthetic_input,
)
from scientific_solvers.lab.metrics import assess_limits, moments, summarize
from scientific_solvers.lab.plans import prepare


def test_plan_round_trip() -> None:
    config = {
        "architecture": {"blocks": [{"kind": "branch"}, {"kind": "graph"}]},
        "data": {"source": "translation", "grid": {"frames": 4, "resolution": 17}},
        "samples": 20,
        "validation": 5,
        "training": {"epochs": 30},
    }
    plan = prepare(config)
    assert prepare(plan.request) == plan
    assert plan.summary["updates"] == 90
    assert plan.summary["ticks"] == 3
    assert plan.summary["vertices"] == 18
    assert plan.summary["trainable"] == plan.architecture.parameters(plan.problem, 3)
    assert plan.partitions == {"train": 20, "validation": 5}


@pytest.mark.parametrize(
    "settings",
    [
        {"samples": 1},
        {"samples": False},
        {"validation": 0},
        {"name": "\n"},
        {"problem": {"family": "poisson"}},
        {"operation": "infer"},
        {"samples": 1000, "training": {"epochs": 1000, "batch": 1}},
        {"training": {"update": "head"}},
        {"training": {"device": "auto"}},
        {"data": {"source": "local", "dataset": "../data"}},
        {"data": {"source": "translation"}, "problem": {"family": "burgers"}},
        {"data": {"grid": {"frames": 1}}},
        {"data": {"grid": {"resolution": 2**50}}},
        {"data": {"dt": 1.0e-10}},
        {"data": {"source": "unknown"}},
        {"architecture": {"width": 128, "radius": 128}},
        {"architecture": {"width": 0}},
        {"unknown": 12},
    ],
)
def test_invalid_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        prepare(settings)


@pytest.mark.parametrize("family", PDEBENCH_EQUATIONS)
def test_synthetic_partitions(family: str) -> None:
    p = Problem(family)
    mesh = make_mesh(p.bounds, 6)
    keys = {
        query_digest(
            synthetic_input(
                p, mesh, part, 0, 18, seal="locked" if part.startswith("final_") else ""
            )
        )
        for part in SPLITS
    }
    assert len(keys) == len(SPLITS)
    a = synthetic_input(p, mesh, "train", 1, 18)
    b = synthetic_input(p, mesh, "train", 1, 18)
    assert query_digest(a) == query_digest(b)
    with pytest.raises(ValueError, match="dedicated"):
        synthetic_input(p, mesh, "final_id", 0, 18)


def test_exact_periodic_translation() -> None:
    p = Problem("advection", end=1)
    grid = Grid(12, 4)
    mesh = grid.build(p)
    source = Source(grid, "translation")
    data, y = next(source.pairs(p, mesh, "train", 1))
    assert data.state is not None
    np.testing.assert_allclose(
        y[1, :-1], np.roll(data.state[:-1], 4, axis=0), atol=1e-14
    )
    np.testing.assert_allclose(y[-1], data.state, atol=1e-14)


def test_local_dataset(tmp_path: Path) -> None:
    p = Problem("advection", end=0.1)
    grid = Grid(8, 3)
    mesh = grid.build(p)
    parts = {
        part: list(
            Source(grid, "translation").pairs(
                p, mesh, part, 2, seal="lock" if part.startswith("final_") else ""
            )
        )
        for part in SPLITS
    }
    root = write_dataset(tmp_path, "small", p, grid, parts, shift="Larger inputs")
    assert datasets(tmp_path)[0]["splits"] == {k: 2 for k in SPLITS}
    with pytest.raises(ValueError, match="unused"):
        write_dataset(tmp_path, "small", p, grid, parts, shift="Larger inputs")
    with pytest.raises(ValueError, match="Repeated"):
        write_dataset(
            tmp_path, "wrong", p, grid, {"train": parts["train"], "id": parts["train"]}
        )
    config: dict[str, Any] = {
        "problem": p.to_dict(),
        "data": {"source": "local", "dataset": "small"},
        "samples": 2,
        "validation": 2,
    }
    plan = prepare(config, directory=tmp_path)
    assert plan.request["data"]["grid"] == asdict(grid)
    assert (
        plan.request["data"]["digest"] == dataset_manifest(tmp_path, "small")["digest"]
    )
    assert prepare(plan.request, directory=tmp_path) == plan
    # Planning and reading the training partition must not inspect final labels.
    (root / "final_id-1.npz").write_bytes(b"unavailable")

    def load(part: str) -> int:
        return len(
            list(
                plan.source.pairs(
                    p,
                    mesh,
                    part,
                    2,
                    directory=tmp_path,
                    seal="locked" if part.startswith("final_") else "",
                    manifest=plan.manifest,
                )
            )
        )

    assert load("train") == 2
    with pytest.raises(ValueError, match="changed"):
        load("final_id")
    with pytest.raises(ValueError, match="fewer"):
        prepare({**config, "samples": 3}, directory=tmp_path)
    other = root / "id-1.npz"
    other.unlink()
    other.symlink_to(root / "train-1.npz")
    with pytest.raises(ValueError, match="Missing"):
        load("id")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_physical_diagnostics(d: int) -> None:
    # Reference x and error (x + 1) on [0,2] x [0,1]^(d-1).
    mesh = make_mesh([(0, 2), *([(0, 1)] * (d - 1))], 4, kind="unstructured", seed=42)
    x = mesh.points[:, 0]
    y = np.column_stack((x, 0 * x))
    reference = np.stack([y, y, y])
    pred = reference.copy()
    pred[0] += 10000
    pred[1:, :, 0] += x + 1
    pred[1:, :, 1] += 3
    row = moments(mesh, pred, reference, transient=True)
    report = summarize([row, row], ["a", "b"], np.array([0.5, 1.0]))
    assert report["count"] == 2
    assert len(report["by_time"]) == 2
    assert report["overall"]["a"] == pytest.approx(
        {
            "relative_l2": np.sqrt(13 / 4),
            "rmse": np.sqrt(13 / 3),
            "mae": 2,
            "mean_bias": 2,
            "max_abs": 3,
            "integral_error": 4,
            "gradient_rmse": 1,
        }
    )
    assert report["overall"]["b"]["relative_l2"] is None
    assert report["overall"]["b"]["gradient_rmse"] == pytest.approx(0)


def test_benchmark_partitioning_and_interpolation(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    filename = "1D_Advection_Sols_beta0.1.hdf5"
    p = Problem.from_filename(filename)
    x = np.linspace(0, 1, 17)
    t = np.array([0, 0.25, 1.5, 2.0, 2.01])
    with h5py.File(tmp_path / filename, "w") as h:
        h["x-coordinate"] = x
        h["t-coordinate"] = t
        h["tensor"] = (
            np.sin(2 * np.pi * x)[None, None, :]
            + np.arange(40)[:, None, None] * 0.1
            + t[None, :-1, None]
        )
    config: dict[str, Any] = {
        "data": {
            "source": "pdebench",
            "dataset": filename,
            "grid": {"frames": 3, "resolution": 16},
        },
        "problem": p.to_dict(),
        "samples": 6,
        "validation": 3,
    }
    plan = prepare(config, directory=tmp_path)
    grid = plan.source.grid.build(p)
    indices = plan.summary["indices"]
    assert all(i % 10 < 5 for i in indices["train"])
    assert all(i % 10 == 5 for i in indices["validation"])
    assert prepare(plan.request, directory=tmp_path).request == plan.request
    pairs = list(
        plan.source.pairs(
            p, grid, "train", 6, directory=tmp_path, manifest=plan.manifest
        )
    )
    for i, (query, values) in zip(indices["train"], pairs, strict=True):
        assert query.origin is not None and query.origin.sample == i
        station = np.sin(2 * np.pi * x) + i * 0.1
        np.testing.assert_allclose(
            values[:, :, 0], station[None, :] + np.arange(3)[:, None], atol=1e-12
        )
    with pytest.raises(ValueError, match="validation trajectories"):
        prepare({**config, "validation": 5}, directory=tmp_path)
    config["data"]["seed"] = 0
    again = prepare(config, directory=tmp_path)
    assert again.summary["indices"]["train"] != indices["train"]
    assert all(i % 10 < 5 for i in again.summary["indices"]["train"])
    with h5py.File(tmp_path / filename, "r+") as h:
        h["tensor"][0, 0, 0] = 24.0
    with pytest.raises(ValueError, match="changed"):
        prepare(plan.request, directory=tmp_path)


@pytest.mark.parametrize(
    "filename",
    [
        "ReacDiff_react_Nu0.5_Rho1.0.hdf5",
        "1D_diff-sorp_NA_NA.h5",
        "unlisted.hdf5",
        "../archive.hdf5",
    ],
)
def test_benchmark_excludes_undesignated_labels(tmp_path: Path, filename: str) -> None:
    with pytest.raises(ValueError, match="designated PDEBench training"):
        prepare(
            {"data": {"source": "pdebench", "dataset": filename}}, directory=tmp_path
        )


@pytest.mark.parametrize("family", ["advection", "darcy", "3d_cfd"])
@pytest.mark.parametrize("kind", ["structured", "unstructured"])
def test_preflight_matches_generated_mesh(family: str, kind: str) -> None:
    plan = prepare(
        {
            "problem": {"family": family},
            "data": {"grid": {"kind": kind, "resolution": 5}},
        }
    )
    grid = plan.source.grid.build(plan.problem)
    assert (plan.summary["vertices"], plan.summary["cells"]) == (
        len(grid.points),
        len(grid.cells),
    )


def test_undefined_and_signed_limits() -> None:
    values = {"final_id": {"overall": {"u": {"relative_l2": None, "mean_bias": -0.5}}}}
    goal = {"field": "u", "metric": "relative_l2", "limits": {"id": 0.5}}
    assert assess_limits(values, goal)["partitions"]["id"]["status"] == "undefined"
    assert (
        assess_limits(values, {**goal, "metric": "mean_bias"})["partitions"]["id"][
            "status"
        ]
        == "met"
    )
    assert (
        assess_limits(values, {**goal, "metric": "mean_bias", "limits": {"id": 0.25}})[
            "partitions"
        ]["id"]["status"]
        == "exceeded"
    )


def _training_fixture(directory: Path, name: str) -> dict[str, Any]:
    """Miniature, analytic arrays in the catalogue's batched training formats."""
    h5py = pytest.importorskip("h5py")
    p = Problem.from_filename(name)
    shape = (5,) * len(p.bounds)
    frames = 2 if p.end else 1
    values = np.arange(10, dtype=float)[:, None] * 0.01 + np.linspace(
        0.25, 0.75, frames
    )
    tensor = np.broadcast_to(
        values.reshape(10, frames, *([1] * len(shape))), (10, frames, *shape)
    )
    with h5py.File(directory / name, "w") as h:
        for c, (a, b) in zip("xyz", p.bounds):
            h[c + "-coordinate"] = np.linspace(a, b, 5)
        if p.end:
            h["t-coordinate"] = [0.0, p.end]
        if p.family.endswith("_cfd"):
            h["density"] = tensor
            h["pressure"] = 2 * tensor
            for c in "xyz"[: len(shape)]:
                h["V" + c] = tensor * 0.1
        else:
            h["tensor"] = tensor
            if p.family == "darcy":
                h["nu"] = 3 * tensor[:, 0]
    return {
        "data": {
            "source": "pdebench",
            "dataset": name,
            "grid": {
                "resolution": 4,
                "kind": "unstructured",
                "frames": 3 if p.end else 1,
            },
        },
        "problem": p.to_dict(),
        "samples": 2,
        "validation": 1,
    }


@pytest.mark.parametrize(
    "name", [key for key, entry in PRESETS.items() if entry.split == "train"]
)
def test_training_archive_contracts(tmp_path: Path, name: str) -> None:
    plan = prepare(_training_fixture(tmp_path, name), directory=tmp_path)
    p, grid = plan.problem, plan.source.grid
    mesh = grid.build(p)
    inputs, labels = next(
        plan.source.pairs(
            p, mesh, "validation", 1, directory=tmp_path, manifest=plan.manifest
        )
    )
    assert inputs.origin is not None and inputs.origin.sample == 5
    assert labels.shape == (grid.frames, len(mesh.points), len(p.equation.fields))
    np.testing.assert_allclose(
        labels[:, :, 0].mean(axis=1), np.linspace(0.30, 0.80, grid.frames)
    )
    if p.family.endswith("_cfd"):
        np.testing.assert_allclose(labels[:, :, -1], 2 * labels[:, :, 0])
    if p.family == "darcy":
        assert inputs.permeability is not None
        np.testing.assert_allclose(inputs.permeability, 0.9)


@pytest.mark.parametrize(
    "family,field", [("darcy", "nu"), ("3d_cfd", "Vz"), ("1d_cfd", "x-coordinate")]
)
def test_training_header_rejects_inconsistent_shapes(
    tmp_path: Path, family: str, field: str
) -> None:
    h5py = pytest.importorskip("h5py")
    filename = next(
        key
        for key, entry in PRESETS.items()
        if entry.split == "train" and entry.family == family
    )
    config = _training_fixture(tmp_path, filename)
    with h5py.File(tmp_path / filename, "r+") as h:
        mismatch = h[field][:-1]
        del h[field]
        h[field] = mismatch
    with pytest.raises(ValueError, match="Darcy|axes|gas fields"):
        prepare(config, directory=tmp_path)
