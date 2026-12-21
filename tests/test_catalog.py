"""Exact published file membership and closed physical contracts."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from typing import Any

import pytest

from scientific_solvers import EQUATIONS, MESHES, METHODS, PRESETS, Problem
from scientific_solvers.neural.field import signature


def test_exact_published_filenames_and_families() -> None:
    normalized = "".join(f"{p.family}\t{k}\n" for k, p in sorted(PRESETS.items()))
    # Digest computed independently from the pinned CSV's PDE and Filename columns.
    assert (
        sha256(normalized.encode()).hexdigest()
        == "3f195726538057ef4351caeb6e3f2d0c1215cb30580060965796fc75a9f36acc"
    )
    paths = "".join(sorted(p.relative_path + "\n" for p in PRESETS.values()))
    assert (
        sha256(paths.encode()).hexdigest()
        == "d53c9550f4b8349c16045f5b146f7f141c6ccca12f46b879fef701dd8d380f0c"
    )
    assert len({signature(Problem.from_filename(k)) for k in PRESETS}) == 85
    assert Counter(p.family for p in PRESETS.values()) == {
        "advection": 8,
        "burgers": 12,
        "1d_cfd": 12,
        "1d_reacdiff": 36,
        "diff_sorp": 1,
        "darcy": 5,
        "2d_reacdiff": 1,
        "ns_incom": 274,
        "swe": 1,
        "2d_cfd": 17,
        "3d_cfd": 8,
    }
    assert Counter(p.split for p in PRESETS.values()) == {
        "train": 57,
        "test": 41,
        "unspecified": 277,
    }
    assert "ns_incom_inhom_2d_512-49.h5" not in PRESETS
    assert set(METHODS) == {"cg", "dg", "neural", "noem"}
    assert set(MESHES) == {"structured", "unstructured"}
    assert set(EQUATIONS) == {p.family for p in PRESETS.values()}


def test_preset_physics_and_domains() -> None:
    assert Problem.from_filename("Sod6.hdf5").end == 2.0
    assert Problem.from_filename("Sod3.hdf5").end == 0.012
    assert Problem.from_filename("BlastWave.hdf5").bounds == ((-1.0, 1.0),) * 3
    kh = Problem.from_filename("KH_M01_dk10_Re1e3.hdf5")
    assert kh.parameters["mach"] == 0.1 and kh.parameters["ratio"] == 10
    assert kh.periodic == (0,) and kh.end == 5.0
    r = Problem.from_filename("ReacDiff_react_Nu10.0_Rho5.0.hdf5")
    assert r.parameters["rho"] == 5.0 and r.parameters["nu"] == 10.0
    values = {"nu": 0.02}
    p = Problem("burgers", parameters=values)
    values["nu"] = 0.4
    assert p.parameters["nu"] == 0.02
    assert replace(p, seed=9).parameters == p.parameters


@pytest.mark.parametrize(
    "params",
    [
        dict(family="unknown"),
        dict(family="advection", preset="Sod1.hdf5"),
        dict(family="1d_cfd", parameters={"gamma": 1.0}),
        dict(family="2d_cfd", parameters={"eta": -0.1}),
        dict(family="darcy", end=1.0),
        dict(family="swe", end=0.0),
        dict(family="diff_sorp", parameters={"porosity": 0}),
        dict(family="burgers", seed=True),
        dict(family="darcy", parameters={"low": 3.0}),
        dict(family="2d_reacdiff", bounds=[[0.0, 1.0]]),
        dict(family="advection", parameters={"nu": 1}),
        dict(family="ns_incom", boundary="outflow"),
        dict(family="3d_cfd", parameters={"gamma": float("inf")}),
    ],
)
def test_invalid_physics(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Problem(**params)
