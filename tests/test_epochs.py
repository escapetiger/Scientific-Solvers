"""Verification of mixed networks, portable inference and optimization state."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_solvers import (
    Architecture,
    Block,
    FieldNetwork,
    Inputs,
    Mesh,
    Problem,
    Training,
    fit_epochs,
    fit_pairs,
    make_mesh,
    solve,
)
from scientific_solvers.mesh import Array
from scientific_solvers.neural.architecture import harmonics, neighborhood
from scientific_solvers.neural.field import _features
from scientific_solvers.training import _example


def _dataset(p: Problem, m: Mesh) -> list[tuple[Inputs, Array]]:
    rng = np.random.default_rng(130)
    data = [_example(p, m, rng) for _ in range(8)]
    return [(a, solve(p, m, method="cg", inputs=a, frames=4).values) for a in data]


def mixed() -> Architecture:
    return Architecture(
        (
            Block("graph", "tanh", 0.3),
            Block("branch", "gelu"),
            Block("fourier", "silu"),
            Block("pointwise", "relu", 0.1),
            Block("graph", "linear"),
            Block("branch"),
            Block("fourier"),
        ),
        width=6,
        radius=2,
        rank=5,
    )


@pytest.mark.parametrize("d", [1, 2, 3])
def test_message_weights(d: int) -> None:
    mesh = make_mesh([(0.0, 1.0)] * d, 4, kind="unstructured", seed=7)
    axes = tuple(range(d))
    w = neighborhood(mesh, axes)
    n = len(mesh.points)
    assert w.shape == (n * (d + 1), n)
    np.testing.assert_allclose((w @ np.ones(n))[:: d + 1], 1.0)
    ids = mesh.identify(axes)
    result = (w @ mesh.points).reshape(n, d + 1, d)
    for i in range(len(set(ids))):
        a = result[ids == i]
        np.testing.assert_allclose(a, np.broadcast_to(a[0], a.shape))
    assert len(harmonics(d, 1)) == d + 1


@pytest.mark.parametrize("family", ["advection", "darcy", "swe", "3d_cfd"])
def test_mixed_network(family: str, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    p = Problem(family, end=0.0 if family == "darcy" else 0.01)
    d = len(p.bounds)
    mesh = make_mesh(p.bounds, 4, kind="unstructured", seed=3)
    data = _dataset(p, mesh)
    stack = mixed()
    assert Architecture.from_dict(stack.to_dict()) == stack
    history = list(
        fit_epochs(
            p,
            mesh,
            data[:6],
            data[6:],
            architecture=stack,
            options=Training(epochs=2, batch=4),
        )
    )
    assert len(history) == 3
    cp = history[-1]
    expected = np.stack([_features(p, mesh, a) for a, _ in data[:6]]).mean(axis=(0, 1))
    np.testing.assert_allclose(cp.model.center, expected)
    assert cp.row["updates"] == 4
    assert stack.parameters(p, 3 if p.end else 1) == sum(
        w.size for w in cp.model.weights.values()
    )
    fp = tmp_path / "mixed.npz"
    cp.model.save(fp)
    restored = FieldNetwork.load(fp, expected=cp.model.fingerprint)
    assert restored.blueprint == stack
    assert all(not a.flags.writeable for a in restored.weights.values())
    query = make_mesh(p.bounds, 6)
    result = solve(p, query, method="neural", operator=restored, frames=5)
    assert result.values.shape == (5 if p.end else 1, 7**d, len(p.equation.fields))
    assert result.diagnostics["operator"] == restored.fingerprint
    prepared = restored.on_mesh(query)
    repeated = solve(p, query, method="neural", operator=prepared, frames=5)
    np.testing.assert_array_equal(result.values, repeated.values)
    with pytest.raises(ValueError, match="original mesh"):
        solve(p, mesh, method="neural", operator=prepared, frames=5)
    changed = replace(
        restored, architecture=replace(stack, blocks=tuple(reversed(stack.blocks)))
    )
    assert changed.fingerprint != restored.fingerprint
    with pytest.raises(ValueError, match="architecture"):
        replace(restored, extras={})


@pytest.mark.parametrize(
    "optimizer,objective,schedule",
    [
        ("adam", "huber", "step"),
        ("sgd", "mae", "constant"),
        ("adamw", "relative", "cosine"),
    ],
)
def test_resume(optimizer: str, objective: str, schedule: str) -> None:
    pytest.importorskip("torch")
    p = Problem("advection", end=0.05)
    mesh = make_mesh(p.bounds, 16)
    pairs = _dataset(p, mesh)
    opts = Training(
        epochs=4, batch=3, optimizer=optimizer, objective=objective, schedule=schedule
    )
    stack = mixed()
    a = list(
        fit_epochs(p, mesh, pairs[:6], pairs[6:], architecture=stack, options=opts)
    )
    b = list(
        fit_epochs(
            p, mesh, pairs[:6], pairs[6:], architecture=stack, options=opts, resume=a[2]
        )
    )
    assert [v.row for v in b] == [v.row for v in a[3:]]
    assert a[-1].model.fingerprint == b[-1].model.fingerprint
    assert a[-1].best_epoch == int(np.argmin([v.row["validation"] for v in a]))
    with pytest.raises(ValueError, match="Resume"):
        list(
            fit_epochs(
                p,
                mesh,
                pairs[:6],
                pairs[6:],
                architecture=stack,
                options=replace(opts, rate=0.01),
                resume=a[2],
            )
        )
    with pytest.raises(ValueError, match="optimizer state"):
        list(
            fit_epochs(
                p,
                mesh,
                pairs[:6],
                pairs[6:],
                architecture=stack,
                options=opts,
                resume=replace(a[2], moments={}),
            )
        )
    with pytest.raises(ValueError, match="overlap"):
        list(
            fit_epochs(p, mesh, pairs[:6], pairs[4:], architecture=stack, options=opts)
        )


def test_tune_legacy() -> None:
    pytest.importorskip("torch")
    p = Problem("advection", end=0.05)
    mesh = make_mesh(p.bounds, 16)
    pairs = _dataset(p, mesh)
    initial = fit_pairs(p, mesh, pairs[:6], width=8, layers=2, modes=3, iterations=3)
    opts = Training(epochs=2, update="head")
    history = list(
        fit_epochs(
            p,
            mesh,
            pairs[:6],
            pairs[6:],
            architecture=initial.blueprint,
            options=opts,
            initial=initial,
        )
    )
    model = history[-1].model
    for k, v in model.weights.items():
        assert np.array_equal(v, initial.weights[k]) == (not k.startswith("head"))
    np.testing.assert_array_equal(model.center, initial.center)
    with pytest.raises(ValueError, match="Readout"):
        list(fit_epochs(p, mesh, pairs[:6], pairs[6:], options=opts))
    with pytest.raises(ValueError, match="Warm starts"):
        list(fit_epochs(p, mesh, pairs[:6], pairs[6:], options=opts, initial=initial))


def test_configuration_checks() -> None:
    invalid: dict[str, Any]
    args: dict[str, Any]
    for invalid in (
        {"blocks": []},
        {"blocks": [{"kind": "pointwise"}]},
        {"blocks": [{"kind": "graph", "skip": True}]},
        {"blocks": [{"kind": "graph"}], "radius": 2},
        {"blocks": [{"kind": "fourier", "activation": "code"}]},
        {"blocks": [{"kind": "bad"}]},
        {"width": False},
        {"width": 129},
        {"rank": 12},
    ):
        with pytest.raises(ValueError):
            Architecture.from_dict(invalid)
    for args in (
        {"epochs": False},
        {"rate": 0.0},
        {"decay": -1},
        {"optimizer": "none"},
        {"seed": 2**32},
        {"batch": 0},
        {"objective": "none"},
        {"device": "mps"},
    ):
        with pytest.raises(ValueError):
            Training(**args)
