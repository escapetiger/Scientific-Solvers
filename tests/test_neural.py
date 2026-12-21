"""Supervised training, detached prediction and neural-element verification."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scientific_solvers import (
    EQUATIONS,
    MESHES,
    FieldNetwork,
    Inputs,
    Problem,
    fit_element,
    fit_operator,
    fit_pairs,
    initial_fields,
    make_mesh,
    solve,
)
from scientific_solvers.neural.field import signature


def test_core_does_not_import_optional_packages() -> None:
    program = """
import sys
from scientific_solvers import Problem, make_mesh, solve, fit_element
p = Problem('advection', end=0.1)
for method, operator in (('cg', None), ('dg', None), ('noem', fit_element())):
    solve(p, make_mesh(p.bounds, 8), method=method, operator=operator)
assert not {'torch', 'meshio', 'h5py'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-B", "-c", program], check=True)


def test_learned_dirichlet_response_on_new_loads() -> None:
    a = fit_element()
    assert a.fingerprint == fit_element().fingerprint
    assert a.fingerprint != fit_element(seed=5).fingerprint
    x = np.linspace(-0.985, 0.985, 2049)
    forms = np.tile(np.eye(2), (len(x), 1, 1))
    forms[:, 0, 1] = forms[:, 1, 0] = x
    rhs = np.random.default_rng(14007).normal(size=(len(x), 2, 4))
    with patch.object(np.linalg, "solve", side_effect=AssertionError):
        response = a.response(x)
        actual = response @ rhs
    np.testing.assert_allclose(forms @ actual, rhs, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(response, response.transpose(0, 2, 1))
    assert np.min(np.linalg.eigvalsh(response)) > 0
    with pytest.raises(ValueError, match="outside"):
        a.response(np.array([0.989]))
    with pytest.raises(ValueError, match="positive definite"):
        replace(a, readout=-a.readout).response(x)


def test_model_key_describes_physics() -> None:
    p = Problem("advection", seed=15)
    assert signature(p) == signature(replace(p, seed=40))
    assert signature(p) != signature(replace(p, end=p.end * 0.5))
    assert signature(p) != signature(replace(p, parameters={"beta": 7.5}))


@pytest.mark.parametrize("family", EQUATIONS)
def test_fourier_operator_export_and_cross_mesh_prediction(
    family: str, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    p = Problem(family)
    if p.end:
        p = replace(p, end=0.002 * p.end)
    n = (12, 6, 4)[p.equation.dimension - 1]
    mesh = make_mesh(p.bounds, n)
    state = torch.get_rng_state()
    fractions: list[float] = []
    model = fit_operator(
        p,
        mesh,
        samples=3,
        frames=3,
        layers=2,
        width=4,
        modes=1,
        iterations=3,
        progress=lambda _, value, __: fractions.append(value),
    )
    assert fractions == sorted(fractions) and fractions[-1] == 1
    assert torch.equal(torch.get_rng_state(), state)
    file = tmp_path / "field.npz"
    model.save(file)
    frozen = FieldNetwork.load(file, expected=model.fingerprint)
    assert not frozen.spectrum.flags.writeable
    with pytest.raises(ValueError, match="fingerprint"):
        FieldNetwork.load(file, expected="0" * 64)
    for kind in MESHES:
        query = replace(p, seed=521)
        other = make_mesh(p.bounds, n + 2, kind=kind, seed=3)
        data = initial_fields(query, other)
        with patch("scientific_solvers.solve.evolve", side_effect=AssertionError):
            a = solve(
                query, other, inputs=data, method="neural", operator=model, frames=6
            )
            b = solve(
                query, other, inputs=data, method="neural", operator=frozen, frames=6
            )
        assert a.diagnostics["steps"] == 0
        assert np.isfinite(a.values).all()
        assert a.values.shape == (
            6 if p.end else 1,
            len(other.points),
            len(p.equation.fields),
        )
        np.testing.assert_array_equal(a.values, b.values)
        if family in ("advection", "burgers") or family.endswith("_cfd"):
            from scientific_solvers.inputs import conserved

            def totals(frame: int) -> list[float]:
                local = conserved(query, a.values[frame])[other.cells]
                return list(other.volumes @ local.mean(axis=1))

            for j in range(1, len(a.times)):
                np.testing.assert_allclose(
                    totals(j), totals(0), rtol=2.0e-12, atol=2.0e-12
                )
        if family.endswith("_cfd"):
            assert data.state is not None
            scale = np.ones(data.state.shape[1])
            scale[[0, -1]] = 7.5
            rescaled = solve(
                query,
                other,
                inputs=Inputs(data.state * scale),
                method="neural",
                operator=frozen,
                frames=6,
            )
            np.testing.assert_allclose(
                rescaled.values, a.values * scale, rtol=2e-10, atol=2e-10
            )
        if data.state is not None:
            expected = data.state.copy()
            if family == "diff_sorp":
                expected[other.points[:, 0] == query.bounds[0][0], 0] = (
                    query.parameters["inlet"]
                )
            np.testing.assert_array_equal(
                a.values[0, :, : data.state.shape[1]], expected
            )
        else:
            assert np.all(
                a.values[:, other.boundary_nodes] == p.parameters["boundary_value"]
            )


def test_invalid_training_and_uses(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    p = Problem("advection", profile="sine", end=0.02)
    mesh = make_mesh(p.bounds, 12)
    sample = initial_fields(p, mesh)
    target = solve(p, mesh, inputs=sample, frames=2).values
    pairs = [(sample, target)] * 2
    with pytest.raises(ValueError, match="shape"):
        fit_pairs(p, mesh, [(sample, target[0])] * 2)
    with pytest.raises(ValueError, match="pairs"):
        fit_pairs(p, mesh, pairs[:1])
    with pytest.raises(ValueError, match="CPU"):
        fit_pairs(p, mesh, pairs, device="unavailable")
    model = fit_pairs(p, mesh, pairs, iterations=2)
    with pytest.raises(ValueError, match="physics"):
        solve(replace(p, end=0.4), mesh, method="neural", operator=model)
    with pytest.raises(ValueError, match="time grid"):
        solve(p, mesh, method="neural", operator=model, dt=0.1)
    altered = tmp_path / "altered.npz"
    model.save(altered)
    with np.load(altered, allow_pickle=False) as archive:
        fields = dict(archive)
    fields["lift"][0, 0] += 1
    np.savez(altered, **fields)
    with pytest.raises(ValueError, match="fingerprint"):
        FieldNetwork.load(altered)


def test_mesh_quadrature_correction_is_training_invariant() -> None:
    from scientific_solvers.neural.field import _analysis, _basis

    p = Problem("advection")
    frequencies = np.arange(0.0, 13.0)[:, None]
    mesh = make_mesh(p.bounds, 48)
    b, w = _basis(p, mesh, frequencies)
    gram = w @ b
    np.testing.assert_array_equal(_analysis(b, w, gram, 1), w)
    query = make_mesh(p.bounds, 48, kind="unstructured", seed=315)
    phi, raw = _basis(p, query, frequencies)
    adjusted = _analysis(phi, raw, gram, 1)
    assert np.linalg.norm(adjusted @ phi - gram) < 0.20 * np.linalg.norm(
        raw @ phi - gram
    )
    thin = make_mesh(p.bounds, 8, kind="unstructured")
    phi, raw = _basis(p, thin, frequencies)
    assert np.isfinite(_analysis(phi, raw, gram, 1)).all()


def test_mixed_grid_fit_and_target_alignment() -> None:
    pytest.importorskip("torch")
    p = Problem("advection", end=0.03)
    base = make_mesh(p.bounds, 14)
    other = make_mesh(p.bounds, 17, kind="unstructured")
    a, b = initial_fields(p, base), initial_fields(p, other)
    ya = solve(p, base, frames=4).values
    yb = solve(p, other, frames=4).values
    net = fit_pairs(p, base, [(a, ya)], additional=[(other, [(b, yb)])], iterations=3)
    assert net.samples == 2
    new = make_mesh(p.bounds, 24, kind="unstructured", seed=9)
    result = solve(p, new, method="neural", operator=net)
    assert result.values.shape == (11, 25, 1)
    with pytest.raises(ValueError, match="shape"):
        fit_pairs(p, base, [(a, ya)], additional=[(other, [(b, yb[:3])])], iterations=3)
    with pytest.raises(ValueError, match="each training mesh"):
        fit_pairs(p, base, [(a, ya)] * 2, additional=[(other, [])], iterations=1)


def test_operator_check_covers_distinct_physics_and_integrates_p1() -> None:
    from scripts.verify_operators import examples, squared_l2

    from scientific_solvers import PRESETS

    chosen = examples()
    keys = {signature(Problem.from_filename(k)) for k in PRESETS}
    assert len(chosen) == len(keys)
    assert {signature(Problem.from_filename(k)) for k in chosen} == keys
    # Uniform and linear fields, integrated once and four times over [0,2].
    mesh = make_mesh(((0.0, 2.0),), 7, kind="unstructured", seed=3)
    x = mesh.points[:, 0]
    fields = np.column_stack((np.ones_like(x), x))
    np.testing.assert_allclose(
        squared_l2(mesh, np.stack((fields, 2 * fields))), [10.0, 40.0 / 3.0]
    )


def test_fixed_profile_audit_measures_only_forecast_frames(tmp_path: Path) -> None:
    from scripts.verify_operators import audit, squared_l2

    from scientific_solvers.studies import model_path

    pytest.importorskip("torch")
    p = Problem.from_filename("Sod6.hdf5")
    mesh = make_mesh(p.bounds, p.resolution)
    op = fit_operator(p, mesh, samples=2, iterations=2, width=4, layers=1, modes=1)
    op.save(model_path(tmp_path, p))
    row = audit("Sod6.hdf5", tmp_path)
    assert row["realizations"] == 1 and row["fingerprint"] == op.fingerprint
    exact = solve(p, mesh, method="cg")
    prediction = solve(p, mesh, method="neural", operator=op)
    errors = prediction.values[1:] - exact.values[1:]
    expected = np.sqrt(squared_l2(mesh, errors) / len(errors))
    for k, e in zip(p.equation.fields, expected, strict=True):
        assert row["norms"]["structured"][k]["l2_rms"] == pytest.approx(e)
    assert row["norms"]["structured"]["vx"]["reference_l2_rms"] < 1.0e-10
    assert row["structured"]["pressure"] == pytest.approx(expected[-1] / np.sqrt(2.0))


@pytest.mark.parametrize("family", ["darcy", "ns_incom", "1d_cfd"])
def test_cg_block_integrity_and_reuse(tmp_path: Path, family: str) -> None:
    import json

    from scripts import prepare_models as prep

    problem = Problem(family, end=None if family == "darcy" else 0.0001)
    payload = json.dumps(problem.to_dict())
    chunk = prep.Chunk(4, 0, 1)
    mesh = chunk.mesh(problem)
    block = tmp_path / "block.npz"
    prep._shard(payload, chunk, block)
    raw = block.read_bytes()
    with patch.object(prep, "solve", side_effect=AssertionError):
        prep._shard(payload, chunk, block)
    arrays = prep._load_block(block, problem, chunk, mesh)
    other = make_mesh(problem.bounds, 4, kind="unstructured", seed=99)
    with pytest.raises(ValueError, match="identity"):
        prep._load_block(block, problem, chunk, other)
    with (
        patch.object(prep, "LABEL_RECIPE", "other"),
        pytest.raises(ValueError, match="identity"),
    ):
        prep._shard(payload, chunk, block)
    with pytest.raises(FileExistsError):
        prep._save_block(block, problem, chunk, mesh, *arrays)
    assert block.read_bytes() == raw
    with np.load(block, allow_pickle=False) as data:
        saved = {k: data[k] for k in data.files}
    saved["labels"][-1, -1, 0, 0] += 1.0
    np.savez(block, **saved)
    with (
        patch.object(prep, "fit_pairs", side_effect=AssertionError),
        pytest.raises(ValueError, match="identity"),
    ):
        prep._train(problem, [(chunk, block)], tmp_path / "net.npz", "cpu", 1)
    with pytest.raises(ValueError, match="identity"):
        prep._shard(payload, chunk, block)
    saved["fields"] = saved["fields"][:-1]
    np.savez(block, **saved)
    with pytest.raises(ValueError, match="shape"):
        prep._shard(payload, chunk, block)
    del saved["stamp"]
    np.savez(block, **saved)
    with pytest.raises(ValueError, match="fresh cache"):
        prep._shard(payload, chunk, block)


def test_cg_training_protects_existing_artifacts(tmp_path: Path) -> None:
    import json

    from scripts import prepare_models as prep

    pytest.importorskip("torch")
    p = Problem("darcy")
    chunk = prep.Chunk(5, 0)
    block = tmp_path / "cg.npz"
    dest = tmp_path / "fitted.npz"
    prep._shard(json.dumps(p.to_dict()), chunk, block)
    prep._train(p, [(chunk, block)], dest, "cpu", 1)
    op = FieldNetwork.load(dest)
    assert op.samples == chunk.size and op.problem == p
    with (
        patch.object(prep, "fit_pairs", return_value=op),
        pytest.raises(FileExistsError),
    ):
        prep._train(p, [(chunk, block)], dest, "cpu", 1)
    assert FieldNetwork.load(dest).fingerprint == op.fingerprint
