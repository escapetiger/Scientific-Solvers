"""Optional installed-PyTorch CPU tests; synthetic targets are not PDE evidence."""

import math
import random
from collections.abc import Callable
from pathlib import Path
from time import perf_counter, sleep
from typing import cast

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def norm() -> ds.Record:
    ids = ["synthetic-training-only"]
    return {
        "benchmark": "poisson",
        "fit_role": "train",
        "group_ids": ids,
        "membership_sha256": ds.digest(ds.encode(ids)),
        "weighting": "equal-instance/physical-volume/trapezoidal-time-v1",
        "field": {"mean": 0.2, "scale": 0.3, "constant": False},
        "parameters": {
            k: {
                "mean": 1.0 if k in ("kappa", "L") else 0.0,
                "scale": 1.0,
                "constant": True,
            }
            for k in ("A", "beta", "kappa", "L", "b")
        },
    }


def config() -> ds.Record:
    return {
        "coordinate_frame": dn.COORDINATE_FRAME,
        "device": "cpu",
        "dtype": "float64",
        "branch_layers": [83, 64, 64, 32],
        "trunk_layers": [2, 64, 64, 32],
    }


def test_forward_lifting_shapes_and_invalid_inputs() -> None:
    import torch

    from scientific_solvers._deeponet_torch import DeepONet, cpu_session

    with cpu_session(dn.SEED):
        model = DeepONet(norm())
        p = dict(A=1.0, beta=0.25, kappa=1.0, L=1.0, b=0.0)
        branch = torch.tensor([dn.branch_inputs(p, norm())] * 2, dtype=torch.float64)
        xy = torch.tensor([[0.0, 0.5], [1.0, 0.5], [0.3, 0.7]], dtype=torch.float64)
        zero = torch.zeros((2, 1), dtype=torch.float64)
        lifted = torch.full((2, 1), 0.5, dtype=torch.float64)
        a = model.forward(branch, xy, zero)
        b = model.forward(branch, xy, lifted)
        assert a.shape == (2, 3) and a.dtype == torch.float64
        torch.testing.assert_close(b - a, torch.full_like(a, 0.5), rtol=0, atol=1e-15)
        assert torch.equal(b[:, :2], torch.full((2, 2), 0.5, dtype=torch.float64))
        for invalid in (branch.float(), branch[:, :82], branch * math.nan):
            with pytest.raises(ValueError):
                model.forward(invalid, xy, zero)


def test_versioned_input_scaling_roundtrip(tmp_path: Path) -> None:
    import torch

    from scientific_solvers._deeponet_torch import (
        DeepONet,
        cpu_session,
        load_checkpoint,
        make_state,
        predict_field,
        save_checkpoint,
    )

    cfg = config()
    cfg["input_transform"] = {
        "id": "forcing-over-pi-squared-conductivity",
        "version": 1,
        "formula": "f/(pi^2*kappa)",
    }
    p = dict(A=1.0, beta=0.2, kappa=0.5, L=1.0, b=0.25)
    xy, tris = canonical_grid(4)
    with cpu_session(123):
        model = DeepONet(norm(), input_transform="conductivity")
        raw = dn.branch_inputs(p, norm())
        assert model.inputs(p) == (*[v / p["kappa"] for v in raw[:81]], *raw[81:])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        with pytest.raises(ValueError, match="mismatch"):
            make_state(model, opt, 0, 1.0, config())
        save_checkpoint(tmp_path / "scaled.pt", make_state(model, opt, 0, 1.0, cfg))
        before, _ = predict_field(model, p, xy, tris)
        loaded, _, _ = load_checkpoint(tmp_path / "scaled.pt")
        after, _ = predict_field(loaded, p, xy, tris)
        assert before == after and loaded.input_transform == "conductivity"
        assert DeepONet(norm()).inputs(p) == raw
    cfg["input_transform"] = {"version": 999}
    with pytest.raises(ValueError):
        dn.transform_from_configuration(cfg)


def test_cuda_explicit_adapter_and_cpu_ownership() -> None:
    import torch

    from scientific_solvers._deeponet_torch import (
        DeepONet,
        cpu_session,
        predict_field,
        predict_field_cuda,
    )

    if not torch.cuda.is_available():
        pytest.skip("Dedicated CUDA evidence requires actual hardware")
    with cpu_session(123):
        model = DeepONet(norm(), input_transform="conductivity")
        xy, tris = canonical_grid(4)
        p = dict(A=1.0, beta=0.2, kappa=0.7, L=1.0, b=0.25)
        cpu, _ = predict_field(model, p, xy, tris)
        gpu, execution = predict_field_cuda(model, p, xy, tris)
        assert cpu is not None and gpu is not None and execution["status"] == "SUCCESS"
        assert max(abs(a - b) for a, b in zip(cpu.values, gpu.values)) < 1e-10
        assert model.bias.device.type == "cpu" and all(
            v == 0.25
            for (x, y), v in zip(gpu.coordinates, gpu.values)
            if x in (0.0, 1.0) or y in (0.0, 1.0)
        )


def test_cuda_unavailable_does_not_claim_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scientific_solvers._deeponet_torch import DeepONet, predict_field_cuda

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    xy, tris = canonical_grid(2)
    candidate, execution = predict_field_cuda(
        DeepONet(norm()), dict(A=1.0, beta=0.0, kappa=1.0, L=1.0, b=0.0), xy, tris
    )
    assert candidate is None and execution["status"] == "FAILED"


def test_checkpoint_restores_optimizer_and_both_rngs(tmp_path: Path) -> None:
    import torch

    from scientific_solvers._deeponet_torch import (
        DeepONet,
        cpu_session,
        load_checkpoint,
        make_state,
        restore_rng,
        save_checkpoint,
    )

    with cpu_session(dn.SEED):
        model = DeepONet(norm())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        p = dict(A=1.0, beta=0.25, kappa=1.0, L=1.0, b=0.0)
        branch = torch.tensor([dn.branch_inputs(p, norm())], dtype=torch.float64)
        xy = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
        b = torch.zeros((1, 1), dtype=torch.float64)

        def step(m: DeepONet, o: torch.optim.Adam) -> None:
            o.zero_grad(set_to_none=True)
            cast(
                Callable[[], None], m.forward(branch, xy, b).square().mean().backward
            )()
            o.step()

        step(model, optimizer)
        state = make_state(model, optimizer, 1, 0.2, config())
        save_checkpoint(tmp_path / "state.pt", state)
        expected_torch = torch.rand(3)
        expected_python = random.random()
        step(model, optimizer)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        loaded, opt, recovered = load_checkpoint(tmp_path / "state.pt")
        restore_rng(recovered)
        assert (
            torch.equal(torch.rand(3), expected_torch)
            and random.random() == expected_python
        )
        step(loaded, opt)
        assert all(torch.equal(v, expected[k]) for k, v in loaded.state_dict().items())
        with pytest.raises(FileExistsError):
            save_checkpoint(tmp_path / "state.pt", state)
        (tmp_path / "state.pt").write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="integrity"):
            load_checkpoint(tmp_path / "state.pt")


def test_cpu_session_restores_global_state() -> None:
    import torch

    from scientific_solvers._deeponet_torch import cpu_session

    rng = torch.get_rng_state().clone()
    py = random.getstate()
    threads = torch.get_num_threads()
    mode = torch.are_deterministic_algorithms_enabled()
    with cpu_session(123):
        torch.rand(2)
        random.random()
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == py
    assert (
        torch.get_num_threads() == threads
        and torch.are_deterministic_algorithms_enabled() == mode
    )


def test_predict_reference_free_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from scientific_solvers import assessment
    from scientific_solvers._deeponet_torch import DeepONet, predict_field

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("reference accessed")

    monkeypatch.setattr(assessment, "assess_relative_l2", forbidden)
    monkeypatch.setattr(ds.DatasetReader, "label", forbidden)
    xy, tris = canonical_grid(4)
    p = dict(A=1.0, beta=0.25, kappa=1.0, L=1.0, b=0.5)
    model = DeepONet(norm())
    candidate, report = predict_field(model, p, xy, tris)
    assert candidate is not None and report["status"] == "SUCCESS"
    with torch.no_grad():
        model.bias.fill_(float("nan"))
    candidate, report = predict_field(model, p, xy, tris)
    assert candidate is None and report["status"] == "FAILED"


def test_same_query_two_producers_and_offline_label_perturbation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from scientific_solvers._deeponet_torch import DeepONet, cpu_session, predict_field
    from scientific_solvers.assessment import assess_relative_l2
    from scientific_solvers.contracts import Execution
    from scientific_solvers.deeponet_assessment import assess_prediction
    from scientific_solvers.hybrid import Criterion, Producer, run_hybrid
    from scientific_solvers.poisson_runtime import PoissonSystem

    def deny_label(*args: object, **kwargs: object) -> None:
        raise AssertionError("A runtime producer tried to load an offline label")

    monkeypatch.setattr(ds.DatasetReader, "label", deny_label)
    query = dict(A=1.0, beta=0.2, kappa=0.7, L=1.0, b=0.0)
    with cpu_session(dn.SEED):
        model = DeepONet(norm())
    with PoissonSystem(query, 16) as system:
        grid = system.geometry

        def neural() -> tuple[Solution | None, Execution]:
            return predict_field(model, query, grid.coordinates, grid.triangles)

        producers: tuple[Producer, Producer] = (system.solve, neural)
        candidates: list[Solution] = []
        for produce in producers:
            field, execution = produce()
            assert execution["status"] == "SUCCESS" and field is not None
            assert (field.coordinates, field.triangles) == (
                grid.coordinates,
                grid.triangles,
            )
            assert all(type(v) is float and math.isfinite(v) for v in field.values)
            unknown = assess_relative_l2(
                field, execution, reference=None, tolerance=0.05
            )
            assert unknown["status"] == "UNVERIFIED" and unknown["value"] is None
            error, boundary = assess_prediction(field, execution, query)
            assert error["value"] is not None and boundary["status"] == "PASS"
            candidates.append(field)

        # A synthetic threshold exercises correction without fitting any labels.
        decisions = []
        assessments = []
        for amplitude in (1.0, 3.0):
            outcome = run_hybrid(
                neural, system.indicator, system.solve, system.solve, Criterion(1e-9, 1)
            )
            assert outcome.accepted and outcome.reference_validation == "UNVERIFIED"
            decisions.append([step["action"] for step in outcome.trace])
            # Only the offline oracle receives the perturbed reference amplitude.
            score, _ = assess_prediction(
                outcome.solution, outcome.execution, {**query, "A": amplitude}
            )
            assessments.append(score["status"])
        assert decisions == [["PREDICT", "CORRECT", "ACCEPT"]] * 2
        assert assessments == ["PASS", "FAIL"]
        snapshots = [ds.encode(dn.field_record(f)) for f in candidates]

    # Neither PETSc object destruction nor changing model weights owns the export.
    with torch.no_grad():
        model.bias.add_(1.0)
    assert snapshots == [ds.encode(dn.field_record(f)) for f in candidates]


def test_cpu_report_includes_query_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scientific_solvers._deeponet_torch import DeepONet, predict_field

    original = DeepONet.inputs

    def slow_inputs(self: DeepONet, parameters: dict[str, float]) -> tuple[float, ...]:
        sleep(0.01)
        return original(self, parameters)

    monkeypatch.setattr(DeepONet, "inputs", slow_inputs)
    xy, tris = canonical_grid(2)
    candidate, report = predict_field(
        DeepONet(norm()), dict(A=1.0, beta=0.25, kappa=1.0, L=1.0, b=0.5), xy, tris
    )
    assert candidate is not None and report["status"] == "SUCCESS"
    assert report["elapsed_seconds"] >= 0.01


def test_budget_and_small_deterministic_training(tmp_path: Path) -> None:
    import torch

    from scientific_solvers._deeponet_torch import check_budget, fit, save_checkpoint

    plan = dn.frozen_plan()
    xy, tris = canonical_grid(2)
    labels = [
        Solution(xy, tuple(0.1 * 16 * x * (1 - x) * y * (1 - y) for x, y in xy), tris)
        for _ in plan
    ]
    a, report = fit(plan, labels, norm(), config(), steps=3, seconds=30)
    b, _ = fit(plan, labels, norm(), config(), steps=3, seconds=30)
    assert report["completed_steps"] == 3
    assert all(
        torch.equal(cast(torch.Tensor, v), cast(torch.Tensor, ds.obj(b["model"])[k]))
        for k, v in ds.obj(a["model"]).items()
    )
    with pytest.raises(TimeoutError):
        check_budget(perf_counter() - 1, 0.01, 2 * 1024**2)
    with pytest.raises(MemoryError):
        check_budget(perf_counter(), 30, 1)
    # Numerical corruption must be rejected before creating a checkpoint.
    state = ds.obj(a["model"])
    state[next(iter(state))] = torch.full_like(
        cast(torch.Tensor, next(iter(state.values()))), float("nan")
    )
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path / "bad.pt", a)
    assert not (tmp_path / "bad.pt").exists()
