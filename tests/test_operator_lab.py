"""Recovery, lineage, comparable cohorts and independent local evaluations."""

import os
from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import Checkpoint, Problem, fit_pairs
from scientific_solvers.lab import (
    Grid,
    Source,
    import_model,
    preview,
    reuse_checkpoint,
    run,
    worker,
    write_dataset,
)
from scientific_solvers.lab.data import SPLITS, Record
from scientific_solvers.lab.experiments import initialize, resume_run
from scientific_solvers.lab.exports import field
from scientific_solvers.lab.jobs import OperatorJobs
from scientific_solvers.lab.storage import (
    cleanup,
    folder,
    history,
    library,
    read,
    resolve,
    save_epoch,
    update,
)
from scientific_solvers.neural.library import (
    imported_path,
    local_model,
    model_path,
    version_path,
)


@pytest.fixture()
def plan() -> Record:
    pytest.importorskip("torch")
    return {
        "name": "A small trial",
        "problem": {"family": "advection", "end": 0.25},
        "data": {"source": "translation", "grid": {"resolution": 12, "frames": 4}},
        "training": {"epochs": 5, "batch": 3, "patience": 0},
        "samples": 7,
        "validation": 2,
        "architecture": {
            "width": 6,
            "radius": 2,
            "blocks": [{"kind": "graph"}, {"kind": "fourier"}],
        },
    }


def _done(plan: Record, root: Path) -> Record:
    result = run(plan, models=root, directory=root)
    assert result["status"] == "success", result.get("error")
    return result


def _target(state: Record, part: str = "best") -> Record:
    return {"trial": state["id"], "checkpoint": part}


def test_reuse_keeps_numeric_version_without_freezing_trial(
    plan: Record, tmp_path: Path
) -> None:
    state = _done(plan, tmp_path)
    target = _target(state)
    with pytest.raises(ValueError, match="fingerprint"):
        reuse_checkpoint(target, models=tmp_path)
    with pytest.raises(ValueError, match="changed"):
        reuse_checkpoint({**target, "fingerprint": "0" * 64}, models=tmp_path)
    assert library(tmp_path)[0] == []
    target["fingerprint"] = state["fingerprint"]
    model = reuse_checkpoint(target, models=tmp_path)
    assert model["source"]["epoch"] == state["best_epoch"]
    assert model["imported"] and not model["saved"]
    assert reuse_checkpoint(target, models=tmp_path)["target"] == model["target"]
    assert not version_path(tmp_path, state["fingerprint"]).is_file()
    cleanup(folder(tmp_path, state["id"]), apply=True)
    assert resolve(tmp_path, model["target"])[0].fingerprint == state["fingerprint"]
    with pytest.raises(ValueError, match="available"):
        reuse_checkpoint(target, models=tmp_path)


def test_exact_disk_resume_and_pins(
    plan: Record, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _done(plan, tmp_path)

    def pause(root: Path, state: Record, point: Checkpoint) -> None:
        save_epoch(root, state, point)
        if point.epoch == 2:
            (root / "pause").touch()

    with monkeypatch.context() as patch:
        patch.setattr(worker, "save_epoch", pause)
        paused = run(plan, models=tmp_path)
    assert paused["status"] == "paused" and paused["epoch"] == 2
    key = paused["id"]
    root = folder(tmp_path, key)
    saved = preview(
        {"operation": "infer", "target": _target(paused, "latest")}, models=tmp_path
    )["request"]
    assert saved["target"]["fingerprint"] == paused["latest"]
    pending = initialize(saved, models=tmp_path)
    moments = root / "moments-2.npz"
    backup = moments.read_bytes()
    moments.write_bytes(backup[:-1])
    resume_run(tmp_path, key)
    worker.execute(tmp_path, None, key)
    failed = read(root)
    assert failed["status"] == "failed" and "Optimizer state" in failed["error"]
    moments.write_bytes(backup)
    resume_run(tmp_path, key)
    worker.execute(tmp_path, None, key)
    actual = read(root)
    assert actual["attempts"] == 3 and actual["status"] == "success"
    for item in (
        "epoch",
        "history",
        "best_epoch",
        "best_loss",
        "latest",
        "fingerprint",
        "context",
        "lineage",
    ):
        assert actual[item] == original[item]
    with pytest.raises(ValueError, match="checkpoint has changed"):
        preview(saved, models=tmp_path)
    # A job that already took its own copy is unaffected by later updates.
    worker.execute(tmp_path, None, pending["id"])
    sol, truth, _ = field(tmp_path, pending["id"], 0)
    assert truth is None and sol.diagnostics["operator"] == paused["latest"]
    assert len(list(root.glob("weights-*.npz"))) <= 2
    assert len(list(root.glob("moments-*.npz"))) == 1


def test_development_comparison_matches_inputs_and_labels(
    tmp_path: Path, plan: Record
) -> None:
    first = _done(plan, tmp_path)
    second = _done({**plan, "architecture": {"width": 5}}, tmp_path)
    assert first["validation_key"] == second["validation_key"]
    settings = {
        "operation": "validate",
        "target": _target(first),
        "data": plan["data"],
        "samples": 2,
    }
    base = _done(settings, tmp_path)
    other = _done(
        {**settings, "target": _target(second), "metrics": ["rmse"]}, tmp_path
    )
    assert base["cohort"] == other["cohort"]
    assert base["parent"]["fingerprint"] != other["parent"]["fingerprint"]
    assert any(row.get("cohort") == base["cohort"] for row in history(tmp_path))
    changed = _done({**settings, "data": {**plan["data"], "source": "cg"}}, tmp_path)
    assert (
        changed["report"]["distributions"]["id"]["inputs"]
        == base["report"]["distributions"]["id"]["inputs"]
    )
    assert changed["cohort"] != base["cohort"]
    for difference in (
        {"shift": 1.7},
        {"distribution": "id"},
        {"data": {**plan["data"], "seed": 200}},
    ):
        variant = _done({**settings, **difference}, tmp_path)
        assert variant["cohort"] != base["cohort"]


def test_lineage_across_training_rounds(tmp_path: Path, plan: Record) -> None:
    first = _done(plan, tmp_path)
    follow = {
        **plan,
        "target": _target(first),
        "training": {"epochs": 2, "update": "head", "rate": 0.0004},
    }
    tuned = _done(follow, tmp_path)
    assert tuned["parent"]["fingerprint"] == first["fingerprint"]
    assert tuned["validation_key"] == first["validation_key"]
    assert tuned["history"][0]["validation"] == first["best_loss"]
    assert tuned["summary"]["trainable"] < tuned["summary"]["parameters"]
    assert tuned["lineage"] == first["lineage"]
    third = _done(
        {**follow, "target": _target(tuned), "data": {**plan["data"], "seed": 404}},
        tmp_path,
    )
    assert len(third["lineage"]["train"]) == 2 * plan["samples"]
    assert third["validation_key"] != first["validation_key"]
    with pytest.raises(ValueError, match="architecture"):
        preview({**follow, "architecture": {"width": 4}}, models=tmp_path)
    with pytest.raises(ValueError, match="frame count"):
        preview({**follow, "data": {"grid": {"frames": 3}}}, models=tmp_path)
    assert read(folder(tmp_path, first["id"])) == first


def test_legacy_weight_reuse(plan: Record, tmp_path: Path) -> None:
    p = Problem(**plan["problem"])
    grid = Grid(**plan["data"]["grid"])
    mesh = grid.build(p)
    pairs = list(Source(grid, "translation", seed=112).pairs(p, mesh, "train", 4))
    old = fit_pairs(p, mesh, pairs, iterations=2, width=6, layers=2, modes=2)
    path = model_path(tmp_path, p)
    old.save(path)
    original = path.read_bytes()
    (models, bad) = library(tmp_path)
    assert len(models) == 1 and not bad
    target = models[0]["target"]
    assert target["model"] == old.fingerprint
    training = {k: v for k, v in plan.items() if k != "architecture"}
    trained = _done({**training, "target": target}, tmp_path)
    assert trained["parent"]["fingerprint"] == old.fingerprint
    assert path.read_bytes() == original
    # A read-only legacy file can still be used without retraining.
    forecast = _done(
        {
            "operation": "infer",
            "target": target,
            "query": {
                "kind": "arrays",
                "values": {"state": np.zeros((13, 1)).tolist()},
            },
            "data": {"grid": {"resolution": 12, "frames": 3}},
        },
        tmp_path,
    )
    assert not forecast["report"]["reference"]
    assert field(tmp_path, forecast["id"], 0)[0].values.shape == (3, 13, 1)


def test_disk_guards_and_recovery(tmp_path: Path, plan: Record) -> None:
    state = initialize(plan, models=tmp_path)
    root = folder(tmp_path, state["id"])
    with pytest.raises(ValueError, match="Active"):
        cleanup(root, apply=True)
    update(root, state, owner=2**30)
    service = OperatorJobs(tmp_path, None)
    if os.name == "posix":
        assert service.history()[0]["status"] == "interrupted"
    else:
        update(root, state, status="interrupted")
    service.close()
    resume_run(tmp_path, state["id"])
    worker.execute(tmp_path, None, state["id"])
    result = read(root)
    assert result["status"] == "success"
    unrelated = root / "keep.txt"
    unrelated.write_text("keep")
    (root / "weights-321.npz").symlink_to(unrelated)
    (root.parent / ("a" * 32)).symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="regular files"):
        resolve(tmp_path, {"trial": "a" * 32, "checkpoint": "best"})
    assert len(history(tmp_path)) == 1
    impact = cleanup(root)
    assert impact["files"] >= 2 and not impact["cleaned"]
    assert cleanup(root, apply=True)["bytes"] == impact["bytes"]
    assert cleanup(root, apply=True)["files"] == 0
    assert unrelated.read_text() == "keep" and (root / "weights-321.npz").is_symlink()
    assert read(root)["history"] == result["history"]
    with pytest.raises(ValueError, match="checkpoint"):
        resolve(tmp_path, _target(result))


def test_local_final_protocol_and_retention(tmp_path: Path, plan: Record) -> None:
    p = Problem(**plan["problem"])
    grid = Grid(**plan["data"]["grid"])
    mesh = grid.build(p)
    partitions = {
        part: list(
            Source(grid, "translation").pairs(
                p,
                mesh,
                part,
                plan["samples"] if part == "train" else 2,
                seal="sample" if part.startswith("final_") else "",
            )
        )
        for part in SPLITS
    }
    dataset = write_dataset(
        tmp_path, "declared", p, grid, partitions, shift="Multiply initial state by 1.6"
    )
    source = {"source": "local", "dataset": "declared"}
    trial = _done({**plan, "data": source}, tmp_path)
    candidate = {
        "operation": "finalize",
        "samples": 1,
        "target": _target(trial),
        "data": source,
    }
    label = dataset / "final_id-0.npz"
    pristine = label.read_bytes()
    label.write_bytes(b"missing")
    start = initialize(candidate, models=tmp_path, directory=tmp_path)
    key = start["id"]
    root = folder(tmp_path, key)
    assert (root / "protocol.json").is_file()
    with pytest.raises(ValueError, match="already locked"):
        preview(candidate, models=tmp_path, directory=tmp_path)
    worker.execute(tmp_path, tmp_path, key)
    assert read(root)["status"] == "failed" and "changed" in read(root)["error"]
    with pytest.raises(ValueError, match="pending final"):
        cleanup(root, apply=True)
    label.write_bytes(pristine)
    # The candidate and protocol are immutable even when the first attempt fails.
    pending = read(root)
    pending["request"]["metrics"] = ["rmse"]
    update(root, pending)
    resume_run(tmp_path, key)
    worker.execute(tmp_path, tmp_path, key)
    assert "protocol changed" in read(root)["error"]
    pending = read(root)
    pending["request"] = start["request"]
    update(root, pending)
    cleanup(folder(tmp_path, trial["id"]), apply=True)
    resume_run(tmp_path, key)
    worker.execute(tmp_path, tmp_path, key)
    saved = read(root)
    assert saved["status"] == "success" and saved["saved"]
    assert "cohort" not in saved
    assert not list(root.glob("truth-*")) and not list(root.glob("field-*"))
    assert saved["training_record"]["history"] == trial["history"]
    cleanup(root, apply=True)
    assert version_path(tmp_path, saved["fingerprint"]).is_file()
    target = library(tmp_path)[0][0]["target"]
    assert resolve(tmp_path, target)[0].fingerprint == trial["fingerprint"]
    retrain = _done(
        {**plan, "target": target, "data": source, "training": {"epochs": 1}}, tmp_path
    )
    assert retrain["lineage"] == trial["lineage"]
    with pytest.raises(ValueError, match="already locked"):
        preview(
            {**candidate, "target": _target(retrain)},
            models=tmp_path,
            directory=tmp_path,
        )
    write_dataset(
        tmp_path,
        "subset",
        p,
        grid,
        {"train": partitions["final_id"], "validation": partitions["validation"]},
    )
    with pytest.raises(ValueError, match="reserved"):
        preview(
            {**plan, "data": {"source": "local", "dataset": "subset"}, "samples": 2},
            models=tmp_path,
            directory=tmp_path,
        )
    write_dataset(tmp_path, "overlap", p, grid, {"id": partitions["train"]})
    overlap = run(
        {
            "operation": "validate",
            "data": {"source": "local", "dataset": "overlap"},
            "samples": 2,
            "distribution": "id",
            "target": target,
        },
        models=tmp_path,
        directory=tmp_path,
    )
    assert overlap["status"] == "failed" and "repeats" in overlap["error"]
    assert label.read_bytes() == pristine


def test_learning_from_a_designated_pdebench_archive(
    plan: Record, tmp_path: Path
) -> None:
    h5py = pytest.importorskip("h5py")
    filename = "1D_Advection_Sols_beta0.1.hdf5"
    p = Problem.from_filename(filename)
    x = np.linspace(0, 1, 17)
    t = np.linspace(0, p.end, 5)
    y = np.sin(
        2
        * np.pi
        * (
            x[None, None, :]
            - 0.1 * t[None, :, None]
            + np.arange(40)[:, None, None] / 41
        )
    )
    # OOD rows supply only initial values. Their later states must never be used.
    y[7::10, 1:, :] = np.nan
    y[9::10, 1:, :] = np.nan
    with h5py.File(tmp_path / filename, "w") as h:
        h["x-coordinate"] = x
        h["t-coordinate"] = t
        h["tensor"] = y
    data = {
        "source": "pdebench",
        "dataset": filename,
        "grid": {"resolution": 12, "frames": 4},
    }
    training = _done({**plan, "problem": p.to_dict(), "data": data}, tmp_path)
    target = _target(training)
    evaluation = {"operation": "validate", "target": target, "samples": 2, "data": data}
    check = _done(evaluation, tmp_path)
    assert check["report"]["distributions"]["id"]["reference"] == "pdebench"
    assert check["report"]["distributions"]["ood"]["reference"] == "cg"
    final = _done({**evaluation, "operation": "finalize"}, tmp_path)
    indices = {
        k: set(v)
        for row in (training, check, final)
        for k, v in row["summary"]["indices"].items()
    }
    assert set(indices) == set(SPLITS)
    assert sum(map(len, indices.values())) == len(set.union(*indices.values()))
    again = _done(
        {
            **plan,
            "problem": p.to_dict(),
            "data": data,
            "training": {"epochs": 1, "seed": 22},
        },
        tmp_path,
    )
    with pytest.raises(ValueError, match="already locked"):
        preview(
            {**evaluation, "operation": "finalize", "target": _target(again)},
            models=tmp_path,
            directory=tmp_path,
        )
    # A raw query is not a reference even if the archive also stores labels.
    prediction = _done(
        {
            "operation": "infer",
            "target": target,
            "query": {"kind": "file", "preset": filename, "sample": 7},
            "data": {"grid": data["grid"]},
        },
        tmp_path,
    )
    assert not prediction["report"]["reference"]
    assert field(tmp_path, prediction["id"], 0)[1] is None


def test_portable_numeric_weights(tmp_path: Path, plan: Record) -> None:
    trial = _done(plan, tmp_path)
    src = folder(tmp_path, trial["id"]) / f"weights-{trial['best_epoch']}.npz"
    other = tmp_path / "portable"
    with pytest.raises(ValueError, match="mismatched"):
        import_model(src, models=other, expected="0" * 64)
    assert not other.exists()
    imported = import_model(src, models=other, expected=trial["fingerprint"])
    assert imported["imported"] and not imported["saved"]
    fp = imported["target"]["model"]
    dest = imported_path(other, fp)
    before = dest.stat()
    assert (
        imported == import_model(src, models=other)
        and dest.stat().st_ino == before.st_ino
    )
    p = Problem(**imported["problem"])
    assert local_model(other, p) is None
    pinned = local_model(other, p, fp)
    assert pinned and pinned.fingerprint == fp
    assert resolve(other, imported["target"])[0].fingerprint == fp
    foreign = _done({"target": imported["target"], "operation": "infer"}, other)
    assert not foreign["lineage_known"]
    tuned = _done(
        {**plan, "target": imported["target"], "training": {"epochs": 1}}, other
    )
    assert not tuned["lineage_known"]
    local = import_model(src, models=tmp_path)
    replay = _done({"target": local["target"], "operation": "infer"}, tmp_path)
    assert replay["lineage_known"] and replay["lineage"] == trial["lineage"]
    broken = tmp_path / "bad.npz"
    broken.write_bytes(src.read_bytes()[:-50])
    with pytest.raises(ValueError, match="intact"):
        import_model(broken, models=other)
    np.savez(
        broken,
        allow_pickle=False,
        metadata="{}",
        weights=np.array([1, 2], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="numeric"):
        import_model(broken, models=other)
    with np.load(src, allow_pickle=False) as data:
        changed = {k: data[k] for k in data.files}
    changed["head"][0, 0] += 0.05
    np.savez(broken, allow_pickle=False, **changed)
    with pytest.raises(ValueError, match="mismatched"):
        import_model(broken, models=other)
    assert library(other) == ([imported], 0)


def test_interrupt_during_checkpoint_keeps_committed_epoch(
    tmp_path: Path, plan: Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(root: Path, state: Record, point: Checkpoint) -> None:
        if point.epoch == 2:
            state["history"].append(point.row)
            raise KeyboardInterrupt()
        save_epoch(root, state, point)

    with monkeypatch.context() as patch:
        patch.setattr(worker, "save_epoch", interrupt)
        paused = run(plan, models=tmp_path)
    assert paused["status"] == "interrupted" and paused["epoch"] == 1
    assert [row["epoch"] for row in paused["history"]] == [0, 1]
    resume_run(tmp_path, paused["id"])
    worker.execute(tmp_path, None, paused["id"])
    completed = read(folder(tmp_path, paused["id"]))
    assert completed["status"] == "success" and len(completed["history"]) == 6


def test_configured_limits_and_status(tmp_path: Path, plan: Record) -> None:
    trial = _done(plan, tmp_path)
    goal = {"field": "u", "metric": "relative_l2", "limits": {"id": 10.0, "ood": 0.0}}
    evaluation = {
        "target": _target(trial),
        "operation": "validate",
        "data": plan["data"],
        "samples": 2,
        "criterion": goal,
    }
    check = _done(evaluation, tmp_path)
    assert check["report"]["criterion"]["partitions"]["id"]["status"] == "met"
    assert check["report"]["criterion"]["partitions"]["ood"]["status"] == "exceeded"
    assert read(folder(tmp_path, trial["id"]))["best_epoch"] == trial["best_epoch"]
    change: Record
    for change in (
        {"limits": {}},
        {"limits": {"id": -1}},
        {"limits": {"other": 0}},
        {"limits": {"id": True}},
        {"field": "pressure"},
        {"metric": "unavailable"},
    ):
        with pytest.raises(ValueError):
            preview({**evaluation, "criterion": {**goal, **change}}, models=tmp_path)
    with pytest.raises(ValueError):
        preview({**evaluation, "distribution": "id"}, models=tmp_path)
    with pytest.raises(ValueError):
        preview({**evaluation, "metrics": ["mae"]}, models=tmp_path)
    final = _done({**evaluation, "operation": "finalize"}, tmp_path)
    assert (
        final["saved"]
        and final["report"]["criterion"]["partitions"]["ood"]["status"] == "exceeded"
    )


def test_final_excludes_relabelled_development_inputs(
    tmp_path: Path, plan: Record
) -> None:
    trial = _done(plan, tmp_path)
    target = _target(trial)
    data = plan["data"]
    dev = _done(
        {"operation": "validate", "data": data, "samples": 1, "target": target},
        tmp_path,
    )
    cleanup(folder(tmp_path, dev["id"]), apply=True)
    p = Problem(**plan["problem"])
    grid = Grid(**data["grid"])
    mesh = grid.build(p)
    source = Source(grid, "translation")
    shifted = list(source.pairs(p, mesh, "final_ood", 1, seal="spare"))
    for part in ("train", "validation", "id", "ood"):
        rows = {"final_id": list(source.pairs(p, mesh, part, 1)), "final_ood": shifted}
        dataset = write_dataset(tmp_path, part, p, grid, rows, shift="Amplitude shift")
        # A rejected preview uses only the input hashes, even after scratch cleanup.
        (dataset / "final_id-0.npz").write_bytes(b"not a trajectory")
        with pytest.raises(ValueError, match="training or development"):
            initialize(
                {
                    "operation": "finalize",
                    "target": target,
                    "samples": 1,
                    "data": {"source": "local", "dataset": part},
                },
                models=tmp_path,
                directory=tmp_path,
            )
    assert len(history(tmp_path)) == 2
    final = _done(
        {"operation": "finalize", "target": target, "samples": 1, "data": data},
        tmp_path,
    )
    sealed = list(source.pairs(p, mesh, "final_id", 2, seal=final["id"]))
    write_dataset(
        tmp_path,
        "renamed",
        p,
        grid,
        {"train": sealed, "validation": list(source.pairs(p, mesh, "validation", 2))},
    )
    with pytest.raises(ValueError, match="reserved"):
        preview(
            {**plan, "data": {"source": "local", "dataset": "renamed"}, "samples": 2},
            models=tmp_path,
            directory=tmp_path,
        )
