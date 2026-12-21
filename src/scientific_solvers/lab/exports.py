"""Downloadable evidence for one explicitly selected experiment."""

import csv
from io import StringIO
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .._codec import encode, verified
from ..mesh import Array, real
from ..neural.library import load_checked, version_path
from ..solution import Solution
from .data import Record, data_root, dataset_manifest
from .storage import ACTIVE, folder, load_record, read, resolve


def field(models: Path, key: str, index: int) -> tuple[Solution, Array | None, bytes]:
    root = folder(models, key)
    state = read(root)
    if (
        state["status"] != "success"
        or state.get("cleaned")
        or state["operation"] not in ("validate", "infer")
        or not 0 <= index < state["summary"]["samples"]
    ):
        raise KeyError(key)
    path = root / f"field-{index}.npz"
    if path.is_symlink():
        raise ValueError("Invalid prediction file.")
    prediction = Solution.load(path)
    if prediction.diagnostics.get("operator") != state["parent"]["fingerprint"]:
        raise ValueError("The prediction has a different model identity.")
    truth = None
    if state["operation"] == "validate":
        path_y = root / f"truth-{index}.npy"
        if path_y.is_symlink():
            raise ValueError("Invalid reference file.")
        truth = real(np.load(path_y, allow_pickle=False), "reference")
        if truth.shape != prediction.values.shape:
            raise ValueError("Reference field shape differs from this prediction.")
    return prediction, truth, path.read_bytes()


def results_csv(state: Record) -> bytes:
    buffer = StringIO()
    writer = csv.writer(buffer)
    if state["operation"] == "train":
        columns = (
            "epoch",
            "updates",
            "training",
            "validation",
            "rate",
            "gradient",
            "early_stop",
        )
        writer.writerow(columns)
        for row in state["history"]:
            writer.writerow([row[k] for k in columns])
    elif state["operation"] == "generate":
        writer.writerow(["partition", "trajectories"])
        writer.writerows(state["report"]["partitions"].items())
    elif state["operation"] == "infer":
        writer.writerow(["field", "minimum", "maximum", "final_integral"])
        for name, v in state["report"]["fields"].items():
            writer.writerow([name, v["minimum"], v["maximum"], v["final_integral"]])
    else:
        report = state["report"]
        metrics = report["metrics"]
        writer.writerow(["distribution", "sample", "time", "field", *metrics])
        for part, records in report["distributions"].items():
            for name, stats in records["overall"].items():
                writer.writerow([part, "", "", name, *[stats[k] for k in metrics]])
            for sample, values in enumerate(records["by_sample"]):
                for name, stats in values.items():
                    writer.writerow(
                        [part, sample, "", name, *[stats[k] for k in metrics]]
                    )
            for row in records["by_time"]:
                for name, stats in row["fields"].items():
                    writer.writerow(
                        [part, "", row["time"], name, *[stats[k] for k in metrics]]
                    )
    return buffer.getvalue().encode()


def bundle(models: Path, key: str, stream: BinaryIO) -> None:
    state = read(folder(models, key))
    if state["status"] in ACTIVE:
        raise ValueError("Wait for this run to stop before exporting.")
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as out:
        out.writestr("plan.json", encode(state["request"]))
        out.writestr(
            "record.json",
            encode(
                {
                    k: v
                    for k, v in state.items()
                    if k not in ("owner", "lineage", "moments", "training_record")
                }
            ),
        )
        if state["operation"] == "train":
            out.writestr("learning.csv", results_csv(state))
            if not state.get("cleaned") and "epoch" in state:
                for point in ("best", "latest"):
                    if point == "latest" and state["epoch"] == state["best_epoch"]:
                        continue
                    _, parent = resolve(models, {"trial": key, "checkpoint": point})
                    out.write(
                        folder(models, key) / f"weights-{parent['epoch']}.npz",
                        f"{point}.npz",
                    )
        elif state["status"] == "success":
            out.writestr("metrics.csv", results_csv(state))
            if state["operation"] == "generate":
                directory = data_root(state["request"], models, None)
                assert directory is not None
                name = state["report"]["dataset"]
                info = dataset_manifest(directory, name)
                if info["digest"] != state["report"]["digest"]:
                    raise ValueError("Dataset manifest has changed.")
                root = directory / "operator-data" / name
                dest = f"operator-data/{name}/"
                out.writestr(
                    dest + "manifest.json",
                    verified((root / "manifest.json").read_bytes(), info["digest"]),
                )
                for split, entries in info["splits"].items():
                    for i, entry in enumerate(entries):
                        file = root / f"{split}-{i}.npz"
                        if (
                            file.is_symlink()
                            or not file.is_file()
                            or file.stat().st_size > 128 * 1024**2
                        ):
                            raise ValueError("Check the trajectory file.")
                        out.writestr(
                            dest + file.name,
                            verified(file.read_bytes(), entry["sha256"]),
                        )
            elif state.get("saved"):
                path = version_path(models, state["fingerprint"])
                card = load_record(path.with_name("model.json"))
                load_checked(path, state["fingerprint"])
                out.writestr("model.json", encode(card))
                out.write(path, "model.npz")
                if card.get("training"):
                    out.writestr("training.json", encode(card["training"]["request"]))
                    out.writestr(
                        "learning.csv",
                        results_csv({**card["training"], "operation": "train"}),
                    )
            elif not state.get("cleaned"):
                for i in range(state["summary"]["samples"]):
                    _, truth, archive = field(models, key, i)
                    out.writestr(f"predictions/{i}.npz", archive)
                    if truth is not None:
                        out.write(
                            folder(models, key) / f"truth-{i}.npy",
                            f"references/{i}.npy",
                        )
