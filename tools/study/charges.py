"""Audit one-time generation and training and time an isolated calibration replay."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from study.protocol import models, private_root, sha, timestamp
from study.sandbox import CONTRACTS, model_path, read


def _measure(command: list[str], log: Path) -> float:
    start = perf_counter()
    with log.open("xb") as file:
        subprocess.run(
            command,
            stdout=file,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
            env={
                **os.environ,
                "PYTHONPATH": "src",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
    return perf_counter() - start


def _replay(folder: Path, family: str, cpu: int) -> ds.Record:
    prefix = sys.prefix
    directory = folder / family
    directory.mkdir(mode=0o700)
    steady = family == "poisson"
    path = Path("scripts", family + ("_diagnostics.py" if steady else "_comparison.py"))
    runner = ["taskset", "--cpu-list", str(cpu)]
    isolated = [
        *runner,
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        prefix,
        prefix,
        "--ro-bind",
        "/sys/devices/system",
        "/sys/devices/system",
        "--ro-bind",
        "/sys/class/net",
        "/sys/class/net",
        "--ro-bind",
        "/sys/devices/virtual/net",
        "/sys/devices/virtual/net",
        "--ro-bind",
        str(Path("src").resolve()),
        "/src",
        "--ro-bind",
        str(path.resolve()),
        "/query.py",
        "--ro-bind",
        str((CONTRACTS / "stage1-models.json").resolve()),
        "/research/contracts/stage1-models.json",
        "--ro-bind",
        str(model_path(family).resolve()),
        "/model.pt",
        "--bind",
        str(directory.resolve()),
        "/out",
        "--setenv",
        "PYTHONPATH",
        "/src",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PATH",
        prefix + "/bin:/usr/bin",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--chdir",
        "/",
        sys.executable,
        "-B",
        "/query.py",
    ]
    arguments = (
        ["query", "/out/raw.json", "--model", "/model.pt"]
        if steady
        else ["probe", "/model.pt", "/out/raw.json"]
    )
    query = _measure(isolated + arguments, folder / (family + ".query.log"))
    raw = str(directory / "raw.json")
    result = directory / "fitted.json"
    assessment = (
        ["assess", raw, "--output", str(result)]
        if steady
        else ["fit", raw, str(result)]
    )
    offline = _measure(
        [*runner, sys.executable, "-B", str(path), *assessment],
        folder / (family + ".fit.log"),
    )
    fitted = read(result)
    expected = read(CONTRACTS / (family + "-calibration.json"))

    def selected(row: ds.Record) -> ds.Record:
        return ds.obj(ds.obj(row["methods"])["assembled"]) if steady else row

    if selected(fitted)["cutoff"] != selected(expected)["cutoff"] or any(
        fitted[k] != expected[k]
        for k in ("model_sha256", "dataset_sha256", "family", "target", "rank")
    ):
        raise ValueError("Calibration changed on timed replay")
    return {
        "script": str(path),
        "script_sha256": sha(path),
        "record_sha256": sha(result),
        "proposal_seconds": query,
        "offline_seconds": offline,
        "calibration_seconds": query + offline,
        "cutoff": selected(fitted)["cutoff"],
        "groups": 64,
        "extra_validation_groups": 32 if steady else 0,
    }


def collect(folder: Path, cpu: int) -> ds.Record:
    weights = models()
    complete = read(Path(".local/s10-01/complete.json"))
    folder.mkdir(mode=0o700)
    results = {}
    for family in ds.BENCHMARKS:
        training = model_path(family).parent / "wall.json"
        generation = ds.obj(ds.obj(complete["families"])[family])
        results[family] = {
            "dataset_seconds": generation["seconds"],
            "dataset_groups": 480,
            "dataset_bytes": generation["bytes"],
            "training_seconds": read(training)["seconds"],
            "training_sha256": sha(training),
            "model_sha256": weights[family],
            **_replay(folder, family, cpu),
        }
        print(family, results[family]["calibration_seconds"], flush=True)
    return {
        "scope": "Private CPU study. No resource prices or client costs.",
        "generated_utc": timestamp(),
        "pinned_replay_cpu": cpu,
        "generation": "Full per-family S10 generation including reserved data, one-time conservative charge.",
        "training": "Original S11 isolated process including successful optimization and selection. No failed pilots.",
        "calibration": "Fresh timed replay of unchanged policy fit and query. Poisson includes two diagnostics and 32 extra validation groups.",
        "exclusions": [
            "human effort",
            "preliminary studies",
            "storage and backup services",
            "environment provisioning",
        ],
        "families": results,
    }


def cost_inputs() -> ds.Record:
    return ds.obj(read(Path("research/rehearsal/lifecycle-inputs.json"))["families"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--cpu", type=int, default=6)
    parser.add_argument(
        "--output", type=Path, default=Path("research/rehearsal/lifecycle-inputs.json")
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Specify a fresh output")
    measured = collect(private_root(args.name), args.cpu)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ds.write_json(args.output, measured)
