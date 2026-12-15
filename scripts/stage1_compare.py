"""Separate paired query execution from subsequent offline assessment."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups


def job_spec():
    bundle = ds.decode(Path("research/contracts/stage1-models.json").read_bytes())
    dataset = ds.decode(Path("research/contracts/stage1-datasets.json").read_bytes())
    if bundle["dataset_sha256"] != dataset["complete_sha256"]:
        raise ValueError("Incompatible model and dataset identities")
    queries = {}
    models = {}
    paths = {}
    for f in ds.BENCHMARKS:
        rows = proposed_groups(f)
        if ds.digest(ds.encode(rows)) != dataset["families"][f]["groups_sha256"]:
            raise ValueError("Unexpected group design")
        queries[f] = {
            g["group_id"]: ds.parameters(g) for g in rows if g["role"] == "validation"
        }
        entry = bundle["trials"][f]
        models[f] = entry["model_sha256"]
        paths[f] = Path(".local") / entry["id"] / "selected.pt"
        if ds.digest(paths[f].read_bytes()) != models[f] or len(queries[f]) != 32:
            raise ValueError("Invalid trial inputs")
    return {
        "dataset": bundle["dataset_sha256"],
        "models": models,
        "queries": queries,
    }, paths


def execute(root):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("The query process requires Bubblewrap")
    job, models = job_spec()
    root.mkdir(mode=0o700)
    output = root / "outputs"
    output.mkdir(mode=0o700)
    with (root / "job.json").open("x") as stream:
        json.dump(job, stream, allow_nan=False)
    cmd = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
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
        str(Path("src").resolve()),
        "/src",
        "--ro-bind",
        str(Path("scripts/stage1_execute.py").resolve()),
        "/execute.py",
        "--ro-bind",
        str((root / "job.json").resolve()),
        "/job.json",
        "--bind",
        str(output.resolve()),
        "/out",
    ]
    for directory in (
        "/usr",
        sys.prefix,
        "/sys/devices/system",
        "/sys/class/net",
        "/sys/devices/virtual/net",
    ):
        cmd.extend(["--ro-bind", directory, directory])
    for f, path in models.items():
        cmd.extend(["--ro-bind", str(path.resolve()), f"/{f}.pt"])
    for key, value in {
        "PYTHONPATH": "/src",
        "PATH": sys.prefix + "/bin:/usr/bin",
        "HOME": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }.items():
        cmd.extend(["--setenv", key, value])
    start = perf_counter()
    subprocess.run(
        [*cmd, "--chdir", "/tmp", sys.executable, "-B", "/execute.py"],
        check=True,
        timeout=560,
    )
    wall = perf_counter() - start
    files = {p.name: ds.digest(p.read_bytes()) for p in output.iterdir()}
    ds.write_json(root / "completed.json", {"files": files, "wall_seconds": wall})


def score(root):
    from scientific_solvers.validation import assess_batch

    job, _ = job_spec()
    raw = (root / "job.json").read_bytes()
    output = root / "outputs"
    done = ds.decode((root / "completed.json").read_bytes())
    if ds.decode(raw) != job or done["files"] != {
        p.name: ds.digest(p.read_bytes()) for p in output.iterdir()
    }:
        raise ValueError("Unexpected job or altered execution record")
    if ds.decode((output / "execution.json").read_bytes()) != {
        "status": "complete",
        "scored": False,
        "job_sha256": ds.digest(raw),
    }:
        raise ValueError("Missing or invalid execution record")
    data = {"execution": done, "models": job["models"], "families": {}}
    for f in ds.BENCHMARKS:
        records = ds.decode((output / f"{f}.json").read_bytes())
        result = assess_batch(f, job["queries"][f], records)
        data["families"][f] = result
        print(f, result["summary"], flush=True)
        if "forced" in result:
            print("Controlled refusal", result["forced"], flush=True)
    ds.write_json(root / "scores.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["execute", "score"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    (execute if args.operation == "execute" else score)(args.root)
