"""Replay the frozen T005 training lineage from the retained private inputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require_digest(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def replay(output):
    repo = Path.cwd()
    local = repo / ".local"
    original = local / "t005-cpu-01"
    parent = local / "t005-input-scaling-02"
    frozen = local / "t005-autonomous-01"
    inputs = (
        original,
        parent,
        frozen,
        local / "t005-cadence-01",
        local / "t006-autonomous-03",
        repo / "src",
    )
    if any(output.is_relative_to(path) for path in inputs):
        raise ValueError("Choose a replay directory outside the retained input trees")
    provenance = read(frozen / "continuation-provenance.json")
    config = read(original / "training-01/configuration.json")
    catalog = read(original / "data/catalog.json")
    require_digest(original / "data/catalog.json", config["dataset_sha256"])
    require_digest(original / "memberships.json", config["memberships_sha256"])
    if (
        sorted(row["role"] for row in catalog["instances"])
        != ["train"] * 8 + ["validation"] * 4
    ):
        raise ValueError(
            "The replay needs the original eight training and four validation cases"
        )

    output.mkdir(mode=0o700)
    src = output / "src/scientific_solvers"
    shutil.copytree(
        repo / "src/scientific_solvers",
        src,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (output / "scripts").mkdir()
    bundle = original / "data" / catalog["source"]["bundle"]["uri"]
    require_digest(bundle, catalog["source"]["bundle"]["sha256"])
    sources = read(bundle)
    for name, digest in config["source"]["sha256"].items():
        dest = (output / "scripts" if name == "t005_deeponet.py" else src) / name
        dest.write_text(sources[name])
        require_digest(dest, digest)
    (src / "dataset.py").write_text(sources["dataset.py"])

    private = output / ".local"
    data = private / original.name
    shutil.copytree(original / "data", data / "data")
    shutil.copyfile(original / "memberships.json", data / "memberships.json")
    (data / "training-01").mkdir()
    for name in ("configuration.json", "checkpoint.pt", "checkpoint.json"):
        shutil.copyfile(original / "training-01" / name, data / "training-01" / name)
    cadence = private / "t005-cadence-01"
    cadence.mkdir()
    shutil.copyfile(local / cadence.name / "report.json", cadence / "report.json")

    # The historical B launcher checks the paired control at initialization.
    arm = private / parent.name
    (arm / "A").mkdir(parents=True)
    for name in ("initial.pt", "initial.json", "identity.json"):
        shutil.copyfile(parent / "A" / name, arm / "A" / name)
    shutil.copyfile(parent / "compare.py", arm / "compare.py")
    require_digest(
        arm / "compare.py", read(parent / "B/experiment.json")["launcher_sha256"]
    )

    env = dict(
        os.environ,
        PYTHONPATH=str(src.parent),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(script, *args):
        with (output / (script.stem + ".log")).open("x") as log:
            subprocess.run(
                [sys.executable, "-B", script, *args],
                cwd=output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=65,
                check=True,
            )

    run(arm / "compare.py", "B")
    require_digest(
        arm / "B/selected.pt",
        read(frozen / "plan.json")["config"]["continuation_parent_sha256"],
    )

    # This file contains source code. Only the recorded Torch implementation is used.
    continuation_sources = read(local / "t006-autonomous-03/data/source-bundle.json")
    for name, digest in provenance["implementation_sha256"].items():
        dest = src / name
        if name == "_deeponet_torch.py":
            dest.write_text(continuation_sources[name])
        else:
            shutil.copyfile(repo / "src/scientific_solvers" / name, dest)
        require_digest(dest, digest)
    continuation = private / frozen.name
    continuation.mkdir()
    shutil.copyfile(frozen / "resume.py", continuation / "resume.py")
    require_digest(continuation / "resume.py", provenance["continuation_script_sha256"])
    run(continuation / "resume.py")
    require_digest(continuation / "selected.pt", provenance["checkpoint_sha256"])
    actual, expected = (read(p / "report.json") for p in (continuation, frozen))
    for key in ("metrics", "selected_step", "mean", "history"):
        if actual[key] != expected[key]:
            raise ValueError(f"Training replay differs at {key}")
    for index in range(8, 12):
        name = f"prediction-{index}.json"
        require_digest(continuation / name, sha(frozen / name))
    print("Selected step", actual["selected_step"], "mean relative L2", actual["mean"])
    print("Reproduced checkpoint SHA256", sha(continuation / "selected.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New private replay directory"
    )
    replay(parser.parse_args().output.resolve())
