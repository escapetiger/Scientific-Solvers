"""Assemble an internal, self-contained development demonstration from reviewed files."""

import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from review import POLICY

VERSION = "0.8.0.dev0"
TOP = f"Scientific-Solvers-{VERSION}-accuracy"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def contents(root, sdist):
    path = Path(__file__).parent
    with tarfile.open(sdist) as archive:
        for member in archive:
            relative = PurePosixPath(member.name).relative_to(
                f"scientific_solvers-{VERSION}"
            )
            if not member.isfile() or ".." in relative.parts or relative.is_absolute():
                raise ValueError("Invalid source archive")
            if str(relative) == "PKG-INFO":
                continue
            if (
                relative.parts[0]
                not in {
                    "src",
                    "tests",
                    "docs",
                    "scripts",
                    "examples",
                    "README.md",
                    ".gitignore",
                    "pyproject.toml",
                }
                or relative.suffix in {".npz", ".h5", ".pt", ".pkl", ".hdf5"}
                or ".local" in relative.parts
            ):
                raise ValueError(relative)
            data = archive.extractfile(member).read()
            if data != Path(relative).read_bytes():
                raise ValueError(f"Stale source archive member {relative}")
            yield str(relative), data
    for script in sorted((root / "src/scientific_solvers").rglob("*.py")):
        yield str(Path("study") / script.relative_to(root / "src")), script.read_bytes()
    for name in (
        "bridge.py",
        "calibrate.py",
        "demo.py",
        "envelope.py",
        "recovery.py",
        "independent.py",
        "guard.py",
        "faults.py",
        "review.py",
        "matrix.py",
        "portable.py",
        "roster.py",
        "score.py",
        "training.py",
        "retrain.sh",
        "cells.csv",
        "spectra.csv",
        "stages.csv",
        "times.csv",
        "references.csv",
        "faults.csv",
        "guard.csv",
        "previous.csv",
        "results.json",
    ):
        yield f"research/response/{name}", (path / name).read_bytes()
    yield "KIT.md", (path / "kit.md").read_bytes()
    for name in (
        "train",
        "validation",
        "calibration",
        "pilot",
        "confirm-1",
        "replicate-1",
        "corners",
        "reference-1",
    ):
        yield f"groups/{name}.json", (root / f"groups/{name}.json").read_bytes()
    policy = (root / "gate/policy.json").read_bytes()
    if sha(policy) != POLICY:
        raise ValueError("Unrecognized policy")
    yield "gate/policy.json", policy
    yield "envelope.json", (root / "envelope.json").read_bytes()
    for family, spec in json.loads(policy).items():
        uid = spec["model"]
        data = (root / f"fit/{uid}.json").read_bytes()
        if sha(data) != uid or family != json.loads(data)["family"]:
            raise ValueError("Wrong weights")
        yield f"fit/{uid}.json", data


def build(root, sdist, out):
    files = {}
    for key, data in contents(root, sdist):
        if key in files:
            raise ValueError("Duplicate member")
        files[key] = data
    files["SHA256SUMS"] = "".join(
        f"{sha(data)}  {key}\n" for key, data in sorted(files.items())
    ).encode()
    file = out / (TOP + ".zip")
    with zipfile.ZipFile(file, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for k, data in sorted(files.items()):
            info = zipfile.ZipInfo(f"{TOP}/{k}", (2026, 12, 21, 0, 0, 0))
            info.external_attr = 0o100600 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(file) as z:
        if z.testzip() is not None or len(files) != len(z.infolist()):
            raise ValueError("Corrupt demonstration archive")
        for k, data in files.items():
            if z.read(f"{TOP}/{k}") != data:
                raise ValueError("Archive content changed")
    with (out / (file.name + ".sha256")).open("x") as f:
        print(sha(file.read_bytes()), file.name, sep="  ", file=f)
    print(file, len(files), file.stat().st_size, sha(file.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("sdist", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.sdist, args.out)
