"""Run one private serial trial with only the required data mounted."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds


def launch(family, root, trial, sha, reload_only):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("The training launcher needs Bubblewrap")
    cmd = [
        bwrap,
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
        sys.prefix,
        "/env",
        "--ro-bind",
        str(Path("src").resolve()),
        "/src",
        "--ro-bind",
        str(Path("scripts/stage1_trial.py").resolve()),
        "/trial.py",
        "--ro-bind" if reload_only else "--bind",
        str(trial.resolve()),
        "/out",
    ]
    if not reload_only:
        for name in ["complete.json", f"{family}/train", f"{family}/validation"]:
            source = root / name
            if source.resolve() != root.resolve() / name or any(
                p.is_symlink() for p in source.rglob("*")
            ):
                raise ValueError("Invalid training source")
            cmd.extend(["--ro-bind", str(source.resolve()), f"/data/{name}"])
    for key, value in {
        "PYTHONPATH": "/src",
        "PATH": "/env/bin:/usr/bin",
        "HOME": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "SS_TRIAL": "isolated",
    }.items():
        cmd.extend(["--setenv", key, value])
    cmd.extend(["--chdir", "/tmp", "/env/bin/python", "-B", "/trial.py", family, sha])
    if reload_only:
        cmd.append("--reload")
    subprocess.run(cmd, check=True, timeout=30 if reload_only else 1780)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=ds.BENCHMARKS)
    parser.add_argument("--root", type=Path, default=Path(".local/s10-01"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    sha = ds.decode(Path("research/contracts/stage1-datasets.json").read_bytes())[
        "complete_sha256"
    ]
    if args.reload:
        launch(args.family, args.root, args.output, sha, True)
    else:
        started = perf_counter()
        args.output.mkdir(mode=0o700)
        try:
            launch(args.family, args.root, args.output, sha, False)
        except (ValueError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
            ds.write_json(
                args.output / "failure.json",
                {"error": type(exc).__name__, "seconds": perf_counter() - started},
            )
            raise
        ds.write_json(args.output / "wall.json", {"seconds": perf_counter() - started})
