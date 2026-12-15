"""Run local replay checks with a read-only existing prefix and explicit input mounts."""

import os
import subprocess
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from study.sandbox import THREAD_VARS


def check_path(path: Path) -> Path:
    if path.is_symlink() or path.absolute() != path.resolve(strict=True):
        raise ValueError(f"Untrusted path for {path.name}")
    return path.resolve(strict=True)


def isolated(
    prefix: Path,
    cpu: int,
    mounts: dict[str, Path],
    args: list[str],
    *,
    log: Path,
    output: Path | None = None,
    stdin: bytes | None = None,
    environment: dict[str, str] | None = None,
    timeout: int = 180,
) -> ds.Record:
    """No environment writes, user-site imports or external connections."""
    prefix = check_path(prefix)
    if cpu not in os.sched_getaffinity(0) or not (prefix / "bin/python").is_file():
        raise ValueError("Unavailable CPU or Python prefix")
    cmd = [
        "taskset",
        "--cpu-list",
        str(cpu),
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
        "--dir",
        "/work",
        "--ro-bind",
        str(prefix),
        str(prefix),
        "--ro-bind",
        "/sys/devices/system",
        "/sys/devices/system",
        "--ro-bind",
        "/sys/class/net",
        "/sys/class/net",
        "--ro-bind",
        "/sys/devices/virtual/net",
        "/sys/devices/virtual/net",
    ]
    for name, src in mounts.items():
        dest = Path(name)
        if (
            not dest.is_absolute()
            or ".." in dest.parts
            or str(dest) != name
            or dest.parts[1:2]
            not in (
                ("work",),
                ("package",),
                ("out",),
                ("models",),
                ("data",),
                ("contracts",),
            )
        ):
            raise ValueError("Unexpected replay input target")
        cmd.extend(["--ro-bind", str(check_path(src)), name])
    if output is not None:
        if "/out" in mounts or not output.is_dir() or any(output.iterdir()):
            raise ValueError("Require one new private output")
        cmd.extend(["--bind", str(check_path(output)), "/out"])
    env = {k: "1" for k in THREAD_VARS}
    env.update(
        PYTHONPATH="/package",
        PYTHONHASHSEED="0",
        LANG="C.UTF-8",
        HOME="/tmp",
        XDG_CACHE_HOME="/tmp/cache",
        PATH=f"{prefix}/bin:/usr/bin",
    )
    if environment:
        env.update(environment)
    for k, v in env.items():
        cmd.extend(["--setenv", k, v])
    cmd.extend(
        ["--chdir", "/work", str(prefix / "bin/python"), "-B", "-s", "-P", *args]
    )
    begin = perf_counter()
    with log.open("xb") as stream:
        outcome = subprocess.run(
            cmd,
            input=stdin,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    elapsed = perf_counter() - begin
    if outcome.returncode:
        raise RuntimeError(
            f"Isolated check failed with {outcome.returncode}. Inspect {log}"
        )
    return {
        "seconds": elapsed,
        "exit_code": outcome.returncode,
        "log_sha256": ds.digest(log.read_bytes()),
    }
