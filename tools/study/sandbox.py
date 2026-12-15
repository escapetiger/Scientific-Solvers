"""Launch a fresh one-CPU Linux worker with allow-listed read-only inputs."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.development import REPEATS, require_development

CONTRACTS = Path("research/contracts")
SOURCE = Path("src/scientific_solvers")
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def read(path: Path) -> ds.Record:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file {path.name}")
    return ds.obj(ds.decode(path.read_bytes()))


def model_path(family: str) -> Path:
    if family not in ds.BENCHMARKS:
        raise ValueError("Invalid benchmark")
    return Path(".local", f"s11-{family}-01", "selected.pt")


def request(group: ds.Record, method: str, fault: str | None) -> ds.Record:
    require_development(group)
    return {
        "benchmark": group["benchmark"],
        "parameters": ds.parameters(group),
        "method": method,
        "intervention": fault,
        "repeats": list(REPEATS) if fault is None else ["stress"],
    }


def command(
    output: Path,
    case: ds.Record,
    cpu: int,
    *,
    prefix: Path = Path(sys.prefix),
) -> list[str]:
    if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
        raise ValueError("Expected a fresh private output directory")
    if cpu not in os.sched_getaffinity(0):
        raise ValueError("Pinned CPU unavailable")
    prefix = prefix.resolve(strict=True)
    bwrap = shutil.which("bwrap")
    taskset = shutil.which("taskset")
    if not bwrap or not taskset:
        raise RuntimeError("Need Bubblewrap and taskset")
    args = [
        taskset,
        "--cpu-list",
        str(cpu),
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

    def bind(path: Path, dest: str) -> None:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid source {path.name}")
        args.extend(["--ro-bind", str(path.resolve()), dest])

    policy = read(CONTRACTS / "hybrid-policy.json")
    for module in ds.obj(policy["sources"]):
        if not module.isidentifier() or module in (
            "assessment",
            "validation",
            "stage1",
            "physical_metrics",
            "outcomes",
            "development",
        ):
            raise ValueError("Unexpected module in runtime view")
        bind(SOURCE / (module + ".py"), "/src/scientific_solvers/" + module + ".py")
    names = set(ds.obj(policy["contracts"]))
    if names != {"stage1-models", *(f + "-calibration" for f in ds.BENCHMARKS)}:
        raise ValueError("Unexpected contract mount")
    for name in sorted(names | {"hybrid-policy"}):
        bind(CONTRACTS / (name + ".json"), "/contracts/" + name + ".json")
    if case["method"] != "classical":
        bind(model_path(ds.text(case["benchmark"])), "/model.pt")
    bind(Path(__file__).with_name("worker.py"), "/worker.py")
    args.extend(["--bind", str(output.resolve()), "/out"])
    env = {k: "1" for k in THREAD_VARS}
    env.update(
        PYTHONPATH="/src",
        HOME="/tmp",
        XDG_CACHE_HOME="/tmp/cache",
        PATH=f"{prefix}/bin:/usr/bin",
        PYTHONHASHSEED="0",
        LANG="C.UTF-8",
    )
    for k, v in env.items():
        args.extend(["--setenv", k, v])
    args.extend(
        ["--chdir", "/", str(prefix / "bin/python"), "-B", "-s", "-P", "/worker.py"]
    )
    return args


def run_worker(
    output: Path,
    case: ds.Record,
    cpu: int,
    *,
    prefix: Path = Path(sys.prefix),
) -> ds.Record:
    """Bound startup and persistence too. Never discard an interrupted prefix."""
    args = command(output, case, cpu, prefix=prefix)
    raw = ds.encode(case)
    before = perf_counter()
    code = None
    try:
        process = subprocess.run(
            args, input=raw, capture_output=True, timeout=180, check=False
        )
        code = process.returncode
        logs = process.stdout + process.stderr
    except subprocess.TimeoutExpired as exc:
        logs = (exc.stdout or b"") + (exc.stderr or b"")
    end = perf_counter()
    if logs:
        with (output / "worker.log").open("xb") as stream:
            stream.write(logs)
    return {
        "started": before,
        "ended": end,
        "seconds": end - before,
        "exit_code": code,
        "outer_timeout": code is None,
        "alarm": code in (-signal.SIGALRM, 128 + signal.SIGALRM),
        "log_sha256": ds.digest(logs) if logs else None,
    }
