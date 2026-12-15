"""Private wheel replay worker. Reads physical queries only and exports detached records."""

import importlib.util
import os
import resource
import signal
import sys
from compression import zstd
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import load_operator, run_case, verify_binding

OUT = Path("/out")
CONTRACTS = Path("/contracts")


def check() -> int:
    if (
        Path(ds.__file__).parent != Path("/package/scientific_solvers")
        or len(os.sched_getaffinity(0)) != 1
    ):
        raise RuntimeError("Incorrect package or CPU origin")
    if any(
        Path(p).exists()
        for p in ("/data", "/work/.local", "/research", "/work/research")
    ):
        raise PermissionError("Data stores must be absent")
    for name in (
        "assessment",
        "validation",
        "physical_metrics",
        "outcomes",
        "development",
        "stage1",
        "transport_reference",
    ):
        if importlib.util.find_spec("scientific_solvers." + name) is not None:
            raise PermissionError("Offline module mounted in runtime")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if rss > 2**31:
        raise MemoryError("Worker RSS above limit")
    return rss


def main() -> None:
    started = perf_counter()
    family, kind = sys.argv[1:]
    if family not in ds.BENCHMARKS or kind not in ("classical", "operator"):
        raise ValueError("Invalid wheel replay mode")
    check()
    policy = verify_binding(CONTRACTS)
    operator = None
    path = Path("/models/selected.pt")
    if kind == "operator":
        operator = load_operator(family, path, contracts=CONTRACTS)
        import torch

        if torch.get_num_threads() != 1:
            raise RuntimeError("Thread count mismatch")
    elif path.exists():
        raise PermissionError("Unexpected checkpoint")
    queries = ds.rows(ds.decode(sys.stdin.buffer.read()))
    if not queries:
        raise ValueError("No matching queries")
    with zstd.open(OUT / "records.jsonl.zst", "xb", level=3) as stream:
        for record in queries:
            ds.obj(record, {"benchmark", "parameters", "method", "intervention"})
            method = ds.text(record["method"])
            p = ds.parameters(record)
            fault = record["intervention"]
            if family != record["benchmark"] or (kind == "classical") != (
                method == "classical"
            ):
                raise ValueError("Unpaired route request")
            signal.setitimer(signal.ITIMER_REAL, 30)
            try:
                raw = run_case(
                    family,
                    p,
                    method,
                    operator,
                    intervention=None if fault is None else ds.text(fault),
                )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if operator is None and "torch" in sys.modules:
                raise RuntimeError("Unexpected classical dependency")
            if family == "transport" and "dolfinx" in sys.modules:
                raise RuntimeError("Unexpected finite element dependency")
            stream.write(
                ds.encode(
                    {"request_sha256": ds.digest(ds.encode(record)), "response": raw}
                )
            )
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2**31:
                raise MemoryError("Replay exceeded the RSS cap")
    ds.write_json(
        OUT / "done.json",
        {
            "policy": policy,
            "count": len(queries),
            "seconds": perf_counter() - started,
            "peak_bytes": check(),
            "origin": str(Path(ds.__file__).parent),
            "cpu": sorted(os.sched_getaffinity(0)),
            "estimated_speedup": None,
            "offline_modules_visible": False,
        },
    )


if __name__ == "__main__":
    main()
