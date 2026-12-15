"""Single-use CPU worker. Read one physical query from stdin in a private mount."""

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

LIMIT = 2**31
OUT = Path("/out")
CONTRACTS = Path("/contracts")


def peak() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def check() -> None:
    if peak() > LIMIT:
        raise MemoryError("Peak worker RSS exceeded the development limit")
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Need one logical CPU for the comparison")
    if any(Path(p).exists() for p in ("/data", "/.local", "/research")):
        raise PermissionError("Unexpected data mount")
    for name in (
        "assessment",
        "validation",
        "physical_metrics",
        "outcomes",
        "stage1",
        "development",
    ):
        if importlib.util.find_spec("scientific_solvers." + name) is not None:
            raise PermissionError("An offline module is visible")


def main() -> None:
    ready = perf_counter()
    request = ds.obj(
        ds.decode(sys.stdin.buffer.read()),
        {"benchmark", "parameters", "method", "intervention", "repeats"},
    )
    family = ds.text(request["benchmark"])
    method = ds.text(request["method"])
    p = ds.parameters(request)
    fault = request["intervention"]
    labels = ds.items(request["repeats"])
    if labels != (
        ["cold", "warm-1", "warm-2", "warm-3"] if fault is None else ["stress"]
    ):
        raise ValueError("Invalid repetition order")
    if fault is not None and type(fault) is not str:
        raise ValueError("Invalid intervention")
    check()
    policy = verify_binding(CONTRACTS)
    loading = perf_counter()
    operator = None
    if method != "classical":
        operator = load_operator(family, Path("/model.pt"), contracts=CONTRACTS)
        import torch

        if torch.get_num_threads() != 1:
            raise RuntimeError("Unexpected torch thread count")
    elif Path("/model.pt").exists():
        raise PermissionError("Classical run must have no model mount")
    loaded = perf_counter()
    check()
    ds.write_json(
        OUT / "provider.json",
        {
            "ready": ready,
            "loading": loading,
            "loaded": loaded,
            "model_seconds": loaded - loading,
            "affinity": sorted(os.sched_getaffinity(0)),
            "provider_peak": peak(),
            "request_sha256": ds.digest(ds.encode(request)),
            "policy_sha256": policy,
            "offline_modules_visible": False,
        },
    )
    for name in labels:
        label = ds.text(name)
        ds.write_json(OUT / f"{label}.start", {"at": perf_counter()})
        # The default SIGALRM disposition ends even a blocked native call.
        signal.setitimer(signal.ITIMER_REAL, 30.0)
        try:
            raw = run_case(family, p, method, operator, intervention=fault)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        completed = perf_counter()
        check()
        if method == "classical" and "torch" in sys.modules:
            raise RuntimeError("Classical control imported torch")
        if (method == "neural" or family == "transport") and "dolfinx" in sys.modules:
            raise RuntimeError("Unexpected native FEM dependency")
        started = perf_counter()
        encoded = ds.encode(raw)
        compressed = zstd.compress(encoded, level=3)
        with (OUT / f"{label}.json.zst").open("xb") as stream:
            stream.write(compressed)
        written = perf_counter()
        check()
        ds.write_json(
            OUT / f"{label}.end",
            {
                "completed": completed,
                "written": written,
                "bytes": len(compressed),
                "sha256": ds.digest(compressed),
                "raw_sha256": ds.digest(encoded),
                "encode_write_seconds": written - started,
                "peak_bytes": peak(),
                "execution": ds.obj(raw["execution"])["status"],
                "query_seconds": raw["wall_seconds"],
            },
        )
    ds.write_json(OUT / "done.json", {"at": perf_counter(), "peak_bytes": peak()})


if __name__ == "__main__":
    main()
