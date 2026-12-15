"""Rebuild authorized Stage 1 fields without mounting any precomputed dataset."""

import importlib
import os
import resource
import sys
from compression import zstd
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups


def main() -> None:
    family, mode = sys.argv[1:]
    if family not in ds.BENCHMARKS or mode not in ("sample", "all"):
        raise ValueError("Unknown regeneration mode")
    if any(
        Path(p).exists()
        for p in ("/data", "/work/.local", "/research", "/models", "/contracts")
    ):
        raise PermissionError("No reference or model mounts allowed")
    if len(os.sched_getaffinity(0)) != 1 or Path(ds.__file__).parent != Path(
        "/package/scientific_solvers"
    ):
        raise RuntimeError("Missing CPU affinity or incorrect import origin")
    source = importlib.import_module("stage1_datasets")
    start = perf_counter()
    count = 0
    roles = ("train", "validation", "calibration")
    groups = proposed_groups(family)
    with zstd.open("/out/fields.jsonl.zst", "xb", level=3) as stream:
        for role in roles:
            selected = [g for g in groups if g["role"] == role]
            for group in selected if mode == "all" else selected[:1]:
                p = ds.parameters(group)
                report, field = source.solve(family, p, False)
                check = ds._assessment(report, family, role)
                if (
                    report["status"] != "SUCCESS"
                    or check["status"] != "PASS"
                    or perf_counter() - start > 600
                    or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2**31
                ):
                    raise RuntimeError(
                        f"Data regeneration failed at {group['group_id']}"
                    )
                clean = ds._field(
                    field, family, [] if family == "poisson" else list(ds.TIMES), p["L"]
                )
                stream.write(
                    ds.encode(
                        {
                            "group_id": group["group_id"],
                            "role": role,
                            "assessment": check,
                            "field": clean,
                        }
                    )
                )
                count += 1
    ds.write_json(
        Path("/out/done.json"),
        {
            "family": family,
            "mode": mode,
            "fields": count,
            "seconds": perf_counter() - start,
            "peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "input_data_mounted": False,
            "roles": list(roles),
        },
    )


if __name__ == "__main__":
    main()
