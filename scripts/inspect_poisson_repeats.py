"""Locate Poisson warm timing differences on separate S23 integration fixtures.

The original study is read only. A child process may log generation-2 collector
callbacks. Never disable, trigger or reconfigure garbage collection.
"""

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from study.evaluate import observations, unpack
from study.protocol import private_root, sha, timestamp, verify
from study.review import BASE, FREEZE
from study.sandbox import command, read, request

from scientific_solvers import dataset as ds
from scientific_solvers.development import REPEATS, assignments
from scientific_solvers.outcomes import observe
from scientific_solvers.strategy import METHODS

ARCHIVE = Path(".local/study-main-01")
ROUTES = (*METHODS, "cold_correction")
WATCH = """
import gc, importlib.util
from time import perf_counter
spec = importlib.util.spec_from_file_location('solver_worker', '/worker.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
events = []
settings = list(gc.get_threshold())
def stamp(phase, detail):
    if detail['generation'] == 2:
        events.append([phase, perf_counter()])
gc.callbacks.append(stamp)
try:
    worker.main()
finally:
    gc.callbacks.remove(stamp)
worker.ds.write_json(worker.OUT/'collection.json',{
    'events':events, 'threshold':settings, 'end_threshold':list(gc.get_threshold()),
    'end_enabled':gc.isenabled(),
})
"""


def intervals(events: list[object]) -> list[tuple[float, float]]:
    """Accept only complete, strictly ordered start and stop pairs."""
    pairs: list[tuple[float, float]] = []
    for a, b in zip(events[::2], events[1::2], strict=True):
        first, begin = ds.items(a)
        last, end = ds.items(b)
        start, stop = ds.number(begin), ds.number(end)
        if (
            (first, last) != ("start", "stop")
            or start >= stop
            or (pairs and start < pairs[-1][1])
        ):
            raise ValueError("Invalid collection clock")
        pairs.append((start, stop))
    return pairs


def warm_positions() -> dict[str, ds.Record]:
    """Describe the pre-existing pattern without resampling or deleting a run."""
    folder = ARCHIVE / "assessment"
    if (
        sha(folder / "observations.jsonl")
        != read(Path(BASE, "results/index.json"))["observations_sha256"]
    ):
        raise ValueError("Unmatched original measurements")
    bins: dict[str, list[list[ds.Record]]] = defaultdict(list)
    for row in observations(ARCHIVE, FREEZE, folder):
        if (
            row["intervention"] is not None
            or row["family"] != "poisson"
            or row["method"] not in ROUTES
        ):
            continue
        repeats = [ds.obj(ds.obj(row["repeats"])[k]) for k in REPEATS[1:]]
        if not all(r["returned"] for r in repeats):
            raise ValueError("A selected method is incomplete")
        bins[f"{row['profile']}/{row['method']}"].append(repeats)
    if len(bins) != 4 * len(ROUTES) or any(len(rows) != 64 for rows in bins.values()):
        raise ValueError("Incomplete population")
    result = {}
    for key, rows in bins.items():
        positions = [
            median(ds.number(r[i]["seconds"]) * 1000 for r in rows) for i in range(3)
        ]
        i = positions.index(max(positions))
        costs = {
            s: median(
                1000
                * (
                    ds.number(ds.obj(row[i]["stages"]).get(s, 0))
                    - median(
                        ds.number(ds.obj(x["stages"]).get(s, 0))
                        for x in row
                        if x is not row[i]
                    )
                )
                for row in rows
            )
            for s in {s for row in rows for r in row for s in ds.obj(r["stages"])}
        }
        result[key] = {
            "groups": len(rows),
            "median_ms": positions,
            "slowest_position": i + 1,
            "also_slowest_within_group": sum(
                ds.number(row[i]["seconds"])
                > max(ds.number(x["seconds"]) for x in row if x is not row[i])
                for row in rows
            ),
            "paired_stage_median_excess_ms": costs,
        }
    return result


def overlap(
    clock: list[tuple[float, float]], begin: float, end: float, elapsed: float
) -> list[float]:
    """Bound time inside the actual solve using the enclosing marker interval."""
    if elapsed <= 0 or elapsed > end - begin:
        raise ValueError("Check diagnostic execution time")
    observed = sum(
        max(0.0, min(stop, end) - max(start, begin)) for start, stop in clock
    )
    extra = end - begin - elapsed
    return [1000 * max(0.0, observed - extra), 1000 * min(elapsed, observed)]


def launch(child: Path, case: ds.Record, watched: bool, deadline: float) -> None:
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError("Diagnostic budget exhausted")
    child.mkdir(mode=0o700)
    args = command(child, case, 6)
    if args[-1] != "/worker.py":
        raise ValueError("Unknown sandbox entry point")
    if watched:
        args[-1:] = ["-c", WATCH]
    with (child / "process.log").open("xb") as target:
        subprocess.run(
            args,
            input=ds.encode(case),
            stdout=target,
            stderr=subprocess.STDOUT,
            timeout=min(remaining, 180),
            check=True,
        )


def process(child: Path, g: ds.Record, method: str, watched: bool) -> ds.Record:
    provider = read(child / "provider.json")
    if (
        provider["request_sha256"] != ds.digest(ds.encode(request(g, method, None)))
        or provider["offline_modules_visible"] is not False
        or provider["affinity"] != [6]
        or provider["policy_sha256"] != read(ARCHIVE / "freeze.json")["policy_sha256"]
    ):
        raise ValueError("Mismatched worker binding")
    if (
        not (child / "done.json").is_file()
        or (child / "collection.json").exists() != watched
    ):
        raise ValueError("Incomplete diagnostic worker")
    collection = read(child / "collection.json") if watched else None
    clock = intervals(ds.items(collection["events"])) if collection else []
    if collection is not None and (
        collection["end_enabled"] is not True
        or collection["threshold"] != collection["end_threshold"]
    ):
        raise ValueError("Collector state changed in child")
    elapsed = []
    pauses = []
    signatures = []
    for label in REPEATS:
        raw = unpack(child, label)
        item = observe(g, method, raw)
        signatures.append(
            {
                k: item[k]
                for k in (
                    "execution",
                    "runtime",
                    "validation",
                    "actions",
                    "field_sha256",
                )
            }
        )
        time = ds.number(item["seconds"])
        end = ds.number(read(child / (label + ".end"))["completed"])
        begin = ds.number(read(child / (label + ".start"))["at"])
        if item["execution"] != "SUCCESS":
            raise ValueError("Check diagnostic execution")
        elapsed.append(time * 1000)
        pauses.append(overlap(clock, begin, end, time))
    if any(v != signatures[0] for v in signatures[1:]):
        raise ValueError("Observed numerical drift between repeats")
    return {
        "signature": signatures[0],
        "ms": elapsed,
        "generation_two_overlap_ms": pauses if watched else None,
        "threshold": None if collection is None else collection["threshold"],
        "files_sha256": ds.digest(
            ds.encode({p.name: sha(p) for p in sorted(child.iterdir())})
        ),
    }


def run(root: Path, launch_workers: bool) -> ds.Record:
    started = perf_counter()
    verify(ARCHIVE, FREEZE, host_required=launch_workers)
    cases = [
        (g, m)
        for g, m, _ in assignments("integration")
        if g["benchmark"] == "poisson"
        and g["profile"] in ("id", "ood_parameter")
        and m in ROUTES
    ]
    if len(cases) != 20:
        raise ValueError("Check integration fixtures")
    plan: ds.Record = {
        "scope": "Exploratory follow-up after the private kit. No formal credit or change to frozen results.",
        "design": "Each pair uses a plain and passively observed worker. Order reverses by fixture. One cold then three warm calls per worker. No reruns.",
        "freeze_sha256": FREEZE,
        "script_sha256": sha(Path(__file__)),
        "cases": [[g["group_id"], m] for g, m in cases],
        "original": warm_positions(),
    }
    if launch_workers:
        root.mkdir(mode=0o700)
        ds.write_json(root / "plan.json", {**plan, "started_utc": timestamp()})
    saved = read(root / "plan.json")
    if saved != {**plan, "started_utc": ds.text(saved["started_utc"])}:
        raise ValueError("Changed probe inputs")
    pairs = []
    for i, (g, m) in enumerate(cases):
        measurements = {}
        order = ["plain", "watched"] if g["index"] == 0 else ["watched", "plain"]
        for label in order:
            child = root / f"{i:02}-{label}"
            if launch_workers:
                launch(child, request(g, m, None), label == "watched", started + 900)
            measurements[label] = process(child, g, m, label == "watched")
        if measurements["plain"]["signature"] != measurements["watched"]["signature"]:
            raise ValueError("Observer changed the result")
        pairs.append(
            {
                "fixture": g["group_id"],
                "profile": g["profile"],
                "method": m,
                "order": order,
                **measurements,
            }
        )
        if launch_workers and len(pairs) % 5 == 0:
            print(len(pairs), "pairs checked", flush=True)
    total = sum(p.stat().st_size for p in root.glob("*/*"))
    if total > 2**30:
        raise ValueError("Private storage limit exceeded")
    return {
        **plan,
        "plan_sha256": sha(root / "plan.json"),
        "worker_bytes": total,
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "--run", action="store_true", help="Run once in a new private directory"
    )
    args = parser.parse_args()
    base = private_root(args.name)
    if base == ARCHIVE or not base.name.startswith("study-poisson-clock-"):
        parser.error("Use a study-poisson-clock-* directory")
    summary = run(base, args.run)
    path = base / "summary.json"
    if args.run:
        ds.write_json(path, summary)
    if read(path) != summary:
        raise ValueError("Clock record no longer matches")
    print(
        sha(path),
        len(ds.items(summary["pairs"])),
        "pairs,",
        summary["worker_bytes"],
        "worker bytes",
    )
