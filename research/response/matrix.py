"""Run a fixed development matrix, recording fields before offline scoring."""

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

from bridge import run, selected
from roster import roster
from scientific_solvers.benchmark import (
    INTERVENTIONS,
    load_operator,
    run_case,
    verify_binding,
)
from scientific_solvers.development import ABLATIONS, PROFILES
from scientific_solvers.outcomes import _trace
from scientific_solvers.strategy import METHODS

from scientific_solvers import dataset as ds

POLICY = "cd6fa500c00eff8d5473d05bcf570d55429e62c86ff5406cc9f7ac1bf389e188"
CONTRACTS = Path("research/contracts")


def groups(directory, split):
    canonical = [g for g in roster() if g["split"] == split]
    if (
        not canonical
        or ds.encode(canonical) != (directory / f"{split}.json").read_bytes()
    ):
        raise ValueError("Invalid development roster")
    return canonical


def schedule(group, experiment):
    if experiment == "interventions":
        if group["profile"] == "id" and group["index"] == 0:
            for fault in INTERVENTIONS:
                yield "hybrid", 0, fault
            yield "no_fallback", 0, "recover"
        return
    if experiment == "ablation":
        methods = ABLATIONS
    else:
        methods = METHODS
    i = group["index"]
    offset = (
        i // 2
        + i % 2
        + ds.BENCHMARKS.index(group["family"])
        + PROFILES.index(group["profile"])
    )
    for repeat in range(4 if experiment == "confirm-1" else 1):
        rotation = (offset + repeat) % len(methods)
        for method in methods[rotation:] + methods[:rotation]:
            yield method, repeat, None
    if experiment != "ablation":
        yield "prior", 0, None


def key(group, route, repeat, fault):
    return group["group"], route, repeat, fault


def binding():
    """Identify both source trees, including the unchanged partition implementations."""
    payload = {}
    for label, root in (
        ("current", Path("src/scientific_solvers")),
        ("study", Path(ds.__file__).parent),
        ("adapter", Path(__file__).parent),
    ):
        for path in root.rglob("*.py"):
            if label == "adapter" and path.name not in (
                "roster.py",
                "bridge.py",
                "matrix.py",
            ):
                continue
            payload[f"{label}/{path.relative_to(root)}"] = ds.digest(path.read_bytes())
    return ds.digest(ds.encode(payload))


def models(directory):
    raw = (directory / "gate/policy.json").read_bytes()
    if ds.digest(raw) != POLICY:
        raise ValueError("Wrong calibration digest")
    policy = ds.decode(raw)
    old, new, costs = {}, {}, {}
    for family in ds.BENCHMARKS:
        start = perf_counter()
        new[family] = selected(directory / "fit", family)
        load = perf_counter() - start
        if new[family].fingerprint != policy[family]["model"]:
            raise ValueError("Uncalibrated model")
        start = perf_counter()
        old[family] = load_operator(
            family, Path(f".local/s11-{family}-01/selected.pt"), contracts=CONTRACTS
        )
        costs[family] = dict(prior_seconds=perf_counter() - start, new_seconds=load)
    return new, old, costs, policy


def record(output, g, route, repeat, fault, raw):
    """Check execution and actions. No reference field or measured error is available."""
    family = g["family"]
    stage = _trace(family, raw["method"], raw)
    payload = raw["field"]
    field = None
    if payload is not None:
        # Keep identical repeats once. Count all queries and compare their exact digests.
        data = json.dumps(
            payload, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
        field = hashlib.sha256(data).hexdigest()
        f = output / "fields" / field
        if not f.exists():
            with f.open("xb") as file:
                file.write(data)
        elif f.read_bytes() != data:
            raise ValueError("Field digest does not match stored bytes")
    return dict(
        group=g["group"],
        family=family,
        profile=g["profile"],
        index=g["index"],
        route=route,
        repeat=repeat,
        intervention=fault,
        model=raw["model_sha256"],
        field=field,
        message=raw["execution"]["message"],
        **stage,
    )


def execute(directory, experiment, output):
    started = perf_counter()
    output.mkdir()
    (output / "fields").mkdir()
    split = "pilot" if experiment in ("ablation", "interventions") else experiment
    plan = groups(directory / "groups", split)
    before = binding()
    expected = sum(1 for g in plan for _ in schedule(g, experiment))
    archive = verify_binding(CONTRACTS)
    models_new, old, costs, policy = models(directory)
    meta = dict(
        experiment=experiment,
        split=split,
        scheduled=expected,
        source=before,
        archive=archive,
        policy=POLICY,
        roster=ds.digest(ds.encode(plan)),
        old={f: o.model_sha256 for f, o in old.items()},
        loads=costs,
        platform=platform.machine(),
        python=sys.version.split()[0],
        affinity=sorted(os.sched_getaffinity(0)),
        timer="perf_counter",
    )
    (output / "plan.json").write_bytes(ds.encode(meta))
    done = 0
    with (output / "calls.jsonl").open("xb") as calls:
        for g in plan:
            p = g["parameters"]
            family = g["family"]
            for route, repeat, fault in schedule(g, experiment):
                if route == "prior":
                    raw = run_case(family, p, "neural", old[family])
                else:
                    model = None if route == "classical" else models_new[family]
                    threshold = (
                        None
                        if route in ("classical", "neural", "corrected")
                        else policy[family]["cutoff"]
                    )
                    raw = run(family, p, route, model, threshold, intervention=fault)
                row = record(output, g, route, repeat, fault, raw)
                calls.write(ds.encode(row))
                done += 1
                if (
                    row["seconds"] > 30
                    or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 2 * 1024**2
                ):
                    raise RuntimeError("Query time or worker memory exceeded")
            calls.flush()
            if g["index"] % 16 == 15 or (split == "pilot" and g["index"] == 7):
                print(
                    family,
                    g["profile"],
                    done,
                    expected,
                    round(perf_counter() - started, 2),
                    flush=True,
                )
    if expected != done or before != binding():
        raise ValueError("Submission or schedule changed during execution")
    (output / "done.json").write_bytes(
        ds.encode(
            dict(
                count=done,
                records=ds.digest((output / "calls.jsonl").read_bytes()),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                seconds=perf_counter() - started,
            )
        )
    )
    print("Completed", done, experiment, before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "experiment",
        choices=("pilot", "ablation", "interventions", "confirm-1", "replicate-1"),
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    execute(args.directory, args.experiment, args.output)
