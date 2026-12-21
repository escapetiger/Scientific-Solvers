"""A separate deterministic stress challenge with the frozen predictor and policy."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

from bridge import run, selected
from matrix import POLICY, binding, record
from roster import draw, roster
from scientific_solvers.development import PROFILES, _prior, groups
from scientific_solvers.strategy import in_domain
from score import assess, measurement

from scientific_solvers import dataset as ds


def cases():
    common = ((0.5, 1.5), (-0.25, 0.0, 0.25), (1.0, 1.25, 1.5), (0.0, 0.25, 0.5))
    for f, values, low, high in (
        ("poisson", (0.25, 0.4, 0.5, 2.0, 2.5, 3.0), 0.5, 2.0),
        ("heat", (0.01, 0.1, 0.15, 0.2), 0.01, 0.1),
    ):
        for a, beta, length, b, kappa in product(*common, values):
            shifts = int(length != 1) + int(b != 0) + int(not low <= kappa <= high)
            yield f, dict(A=a, beta=beta, L=length, b=b, kappa=kappa), shifts
    for a, beta, length, gamma, c, phase in product(
        *common, (-2.0, -1.5, -1.25, -0.5, 0.5, 1.25, 1.5, 2.0), (0.0, 0.125, 0.999999)
    ):
        shifts = int(length != 1) + int(gamma != 0) + int(abs(c) > 1.25)
        yield (
            "transport",
            dict(A=a, beta=beta, L=length, gamma=gamma, c=c, phase=phase),
            shifts,
        )


def challenge():
    seen = set(_prior())
    for name in ("integration", "rehearsal"):
        seen.update(g["group_id"] for g in groups(name))
    for f, profile, i in product(ds.BENCHMARKS, PROFILES, range(64)):
        seen.add(draw("accuracy-20261218", f, profile, i)["group"])
    seen.update(g["group"] for g in roster())
    result = []
    for i, (family, p, shifts) in enumerate(cases()):
        group = ds.physical_id(family, p)
        if group in seen or in_domain(family, p) != (shifts == 0):
            raise ValueError(f"Overlap or shift mismatch {family} {i}")
        result.append(
            dict(
                group=group,
                family=family,
                parameters=p,
                index=i,
                profile="id" if not shifts else f"shift_{shifts}",
            )
        )
        seen.add(group)
    if len(result) != 1836:
        raise ValueError("Check endpoint coverage")
    return result


def entries(plan):
    for g in plan:
        for route in ("neural", "hybrid") if g["index"] % 2 else ("hybrid", "neural"):
            yield g, route


def execute(root, output, plan):
    raw = (root / "gate/policy.json").read_bytes()
    if ds.digest(raw) != POLICY:
        raise ValueError("Wrong thresholds")
    gate = ds.decode(raw)
    models = {f: selected(root / "fit", f) for f in ds.BENCHMARKS}
    for f, model in models.items():
        if model.fingerprint != gate[f]["model"]:
            raise ValueError("Wrong checkpoint")
    before = binding()
    output.mkdir()
    (output / "fields").mkdir()
    (output / "plan.json").write_bytes(
        ds.encode(
            dict(
                experiment="corners",
                split="corners",
                scheduled=2 * len(plan),
                policy=POLICY,
                source=before,
                roster=ds.digest(ds.encode(plan)),
            )
        )
    )
    start = perf_counter()
    with (output / "calls.jsonl").open("xb") as file:
        for i, (g, route) in enumerate(entries(plan), 1):
            family = g["family"]
            threshold = gate[family]["cutoff"] if route == "hybrid" else None
            raw = run(family, g["parameters"], route, models[family], threshold)
            row = record(output, g, route, 0, None, raw)
            file.write(ds.encode(row))
            if row["seconds"] > 30.0:
                raise RuntimeError("Slow challenge query")
            if i % 400 == 0:
                print(i, family, perf_counter() - start, flush=True)
    if binding() != before:
        raise ValueError("Implementation changed during the challenge")
    (output / "done.json").write_bytes(
        ds.encode(
            dict(
                seconds=perf_counter() - start,
                records=ds.digest((output / "calls.jsonl").read_bytes()),
                count=2 * len(plan),
            )
        )
    )


def score(output, plan, dest):
    calls = (output / "calls.jsonl").read_bytes()
    if ds.digest(calls) != ds.decode((output / "done.json").read_bytes())["records"]:
        raise ValueError("Records changed")
    with dest.open("xb") as file:
        for (g, route), line in zip(entries(plan), calls.splitlines(), strict=True):
            r = json.loads(line)
            if (r["group"], r["route"], r["profile"]) != (
                g["group"],
                route,
                g["profile"],
            ):
                raise ValueError("Changed case or route")
            measured = None
            if r["field"] is not None:
                data = (output / "fields" / ds._hash(r["field"])).read_bytes()
                if ds.digest(data) != r["field"]:
                    raise ValueError("Field changed")
                measured = measurement(g["family"], g["parameters"], json.loads(data))
            file.write(ds.encode(assess(r, measured)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("plan", "run", "score"))
    args = parser.parse_args()
    plan = challenge()
    location = args.root / "groups/corners.json"
    if args.stage == "plan":
        with location.open("xb") as file:
            file.write(ds.encode(plan))
    elif ds.encode(plan) != location.read_bytes():
        raise ValueError("Endpoint roster changed")
    elif args.stage == "run":
        execute(args.root, args.root / "corners", plan)
    else:
        score(args.root / "corners", plan, args.root / "corners-scores.jsonl")
    print(args.stage, len(plan), ds.digest(ds.encode(plan)))
