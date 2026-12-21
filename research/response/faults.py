"""Probe finite, delayed and unavailable predictions on the same development inputs."""

import argparse
import hashlib
import json
import resource
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from review import FAMILIES, POLICY, PROFILES, digest, key, lines, read, require, score

ROSTER = "c33b34f01b62ea1372131bf8add7b9a0f28c550f98ddfca2416e87d2690a2308"
STATES = ("clean", "bias", "interface", "unavailable", "recovery")


def schedule(root):
    source = root / "groups/reference-1.json"
    require(digest(source) == ROSTER, "Wrong perturbation roster")
    for i, g in enumerate(read(source)):
        offset = i % len(STATES)
        for state in STATES[offset:] + STATES[:offset]:
            yield g, state


def query(model, p, cutoff, state):
    from bridge import pack, provider, run
    from scientific_solvers.coordinated_heat import solve_heat
    from scientific_solvers.coordinated_poisson import solve_poisson
    from scientific_solvers.coordinated_transport import solve_transport
    from scientific_solvers.hybrid import Criterion
    from scientific_solvers.strategy import physical
    from scientific_solvers.trajectory import TrajectoryGate

    family = model.family
    if state in ("clean", "unavailable", "recovery"):
        injection = {"clean": None, "unavailable": "reject", "recovery": "recover"}
        return run(family, p, "hybrid", model, cutoff, intervention=injection[state])
    start = perf_counter()
    p = physical(family, p)
    predict = provider(model, p)
    b = p.get("b", 0.0)
    changed = False

    def perturb(region, *args):
        nonlocal changed
        y = predict(region, *args)
        if state == "interface" and region != 1:
            return y
        changed = True
        if family == "poisson":
            return tuple(b + 0.75 * (v - b) for v in y)
        where = (
            np.ones(len(y), dtype=bool)
            if state == "bias"
            else np.asarray(args[-1]) > 0.125
        )
        if not where.any():
            raise ValueError("Missing perturbed times")
        y[where] = b + 0.75 * (y[where] - b)
        return y

    if family == "poisson":
        result, status = solve_poisson(
            p, "hybrid", predict=perturb, criterion=Criterion(cutoff, 64)
        )
        field = pack(result)
    else:
        solve = solve_heat if family == "heat" else solve_transport
        field, status = solve(
            p, "hybrid", predict=perturb, gate=TrajectoryGate(family, cutoff)
        )
    elapsed = perf_counter() - start
    require(changed, "Perturbation was not applied")
    return dict(
        family=family,
        method="hybrid",
        intervention=state,
        execution=status,
        wall_seconds=elapsed,
        field=field,
        model_sha256=model.fingerprint,
    )


def execute(root, d):
    from bridge import selected
    from matrix import binding, record

    from scientific_solvers import dataset as ds

    require(digest(root / "gate/policy.json") == POLICY, "Policy changed")
    policy = read(root / "gate/policy.json")
    models = {f: selected(root / "fit", f) for f in FAMILIES}
    before = binding()
    require(before == read(root / "confirm-1/plan.json")["source"], "Changed solver")
    d.mkdir()
    (d / "fields").mkdir()
    with (d / "calls.jsonl").open("xb") as file:
        for i, (g, state) in enumerate(schedule(root), 1):
            f = g["family"]
            model = models[f]
            require(model.fingerprint == policy[f]["model"], "Changed model")
            result = query(model, g["parameters"], policy[f]["cutoff"], state)
            row = record(d, g, "hybrid", 0, state, result)
            file.write(ds.encode(row))
            if (
                row["seconds"] > 30
                or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 2 * 1024**2
            ):
                raise RuntimeError("Resource budget exceeded")
            if i % 160 == 0:
                print(i, f, flush=True)
    require(before == binding() and i == 1920, "Submission or denominator changed")
    (d / "done.json").write_bytes(
        ds.encode(
            dict(
                source=before,
                roster=ROSTER,
                count=i,
                observations=digest(d / "calls.jsonl"),
                script=digest(Path(__file__)),
            )
        )
    )


def evaluate(root, d):
    from score import assess, measurement

    from scientific_solvers import dataset as ds

    done = read(d / "done.json")
    require(
        digest(d / "calls.jsonl") == done["observations"]
        and digest(Path(__file__)) == done["script"],
        "Changed attempt",
    )
    with (d / "scores.jsonl").open("xb") as file:
        for (g, state), r in zip(schedule(root), lines(d / "calls.jsonl"), strict=True):
            require(key(r) == (g["group"], "hybrid", 0, state), "Wrong query or fault")
            m = None
            if r["field"] is not None:
                data = (d / "fields" / ds._hash(r["field"])).read_bytes()
                require(hashlib.sha256(data).hexdigest() == r["field"], "Changed field")
                m = measurement(g["family"], g["parameters"], json.loads(data))
            file.write(ds.encode(assess(r, m)))


def check(root, d):
    from independent import canonical, physical
    from summarize import stats, write_csv

    table = []
    rows = []
    gap = 0.0
    policy = read(root / "gate/policy.json")
    for (g, state), r, raw in zip(
        schedule(root), lines(d / "scores.jsonl"), lines(d / "calls.jsonl"), strict=True
    ):
        score(r)
        f = g["family"]
        require(
            key(r) == (g["group"], "hybrid", 0, state)
            and r["model"] == policy[f]["model"]
            and all(r[k] == v for k, v in raw.items())
            and r["profile"] == g["profile"]
            and f == r["family"],
            "Mismatched call",
        )
        if r["field"] is not None:
            field = canonical(d / "fields", r["field"], f, g["parameters"])
            exact = physical(f, g["parameters"], field)
            gap = max(gap, float(np.max(np.abs(exact - r["metrics"]["relative"]))))
        rows.append(r)
    require(
        len(rows) == 1920 and gap <= 1e-10, "Missing or inconsistent physical checks"
    )
    for state, f, profile in product(STATES, FAMILIES, PROFILES):
        rr = [
            r
            for r in rows
            if (r["intervention"], r["family"], r["profile"]) == (state, f, profile)
        ]
        require(len(rr) == 32, "Missing cases")
        table.append(dict(state=state, family=f, profile=profile, **stats(rr)))
    write_csv(d / "faults.csv", table)
    for state in STATES:
        rr = [r for r in rows if r["intervention"] == state]
        s = stats(rr)
        print(
            state,
            {
                k: s[k]
                for k in (
                    "passed",
                    "direct",
                    "corrections",
                    "fallbacks",
                    "peak",
                    "false_accepts",
                )
            },
        )
    print("Maximum independent check gap", gap)
    require(
        all(
            r["passed"]
            and r["accepted"]
            and (r["intervention"] != "recovery" or r["fallback"])
            for r in rows
        ),
        "A perturbation missed the target",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("run", "score", "check"))
    args = parser.parse_args()
    {"run": execute, "score": evaluate, "check": check}[args.phase](
        args.root, args.root / "faults"
    )
