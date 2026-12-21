"""Evaluate the supplemental periodic estimator and the single DG recovery policy."""

import argparse
import hashlib
import json
import resource
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from faults import ROSTER, STATES
from review import (
    FAMILIES,
    POLICY,
    PROFILES,
    digest,
    lines,
    read,
    require,
    selected,
)

TESTS = (*STATES, "reverse")


def roster(root):
    from corners import challenge
    from roster import draw, roster
    from scientific_solvers.development import _prior, groups

    excluded = set(_prior())
    for name in ("integration", "rehearsal"):
        excluded.update(g["group_id"] for g in groups(name))
    for f, profile, i in product(FAMILIES, PROFILES, range(64)):
        excluded.add(draw("accuracy-20261218", f, profile, i)["group"])
    excluded.update(g["group"] for g in roster())
    excluded.update(g["group"] for g in challenge())
    previous = root / "groups/reference-1.json"
    require(digest(previous) == ROSTER, "Original roster differs")
    rows = []
    for g in read(previous):
        excluded.add(g["group"])
        if g["family"] == "transport":
            rows.append(g)
    for profile, i in product(PROFILES, range(32)):
        g = draw("response-20261221:guard-1", "transport", profile, i)
        require(g["group"] not in excluded, "Overlapping new group")
        excluded.add(g["group"])
        rows.append(dict(g, split="guard-1"))
    return rows


def schedule(rows):
    for i, g in enumerate(rows):
        j = i % len(TESTS)
        for state in TESTS[j:] + TESTS[:j]:
            yield g, state


def candidate(p, model, cutoff, state):
    from bridge import provider
    from scientific_solvers.coordinated_transport import solve_transport
    from scientific_solvers.outcomes import _trace
    from scientific_solvers.trajectory import TrajectoryGate

    start = perf_counter()
    source = dict(p, c=-p["c"]) if state == "reverse" else p
    predict = provider(model, source, unavailable=state in ("unavailable", "recovery"))

    def proposal(region, edges, ids, times):
        values = predict(region, edges, ids, times)
        if state == "bias":
            values *= 0.75
        elif state == "interface" and region == 1:
            values[np.asarray(times) > 0.125] *= 0.75
        return values

    field, status = solve_transport(
        p,
        "no_fallback",
        predict=proposal,
        gate=TrajectoryGate("transport", cutoff),
        fail_correction_step=1 if state == "recovery" else None,
    )
    elapsed = perf_counter() - start
    require(
        status["status"] == ("FAILED" if state == "recovery" else "SUCCESS"),
        "Unexpected solver status",
    )
    raw = dict(
        field=field,
        family="transport",
        method="no_fallback",
        execution=status,
        wall_seconds=elapsed,
        model_sha256=model.fingerprint,
        intervention=state,
    )
    stats = _trace("transport", "no_fallback", raw)
    require(not stats["fallback"], "Multiple fallbacks")
    if field is None:
        return None, stats
    require(
        field["times"] == [0, 0.0625, 0.125, 0.25]
        and np.allclose(
            field["edges"], np.linspace(0, p["L"], 513), rtol=0, atol=2e-14
        ),
        "Incomplete proposal grid",
    )
    return np.array(field["values"]), stats


def save(d, field):
    if field is None:
        return None
    require(
        field.shape == (4, 512)
        and field.dtype == np.float64
        and np.isfinite(field).all(),
        "Invalid field",
    )
    buf = field.astype("<f8", copy=False).tobytes()
    uid = hashlib.sha256(buf).hexdigest()
    filename = d / "fields" / uid
    if not filename.exists():
        with filename.open("xb") as file:
            file.write(buf)
    return uid


def load(d, uid):
    if uid is None:
        return None
    require(len(uid) == 64 and uid.isalnum(), "Bad identifier")
    buf = (d / "fields" / uid).read_bytes()
    require(hashlib.sha256(buf).hexdigest() == uid, "Field changed")
    return np.frombuffer(buf, dtype="<f8").reshape(4, 512)


def write(file, row):
    print(json.dumps(row, sort_keys=True, allow_nan=False), file=file, flush=True)


def run(root, d):
    from bridge import selected
    from matrix import binding

    gate = root / "gate/policy.json"
    require(digest(gate) == POLICY, "Policy changed")
    policy = read(gate)["transport"]
    model = selected(root / "fit", "transport")
    require(model.fingerprint == policy["model"], "Wrong checkpoint")
    groups = roster(root)
    require(len(groups) == 256, "Missing transport queries")
    (d / "fields").mkdir()
    with (d / "plan.json").open("x") as file:
        write(
            file, dict(groups=groups, script=digest(Path(__file__)), source=binding())
        )
    with (d / "candidates.jsonl").open("x") as file:
        for i, (g, state) in enumerate(schedule(groups), 1):
            values, stats = candidate(g["parameters"], model, policy["cutoff"], state)
            write(
                file,
                dict(group=g["group"], state=state, candidate=save(d, values), **stats),
            )
            if i % 192 == 0:
                print(i, g["split"], g["profile"])
            require(
                stats["seconds"] < 30
                and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 2 * 1024**2,
                "Query budget exceeded",
            )
    require(binding() == read(d / "plan.json")["source"], "Changed solver")


def records(d, name):
    plan = read(d / "plan.json")
    require(plan["script"] == digest(Path(__file__)), "Protocol changed")
    for (g, state), row in zip(schedule(plan["groups"]), lines(d / name), strict=True):
        require((g["group"], state) == (row["group"], row["state"]), "Unexpected query")
        yield g, row


def recover(d):
    from examples.parameterized import checked_transport

    with (d / "selected.jsonl").open("x") as file:
        for g, r in records(d, "candidates.jsonl"):
            p = g["parameters"]
            v = load(d, r["candidate"])
            start = perf_counter()
            decision = checked_transport(p, v)
            elapsed = perf_counter() - start
            require(elapsed + r["seconds"] < 30, "Total timeout")
            write(
                file,
                dict(
                    r,
                    selected=save(d, decision.values),
                    recovered=decision.recovered,
                    policy_seconds=elapsed,
                    bounds=decision.bounds.tolist(),
                    proposal_bounds=(
                        None
                        if decision.proposal_bounds is None
                        else decision.proposal_bounds.tolist()
                    ),
                ),
            )


def evaluate(d):
    from score import measurement

    with (d / "scores.jsonl").open("x") as file:
        for g, r in records(d, "selected.jsonl"):
            p = g["parameters"]
            values = load(d, r["selected"])
            field = dict(
                times=[0, 0.0625, 0.125, 0.25],
                edges=np.linspace(0, p["L"], 513).tolist(),
                values=values.tolist(),
            )
            metric = measurement("transport", p, field)
            write(file, dict(r, metrics=metric))


def compare(p, values, reported=None):
    from examples.parameterized import TIMES, initial_averages
    from independent import physical

    from scientific_solvers import transport_bounds

    estimate = transport_bounds(
        initial_averages(p),
        values,
        speed=p["c"],
        length=p["L"],
        times=TIMES,
        max_mode=3 if p["gamma"] else 2,
    )
    if reported is not None:
        require(np.array_equal(estimate, reported), "Different runtime estimate")
    errors = physical("transport", p, values)
    require(
        np.max(errors - estimate) <= 1e-10, "Bound underestimated an observed error"
    )
    return errors, estimate


def previous(root, d):
    from independent import canonical
    from summarize import write_csv

    results = []
    for split in ("pilot", "confirm-1", "replicate-1", "corners", "reference-1"):
        rows = read(root / f"groups/{split}.json")
        groups = {
            r["group"]: r["parameters"] for r in rows if r["family"] == "transport"
        }
        records = defaultdict(list)
        if split != "reference-1":
            for r in lines(root / f"{split}-scores.jsonl"):
                if not selected(r, split) or r["family"] != "transport":
                    continue
                p = groups[r["group"]]
                values = canonical(root / split / "fields", r["field"], "transport", p)
                records[r["route"]].append(compare(p, values))
        for i, g in enumerate(rows, 1):
            if g["family"] == "transport":
                arr = np.load(
                    root / "reference" / split / f"{i}.npy", allow_pickle=False
                )
                for k, values in zip(("native_fem", "native_neural"), arr, strict=True):
                    records[k].append(compare(g["parameters"], values))
        for label, checks in records.items():
            require(len(checks) == len(groups), "Incomplete archive")
            errors, bounds = np.stack(checks).transpose(1, 0, 2)
            results.append(
                dict(
                    split=split,
                    method=label,
                    n=len(checks),
                    peak=float(errors.max()),
                    peak_bound=float(bounds.max()),
                    min_gap=float(np.min(bounds - errors)),
                    max_gap=float(np.max(bounds - errors)),
                )
            )
    print("Previously saved trajectories", sum(r["n"] for r in results))
    write_csv(d / "previous.csv", results)


def check(root, d):
    from independent import canonical
    from summarize import write_csv

    controls = {
        (r["group"], r["intervention"]): r
        for r in lines(root / "faults/scores.jsonl")
        if r["family"] == "transport"
    }
    buckets = defaultdict(list)
    matched = 0
    for (g, r), source, decision in zip(
        records(d, "scores.jsonl"),
        lines(d / "candidates.jsonl"),
        lines(d / "selected.jsonl"),
        strict=True,
    ):
        require(
            all(r[k] == v for data in (source, decision) for k, v in data.items()),
            "Changed measurement",
        )
        p = g["parameters"]
        limit = 0.01 if p["gamma"] else 0.005
        target = 0.05 if g["profile"] == "id" else 0.10
        raw = load(d, r["candidate"])
        if raw is not None:
            before, budget = compare(p, raw, r["proposal_bounds"])
            require(r["recovered"] == (budget.max() > limit), "Incorrect decision")
            if not r["recovered"]:
                require(r["candidate"] == r["selected"], "Unreported change of field")
        else:
            before = None
            require(r["recovered"] and r["state"] == "recovery", "Missing output")
        if g["split"] == "reference-1" and r["state"] != "reverse":
            original = controls.pop((g["group"], r["state"]))
            if raw is not None:
                archived = canonical(
                    root / "faults/fields", original["field"], "transport", p
                )
                require(np.array_equal(raw, archived), "Original predictor changed")
                matched += 1
        values = load(d, r["selected"])
        errors, estimate = compare(p, values, r["bounds"])
        require(
            np.max(np.abs(errors - r["metrics"]["relative"])) <= 1e-10,
            "Physical metrics differ",
        )
        require(
            r["metrics"]["primary"] == max(r["metrics"]["relative"][1:]), "Wrong peak"
        )
        buckets[g["split"], r["state"], g["profile"]].append(
            dict(
                recovered=r["recovered"],
                passed=bool(
                    errors.max() <= limit
                    and estimate.max() <= limit
                    and r["metrics"]["primary"] <= target
                ),
                unnecessary=bool(
                    r["recovered"] and before is not None and before.max() <= limit
                ),
                peak=r["metrics"]["primary"],
                initial=r["metrics"]["relative"][0],
                maximum=float(estimate.max()),
                slack=float(np.max(estimate - errors)),
                min_gap=float(np.min(estimate - errors)),
                total=1000 * (r["seconds"] + r["policy_seconds"]),
                policy=1000 * r["policy_seconds"],
            )
        )
    require(not controls and matched == 512, "Unmatched fault cases")
    results = []
    for split, state, profile in product(("reference-1", "guard-1"), TESTS, PROFILES):
        cases = buckets[split, state, profile]
        require(len(cases) == 32, "Wrong sample size")
        results.append(
            dict(
                split=split,
                state=state,
                profile=profile,
                n=len(cases),
                passed=sum(r["passed"] for r in cases),
                recovered=sum(r["recovered"] for r in cases),
                unnecessary=sum(r["unnecessary"] for r in cases),
                min_gap=min(r["min_gap"] for r in cases),
                median_total_ms=median(r["total"] for r in cases),
                median_policy_ms=median(r["policy"] for r in cases),
                **{
                    k: max(r[k] for r in cases)
                    for k in ("peak", "initial", "maximum", "slack")
                },
            )
        )
    write_csv(d / "guard.csv", results)
    for state in TESTS:
        rr = [r for r in results if r["state"] == state]
        print(
            state,
            *(
                sum(r[k] for r in rr)
                for k in ("n", "passed", "recovered", "unnecessary")
            ),
            max(r["peak"] for r in rr),
            max(r["maximum"] for r in rr),
        )
    require(
        all(r["passed"] == 32 for r in results), "Estimated or measured limit missed"
    )
    previous(root, d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=("run", "recover", "score", "check"))
    args = parser.parse_args()
    if args.action == "run":
        run(args.root, args.out)
    elif args.action == "recover":
        recover(args.out)
    elif args.action == "score":
        evaluate(args.out)
    else:
        check(args.root, args.out)
