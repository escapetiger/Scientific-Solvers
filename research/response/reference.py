"""Generate and independently verify current finite element controls, in stages."""

import argparse
import hashlib
import json
import resource
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

FAMILIES = ("poisson", "heat", "transport")
SPLITS = ("pilot", "confirm-1", "replicate-1", "corners", "reference-1")


def fresh(root):
    from corners import challenge
    from roster import draw, roster
    from scientific_solvers.development import PROFILES, _prior, groups

    from scientific_solvers import dataset as ds

    excluded = set(_prior())
    for name in ("integration", "rehearsal"):
        excluded.update(g["group_id"] for g in groups(name))
    for f, profile, i in product(FAMILIES, PROFILES, range(64)):
        excluded.add(draw("accuracy-20261218", f, profile, i)["group"])
    excluded.update(g["group"] for g in roster())
    excluded.update(g["group"] for g in challenge())
    rows = []
    for f, profile, i in product(FAMILIES, PROFILES, range(32)):
        r = draw("response-20261221:reference-1", f, profile, i)
        if r["group"] in excluded:
            raise ValueError("Repeated group")
        excluded.add(r["group"])
        rows.append(dict(r, split="reference-1"))
    (root / "reference").mkdir()
    with (root / "groups/reference-1.json").open("xb") as file:
        file.write(ds.encode(rows))
    print(len(rows), ds.digest(ds.encode(rows)))


def execute(root, directory, groups):
    from examples.parameterized import checkpoint, finite_elements, predict

    directory.mkdir()
    models = {f: checkpoint(root / "fit", f) for f in FAMILIES}
    with (directory / "calls.jsonl").open("x") as file:
        for i, g in enumerate(groups, 1):
            family, p = g["family"], g["parameters"]
            start = perf_counter()
            field, steps = finite_elements(family, p)
            elapsed = perf_counter() - start
            start = perf_counter()
            predicted = predict(models[family], p)
            learned = perf_counter() - start
            arr = np.stack((field, predicted))
            if not np.isfinite(arr).all() or max(elapsed, learned) > 30:
                raise ArithmeticError("Nonfinite or late output")
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 2 * 1024**2:
                raise MemoryError("Budget exceeded")
            with (directory / f"{i}.npy").open("xb") as dest:
                np.save(dest, arr, allow_pickle=False)
            write(
                file,
                dict(
                    group=g["group"],
                    field=hashlib.sha256(arr.tobytes()).hexdigest(),
                    model=models[family].fingerprint,
                    steps=steps,
                    seconds=elapsed,
                    neural_seconds=learned,
                ),
            )
            if i % 128 == 0:
                print(i, family, steps, flush=True)


def write(file, row):
    print(json.dumps(row, allow_nan=False, sort_keys=True), file=file, flush=True)


def records(directory, groups, name):
    lines = (directory / f"{name}.jsonl").read_text().splitlines()
    for i, (g, row) in enumerate(zip(groups, map(json.loads, lines), strict=True), 1):
        data = np.load(directory / f"{i}.npy", allow_pickle=False)
        if (
            row["group"] != g["group"]
            or hashlib.sha256(data.tobytes()).hexdigest() != row["field"]
        ):
            raise ValueError("Wrong reference case or field")
        yield g, row, data[0], data[1]


def score(directory, groups):
    from scientific_solvers.physical_metrics import measure_physical

    # Unit coordinates with the physical Jacobian handled by measure_physical.
    xy = [[i / 32, j / 32] for i, j in product(range(33), repeat=2)]
    cells = []
    for i, j in product(range(32), repeat=2):
        v = i * 33 + j
        cells.extend([[v, v + 1, v + 34], [v, v + 33, v + 34]])
    with (directory / "metrics.jsonl").open("x") as file:
        for g, row, values, predicted in records(directory, groups, "calls"):
            family, p = g["family"], g["parameters"]
            grid = dict(times=[] if family == "poisson" else [0.0, 0.0625, 0.125, 0.25])
            if family == "transport":
                grid.update(edges=np.linspace(0, p["L"], 513).tolist())
            else:
                grid.update(coordinates=xy, triangles=cells)
            for name, array in (("fem", values), ("neural", predicted)):
                row[name] = measure_physical(
                    family, p, dict(grid, values=array.tolist())
                )
            write(file, row)


def check(root, directory, groups):
    from examples.parameterized import checkpoint
    from independent import canonical, physical, product

    comparison = {}
    if directory.name != "reference-1":
        for line in (root / f"{directory.name}-scores.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["route"] == "neural" and row["repeat"] == (
                directory.name == "confirm-1"
            ):
                comparison[row["group"]] = row["field"]
    models = {f: checkpoint(root / "fit", f) for f in FAMILIES}
    rows = []
    with (directory / "checks.jsonl").open("x") as file:
        for g, row, field, pred in records(directory, groups, "metrics"):
            family, p = g["family"], g["parameters"]
            if family == "transport":
                drift = float(np.max(np.abs(field.mean(axis=1))) * p["L"])
            else:
                drift = 0.0
                if row["steps"] != (64 if family == "heat" else 0):
                    raise ValueError("Unexpected time grid")
            if row["model"] != models[family].fingerprint:
                raise ValueError("Wrong model")
            if directory.name != "reference-1":
                uid = comparison.pop(g["group"])
                control = canonical(root / directory.name / "fields", uid, family, p)
            else:
                control = product(models[family], p)
            delta = float(np.max(np.abs(pred - control)))
            gap = 0.0
            limit = 0.005 if g["profile"] == "id" else 0.01
            passed = True
            for key, a in (("fem", field), ("neural", pred)):
                m = row[key]
                exact = physical(family, p, a)
                r = np.array(m["relative"])
                if not np.isfinite(r).all() or not np.isfinite(exact).all():
                    raise ValueError("Undefined assessment")
                peak = float(np.max(r if family == "poisson" else r[1:]))
                if m["primary"] != peak:
                    raise ValueError("Incorrect peak")
                passed &= peak <= limit
                gap = max(
                    gap, float(np.max(np.abs(exact - r))), m["quadrature_difference"]
                )
            if max(gap, delta, drift) > 1e-10:
                raise ArithmeticError((g["group"], delta, gap, drift))
            item = dict(
                group=g["group"],
                family=family,
                profile=g["profile"],
                limit=limit,
                passed=passed,
                fem=row["fem"]["primary"],
                neural=row["neural"]["primary"],
                steps=row["steps"],
                gap=gap,
                delta=delta,
                drift=drift,
            )
            write(file, item)
            rows.append(item)
    if comparison:
        raise ValueError("Extra matched observation")
    print(
        directory.name,
        len(rows),
        sum(r["passed"] for r in rows),
        {
            k: max(r[k] for r in rows)
            for k in ("fem", "neural", "gap", "delta", "drift")
        },
    )
    if not all(r["passed"] for r in rows):
        raise ValueError("Reference criteria missed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("fresh", "run", "score", "check"))
    parser.add_argument("split", choices=SPLITS, nargs="?")
    args = parser.parse_args()
    if args.action == "fresh":
        fresh(args.root)
    else:
        directory = args.root / "reference" / args.split
        groups = json.loads((args.root / "groups" / (args.split + ".json")).read_text())
        if args.action == "run":
            execute(args.root, directory, groups)
        elif args.action == "score":
            score(directory, groups)
        else:
            check(args.root, directory, groups)
