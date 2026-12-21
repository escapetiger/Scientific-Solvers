"""Evaluate the input-only grid choice against continuous translated P1 fields."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from independent import load
from spectra import TIMES, assess, profiles

from scientific_solvers.neural.propagation import transport_p1
from scientific_solvers.orchestrators import transport_resolution


def inputs():
    for seed in range(20261221, 20261224):
        for band, i, initial in profiles(seed):
            if seed != 20261223:
                yield (
                    "bands",
                    seed,
                    band,
                    i,
                    initial,
                    1.0,
                    1.0,
                    0.05 if band == "1-3" else 0.1,
                )
            yield "uniform", seed, band, i, initial, 1.0, 1.0, 0.05
    rng = np.random.default_rng(20261224)
    for i in range(65):
        nodes = rng.normal(size=64) if i < 64 else (-1.0) ** np.arange(64)
        for speed, length in product((-1.0, 1.0), (1.0, 1.5)):
            yield (
                "rough",
                20261224,
                "random" if i < 64 else "alternating",
                i,
                np.r_[nodes, nodes[0]],
                speed,
                length,
                0.05,
            )


def check(root, target):
    network = load(root / "fit", "transport")
    enclosure = json.loads((root / "envelope.json").read_text())["transport"]
    if network.fingerprint != enclosure["model"]:
        raise ValueError("Gain bound and weights differ")
    gain = float(enclosure["gain"])
    with target.open("x") as file:
        for goal, seed, band, i, v, c, length, limit in inputs():
            start = perf_counter()
            q, bound = transport_resolution(
                v, length=length, limit=limit, gain_error=gain
            )
            planned = perf_counter()
            field = transport_p1(
                network, v, speed=c, length=length, times=TIMES, refinement=q
            )
            wall = perf_counter() - start
            errors, floors = assess(v, field, speed=c, length=length)
            row = dict(
                goal=goal,
                seed=seed,
                band=band,
                index=i,
                refinement=q,
                bound=bound,
                length=length,
                speed=c,
                limit=limit,
                peak=max(errors),
                best=max(floors),
                input=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest(),
                plan_seconds=planned - start,
                seconds=wall,
            )
            print(json.dumps(row, allow_nan=False), file=file)
    records = [json.loads(line) for line in target.read_text().splitlines()]
    if len(records) != 1540 or not all(
        0 <= r["peak"] <= r["bound"] <= r["limit"] for r in records
    ):
        raise ValueError("Insufficient resolution or a changed schedule")
    for goal in ("bands", "uniform", "rough"):
        rows = [r for r in records if r["goal"] == goal]
        print(
            goal,
            len(rows),
            max(r["peak"] for r in rows),
            max(r["bound"] for r in rows),
            Counter(r["refinement"] for r in rows),
            median(r["seconds"] for r in rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    check(args.root, args.target)
