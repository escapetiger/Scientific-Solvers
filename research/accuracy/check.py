"""Read back the study, reject corrupt records and test the saved model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from physical import peak
from summarize import summarize

from scientific_solvers.lab import import_model
from scientific_solvers.solution import Solution


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def main():
    directory = Path(__file__).parent
    rows = list(
        map(json.loads, Path(".local/accuracy-01/rows.jsonl").read_text().splitlines())
    )
    assert summarize(rows) == json.loads((directory / "results.json").read_text())
    reject(summarize, rows[:-1])
    reject(summarize, [rows[1], *rows[1:]])
    reject(summarize, [dict(rows[0], passed=not rows[0]["passed"]), *rows[1:]])
    for route in ("neural", "hybrid", "strict"):
        selected = [r for r in rows if r["route"] == route]
        print(
            route,
            sum(r["passed"] for r in selected),
            sum(r["corrected"] for r in selected),
            sum(r["fallback"] for r in selected),
            max(r["metrics"]["quadrature_difference"] for r in selected),
        )
    for file, plans in (("advection", ["linear", "mixed", "long"]), ("fine", ["fine"])):
        runs = list(
            map(json.loads, (directory / f"{file}.jsonl").read_text().splitlines())
        )
        assert sorted((r["plan"], r["seed"]) for r in runs) == sorted(
            (p, s) for p in plans for s in range(1702, 1705)
        )
        for r in runs:
            if r["plan"] in ("linear", "fine"):
                assert all(
                    r["scores"][part]["physical_passes"] == 32 for part in ("id", "ood")
                )
    root = Path(".local/accuracy-02")
    sol = Solution.load(next((root / "models/.operators/runs").glob("*/field-0.npz")))
    reject(peak, sol, np.zeros_like(sol.values[0]))
    trial = next(r for r in runs if r["seed"] == 1702)
    weights = (
        root
        / "models/.operators/runs"
        / trial["trial"]
        / f"weights-{trial['best']}.npz"
    )
    with TemporaryDirectory() as d:
        result = import_model(weights, models=Path(d), expected=trial["fingerprint"])
        assert result["target"]["model"] == trial["fingerprint"]
        reject(lambda: import_model(weights, models=Path(d), expected="0" * 64))
        print(weights, trial["fingerprint"])


if __name__ == "__main__":
    main()
