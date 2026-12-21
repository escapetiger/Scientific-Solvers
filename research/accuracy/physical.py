"""Audit translating piecewise-linear inputs without reinterpolating the reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from scientific_solvers.solution import Solution


def peak(field, initial):
    order = np.argsort(field.mesh.points[:, 0])
    x = field.mesh.points[order, 0]
    u = field.values[:, order, 0]
    if not np.array_equal(u[0], initial[order, 0]) or not np.allclose(
        field.times, np.linspace(0, 0.5, 6), rtol=0, atol=1e-14
    ):
        raise ValueError("Changed initial data or checkpoints")
    if x[0] != 0 or x[-1] != 1 or not np.allclose(u[:, 0], u[:, -1]) or len(u) != 6:
        raise ValueError("Expected five predictions on the periodic unit interval")
    errors = []
    for t, v in zip(field.times[1:], u[1:], strict=True):
        shift = t * field.problem.parameters["beta"]
        edges = np.unique(np.r_[x, (x + shift) % 1])
        half = np.diff(edges) / 2
        q = (edges[:-1] + half)[:, None] + half[:, None] * np.array([-1, 1]) / np.sqrt(
            3
        )
        ref = np.interp((q - shift) % 1, x, u[0])
        diff = np.interp(q, x, v) - ref
        norm = np.sum(half[:, None] * ref**2)
        error = np.sum(half[:, None] * diff**2)
        if not (norm > 1e-24 and np.isfinite(error + norm)):
            raise ValueError("Undefined physical error")
        errors.append(float(np.sqrt(error / norm)))
    return max(errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine", action="store_true")
    root = Path(
        ".local/accuracy-02" if parser.parse_args().fine else ".local/accuracy-01"
    )
    validations = {}
    for path in (root / "models/.operators/runs").glob("*/record.json"):
        state = json.loads(path.read_text())
        if state["operation"] == "validate":
            validations[state["parent"]["trial"]] = (state, path.parent)
    for line in (root / "training.jsonl").read_text().splitlines():
        row = json.loads(line)
        state, folder = validations[row["trial"]]
        if (
            state["parent"]["fingerprint"] != row["fingerprint"]
            or state["cohort"] != row["cohort"][1]
        ):
            raise ValueError("Wrong validation identity")
        for part, limit in (("id", 0.05), ("ood", 0.1)):
            data = state["report"]["distributions"][part]
            start = data["offset"]
            peaks = [
                peak(
                    Solution.load(folder / f"field-{i}.npz"),
                    np.load(folder / f"truth-{i}.npy", allow_pickle=False)[0],
                )
                for i in range(start, start + data["count"])
            ]
            if len(peaks) != 32:
                raise ValueError("Incomplete evaluation")
            row["scores"][part].update(
                physical_peak=max(peaks), physical_passes=sum(e <= limit for e in peaks)
            )
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
