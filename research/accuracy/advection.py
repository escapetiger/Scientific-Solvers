"""Matched development comparisons for the current operator workspace."""

import argparse
import json
from pathlib import Path

import numpy as np

from scientific_solvers.lab import run
from scientific_solvers.lab.metrics import moments
from scientific_solvers.lab.storage import folder
from scientific_solvers.solution import Solution


def complete(plan, root):
    state = run(plan, models=root)
    if state["status"] != "success":
        raise RuntimeError(state.get("error", state["status"]))
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine", action="store_true")
    fine = parser.parse_args().fine
    root = Path(".local/accuracy-02/models" if fine else ".local/accuracy-01/models")
    root.mkdir(exist_ok=False)
    cohort = None
    for seed in (1702, 1703, 1704):
        for label in ("fine",) if fine else ("mixed", "long", "linear"):
            suffix = {"linear": "-linear", "fine": "-fine"}.get(label, "")
            plan = json.loads(
                Path(f"examples/operator-advection{suffix}.json").read_text()
            )
            plan["training"]["seed"] = seed
            if label == "long":
                plan["training"].update(epochs=180, patience=0)
            model = complete(plan, root)
            validation = complete(
                {
                    "operation": "validate",
                    "target": {"trial": model["id"], "checkpoint": "best"},
                    "data": plan["data"],
                    "samples": 32,
                    "shift": 1.6,
                },
                root,
            )
            identity = (model["partitions"], validation["cohort"])
            if cohort is not None and identity != cohort:
                raise ValueError("Unmatched data")
            cohort = identity
            scores = {}
            path = folder(root, validation["id"])
            for part, record in validation["report"]["distributions"].items():
                peaks = []
                for i in range(record["offset"], record["offset"] + record["count"]):
                    field = Solution.load(path / f"field-{i}.npz")
                    ref = np.load(path / f"truth-{i}.npy", allow_pickle=False)
                    m = moments(
                        field.mesh, field.values, ref, transient=True, gradient=False
                    )
                    if m.shape != (5, 1, 7) or np.any(m[:, :, 1] <= 1e-24):
                        raise ValueError("Undefined checkpoint error")
                    peaks.append(float(np.sqrt(m[:, :, 0] / m[:, :, 1]).max()))
                values = [r["u"]["relative_l2"] for r in record["by_sample"]]
                if len(values) != 32 or None in values:
                    raise ValueError("Incomplete trajectory scores")
                scores[part] = dict(
                    peak=max(peaks),
                    passes=sum(x <= {"id": 0.05, "ood": 0.1}[part] for x in peaks),
                    pooled=record["overall"]["u"]["relative_l2"],
                    worst=max(values),
                    count=len(values),
                    worst_frame_pool=max(
                        t["fields"]["u"]["relative_l2"] for t in record["by_time"]
                    ),
                )
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        plan=label,
                        best=model["best_epoch"],
                        trial=model["id"],
                        fingerprint=model["fingerprint"],
                        cohort=cohort,
                        scores=scores,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
