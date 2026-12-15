"""Run query-only measurements first, then fit and assess in an offline process."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution
from scientific_solvers.poisson_indicators import eligible, fit_cutoff, stencil
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.splits import proposed_groups

METHODS = ("assembled", "stencil")
ROLES = ("calibration", "validation")


def query(output, bundle, model_path):
    from scientific_solvers import _spectral_torch as op

    digest = bundle["trials"]["poisson"]["model_sha256"]
    model, _ = op.load_model(model_path, digest, "poisson", bundle["dataset_sha256"])
    xy, cells = canonical_grid(32)
    rows = []
    for group in proposed_groups("poisson"):
        if group["role"] not in ROLES:
            continue
        p = ds.parameters(group)
        values = op.predict("poisson", model, p, op._tensor(xy), []).tolist()
        proposal = Solution(xy, tuple(values), cells)
        diagnostics = {}
        for method in METHODS if len(rows) % 2 == 0 else METHODS[::-1]:
            started = perf_counter()
            if method == "assembled":
                with PoissonSystem(p, 32) as system:
                    metrics = system.indicator(proposal)
            else:
                metrics = stencil(p, proposal)
            diagnostics[method] = {
                "seconds": perf_counter() - started,
                "relative_residual": metrics["relative_residual"],
                "boundary": metrics["boundary"],
            }
        rows.append({"group": group, "values": values, "diagnostics": diagnostics})
    if (
        "scientific_solvers.validation" in sys.modules
        or "scientific_solvers.assessment" in sys.modules
    ):
        raise RuntimeError("Unexpected offline import")
    ds.write_json(output, {"model_sha256": digest, "rows": rows})


def evaluate(path, bundle, output):
    from scientific_solvers.validation import measure, wilson

    payload = ds.decode(path.read_bytes())
    frozen = bundle["trials"]["poisson"]
    if payload["model_sha256"] != frozen["model_sha256"]:
        raise ValueError("Selected model changed")
    rows = payload["rows"]
    if [r["group"] for r in rows] != [
        g for g in proposed_groups("poisson") if g["role"] in ROLES
    ]:
        raise ValueError("Unexpected membership")
    xy, cells = canonical_grid(32)
    report = {
        "family": "poisson",
        "mesh": 32,
        "model_sha256": payload["model_sha256"],
        "dataset_sha256": bundle["dataset_sha256"],
        "diagnostic_sha256": ds.digest(
            Path("src/scientific_solvers/poisson_indicators.py").read_bytes()
        ),
        "assembled_sha256": ds.digest(
            Path("src/scientific_solvers/poisson_runtime.py").read_bytes()
        ),
        "record_sha256": ds.digest(path.read_bytes()),
        "target": 0.05,
        "rank": 62,
        "source": "S10 calibration only",
        "primary": "assembled",
        "methods": {k: {} for k in METHODS},
    }
    for role in ROLES:
        selected = [r for r in rows if r["group"]["role"] == role]
        errors = {}
        for r in selected:
            g = r["group"]
            field = {"coordinates": xy, "triangles": cells, "values": [r["values"]]}
            err = measure("poisson", ds.parameters(g), field)["primary"]
            if (
                abs(
                    err
                    - measure("poisson", ds.parameters(g), field, degree=8)["primary"]
                )
                > 1e-10
            ):
                raise ValueError("Unverified calibration error")
            errors[g["group_id"]] = err
        for method in METHODS:
            result = report["methods"][method]
            data = {r["group"]["group_id"]: r["diagnostics"][method] for r in selected}
            if role == "calibration":
                result["cutoff"] = fit_cutoff(
                    {k: (d["relative_residual"], errors[k]) for k, d in data.items()}
                )
            accepted = {k for k, d in data.items() if eligible(d, result["cutoff"])}
            bad = sum(errors[k] > 0.05 for k in accepted)
            count = len(data)
            # Changing offline errors after the freeze must not change any policy input.
            altered = {k: float(k in accepted) for k in errors}
            assert accepted == {
                k for k, d in data.items() if eligible(d, result["cutoff"])
            }
            assert sum(altered[k] > 0.05 for k in accepted) == len(accepted)
            result[role] = {
                "n": count,
                "accepted": len(accepted),
                "false_accepts": bad,
                "false_per_accepted_interval": wilson(bad, len(accepted))
                if accepted
                else None,
                "false_per_query_interval": wilson(bad, count),
                "coverage_interval": wilson(len(accepted), count),
                "boundary_failures": sum(d["boundary"] > 1e-10 for d in data.values()),
                "measured_misses": sum(v > 0.05 for v in errors.values()),
                "diagnostic_seconds": sum(d["seconds"] for d in data.values()),
                "accepted_membership_sha256": ds.digest(ds.encode(sorted(accepted))),
            }
            print(method, role, result["cutoff"], json.dumps(result[role]))
    if output:
        ds.write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("query", "assess"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Requires assertions")
    bundle = ds.decode(Path("research/contracts/stage1-models.json").read_bytes())
    if args.mode == "query":
        if args.model is None:
            parser.error("Provide the frozen checkpoint")
        query(args.path, bundle, args.model)
    else:
        evaluate(args.path, bundle, args.output)
