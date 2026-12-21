"""Run with the isolated study sources, not the current product."""

import json
from dataclasses import replace
from pathlib import Path

from scientific_solvers.benchmark import load_operator, run_case
from scientific_solvers.development import PROFILES, _prior, groups
from scientific_solvers.outcomes import _trace
from scientific_solvers.physical_metrics import grade, measure_physical
from scientific_solvers.splits import _parameters
from scientific_solvers.strategy import in_domain

from scientific_solvers import dataset as ds


def conservative(op):
    gate = op.gate
    if op.family == "poisson":
        gate = replace(gate, threshold=min(gate.threshold, 0.01))
    elif op.family == "transport" and gate.cutoff is not None:
        gate = replace(gate, cutoff=min(gate.cutoff, 0.01))
    if gate == op.gate:
        return op
    policy = ds.digest(ds.encode([op.policy_sha256, op.family, "cap-0.01"]))
    return replace(op, gate=gate, policy_sha256=policy)


def cases():
    seen = set(_prior())
    for purpose in ("integration", "rehearsal"):
        seen.update(g["group_id"] for g in groups(purpose))
    for f in ds.BENCHMARKS:
        for profile in PROFILES:
            for i in range(64):
                key = f"accuracy-20261218:{f}:{profile}:{i}"
                p = _parameters(f, "final_" + profile, i, key)
                uid = ds.physical_id(f, p)
                if uid in seen or in_domain(f, p) != (profile == "id"):
                    raise ValueError(key)
                seen.add(uid)
                yield f, profile, i, uid, p


def main():
    plan = list(cases())
    for f in ds.BENCHMARKS:
        op = load_operator(
            f,
            Path(f".local/s11-{f}-01/selected.pt"),
            contracts=Path("research/contracts"),
        )
        strict = conservative(op)
        for family, profile, i, uid, p in plan:
            if family != f:
                continue
            routes = [("neural", op), ("hybrid", op), ("strict", strict)]
            for label, provider in routes[:: 1 if i % 2 else -1]:
                method = "neural" if label == "neural" else "hybrid"
                raw = run_case(f, p, method, provider)
                row = _trace(f, method, raw)
                metrics = None
                if raw["field"] is not None:
                    metrics = measure_physical(f, p, raw["field"])
                limit = 0.05 if profile == "id" else 0.10
                result = grade(f, metrics, limit)
                print(
                    json.dumps(
                        dict(
                            row,
                            family=f,
                            profile=profile,
                            group=uid,
                            parameters=p,
                            route=label,
                            policy=provider.policy_sha256,
                            model=provider.model_sha256,
                            metrics=metrics,
                            validation=result,
                            passed=result == "PASS" and row["execution"] == "SUCCESS",
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
