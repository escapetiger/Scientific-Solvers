"""Fit independent query-indicator cutoffs on the predeclared ID calibration set."""

import argparse
from pathlib import Path
from time import perf_counter

from bridge import pack, provider, selected
from scientific_solvers.coordinated_heat import probe_heat
from scientific_solvers.coordinated_transport import probe_transport
from scientific_solvers.physical_metrics import measure_physical
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import propose_strips
from scientific_solvers.strategy import in_domain

from scientific_solvers import dataset as ds

CALIBRATION = "2f15e068f54fa8a2e735dba3bf932ec150c3339b74021707e4201c20a6f33239"


def probe(model, p):
    predict = provider(model, p)
    if model.family == "poisson":
        with PoissonSystem(p, 32) as system:
            v, info = propose_strips(system, predict, layers=4)
            if v is None:
                raise ValueError(info)
            residual = system.indicator(v)
            if residual["boundary"] > 1e-10:
                raise ValueError("Nonconforming trace")
            return pack(v), residual["relative_residual"]
    simulate = probe_heat if model.family == "heat" else probe_transport
    field, status = simulate(p, predict)
    if status["status"] != "SUCCESS" or field is None:
        raise ValueError(status["message"])
    return field, status["details"]["evidence"]["score"]


def cutoff(pairs):
    if len(pairs) != 64 or len({r["group"] for r in pairs}) != 64:
        raise ValueError("Incomplete or duplicated calibration cases")
    for r in pairs:
        if min(ds.number(r["score"]), ds.number(r["error"])) < 0:
            raise ValueError("Negative indicator or error")
    margin = max(0.0, sorted(r["error"] - r["score"] for r in pairs)[61])
    threshold = min(0.01, 0.05 - margin)
    accepted = [r for r in pairs if r["score"] <= threshold]
    if threshold < 1e-9 or any(r["error"] > 0.05 for r in accepted):
        raise ValueError("Reject calibration")
    return dict(margin=margin, cutoff=threshold, accepted=len(accepted))


def fit(groups, models, target):
    target.mkdir()
    raw = (groups / "calibration.json").read_bytes()
    if ds.digest(raw) != CALIBRATION:
        raise ValueError("Unexpected calibration roster")
    policy = {}
    for family in ds.BENCHMARKS:
        started = perf_counter()
        model = selected(models, family)
        pairs = []
        for g in ds.rows(ds.decode(raw)):
            if g["family"] != family:
                continue
            p = g["parameters"]
            if g["split"] != "calibration" or not in_domain(family, p):
                raise ValueError("Wrong calibration population")
            field, score = probe(model, p)
            measured = measure_physical(family, p, field)
            pairs.append(
                dict(group=g["group"], score=float(score), error=measured["primary"])
            )
        data = ds.encode(pairs)
        (target / f"{family}.json").write_bytes(data)
        policy[family] = dict(
            cutoff(pairs),
            model=model.fingerprint,
            records=ds.digest(data),
            groups=CALIBRATION,
        )
        print(
            family,
            policy[family],
            max(r["score"] for r in pairs),
            max(r["error"] for r in pairs),
            perf_counter() - started,
            flush=True,
        )
    (target / "policy.json").write_bytes(ds.encode(policy))
    print("policy", ds.digest(ds.encode(policy)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    fit(args.groups, args.models, args.target)
