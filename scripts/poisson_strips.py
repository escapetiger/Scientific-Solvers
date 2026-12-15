"""Private validation of two-strip Schwarz with frozen neural predictions."""

import argparse
from pathlib import Path
from time import perf_counter

from scientific_solvers import _spectral_torch as op
from scientific_solvers import dataset as ds
from scientific_solvers.poisson_runtime import PoissonSystem
from scientific_solvers.schwarz import propose_strips, solve_schwarz
from scientific_solvers.splits import proposed_groups


def experiment(system, model, p, method, layers, tolerance):
    start = perf_counter()

    def predict(j, xy):
        values = op.predict("poisson", model, p, op._tensor(xy), []).tolist()
        if method == "corrupt" and j == 1:
            (i,) = [
                k
                for k, (x, y) in enumerate(xy)
                if (round(x * 32), round(y * 32)) == (16, 16)
            ]
            values[i] += 0.25
        return tuple(values)

    seed = None
    exchange = None
    if method != "classical":
        seed, exchange = propose_strips(
            system, predict, layers=layers, jump_tolerance=tolerance
        )
        expected = 0.25 if method == "corrupt" else 0.0
        if (
            exchange["jump"] is None
            or abs(exchange["jump"] - expected) > 1e-12
            or exchange["joined"] != (method == "neural")
        ):
            raise RuntimeError("Unexpected overlap probe result")
    result, execution, trace = solve_schwarz(
        system,
        seed,
        layers=layers,
        interface_tolerance=tolerance,
        sweeps=80,
        seconds=15,
    )
    rescues = int(exchange is not None and not exchange["joined"])
    fallback = None
    if result is None:
        result, fallback = system.solve()
    wall = perf_counter() - start
    return result, {
        "method": method,
        "layers": layers,
        "tolerance": tolerance,
        "pair": exchange,
        "restarted_from_classical": rescues,
        "fallback": fallback,
        "schwarz_status": execution["status"],
        "iterations": trace["sweeps"],
        "last_exchange": trace["exchange_max_update"][-1] if trace["sweeps"] else None,
        "initial_relative_residual": trace["history"][0] if trace["history"] else None,
        "final_relative_residual": trace["history"][-1] if trace["history"] else None,
        "weak_overlap": trace["overlap_relative_residual"][-1]
        if trace["history"]
        else None,
        "attempts": trace["local_attempts"],
        "local_solves": trace["local_successes"],
        "shared_nodes": trace["shared_nodes"],
        "seconds": wall,
    }


def run(model_path):
    spec = ds.decode(Path("research/contracts/stage1-models.json").read_bytes())
    digest = spec["trials"]["poisson"]["model_sha256"]
    model, _ = op.load_model(model_path, digest, "poisson", spec["dataset_sha256"])
    groups = [g for g in proposed_groups("poisson") if g["role"] == "validation"][:3]
    records = []
    for group in groups:
        p = ds.parameters(group)
        with PoissonSystem(p, 32) as system:
            outputs = []
            for layers in (1, 2, 4):
                for tolerance in (1e-8, 1e-12):
                    for method in ("classical", "neural", "corrupt"):
                        outputs.append(
                            experiment(system, model, p, method, layers, tolerance)
                        )
            # The comparison solution cannot influence any preceding intervention.
            monolithic, report = system.solve()
            if monolithic is None:
                raise RuntimeError("Missing monolithic solution")
            for candidate, entry in outputs:
                entry["max_difference"] = (
                    None
                    if candidate is None
                    else max(
                        abs(a - b)
                        for a, b in zip(
                            candidate.values, monolithic.values, strict=True
                        )
                    )
                )
                entry["reference_assembly_seconds"] = system.assembly_seconds
                entry["case"] = group["group_id"]
                records.append(entry)
            print(
                "Paired",
                len(outputs),
                "attempts with CG iterations",
                report["details"]["iterations"],
                flush=True,
            )
    return {"model_sha256": digest, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ds.write_json(args.output, run(args.model))
