"""Bounded T005 prepare/train/infer commands; use existing environment only."""

import argparse
import importlib.metadata
import math
import resource
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn


def source_record():
    paths = [
        Path("src/scientific_solvers") / name
        for name in ("deeponet.py", "_deeponet_torch.py", "deeponet_assessment.py")
    ]
    paths.append(Path(__file__))
    return {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "sha256": {p.name: ds.digest(p.read_bytes()) for p in paths},
    }


def prepare(output):
    if not __debug__:
        raise RuntimeError("Numerical verification requires assertions")
    started = perf_counter()
    output.mkdir(mode=0o700)
    plan = dn.frozen_plan()
    ds.write_json(
        output / "memberships.json",
        {
            "schema_id": "scientific-solvers.t005-memberships",
            "schema_version": 1,
            "plan": plan,
        },
    )

    # Membership file is durable input to generation, before any solve/label read.
    def producer(benchmark, parameters, configuration):
        from t004_reference_solvers import poisson_case

        if benchmark != "poisson":
            raise ValueError("T005 Poisson-only")
        return poisson_case(parameters, **configuration)

    provenance = ds.local_provenance()
    for name in ("deeponet.py", "_deeponet_torch.py", "deeponet_assessment.py"):
        provenance["bundle"][name] = (Path("src/scientific_solvers") / name).read_text()
    provenance["bundle"][Path(__file__).name] = Path(__file__).read_text()
    catalog = ds.generate(output / "data", plan, producer, provenance)
    rows, labels, norm = dn.load_experiment(
        output / "data", output / "memberships.json"
    )
    costs = {
        "scope": "membership freeze, native solves/quality/retries, storage and full reader/normalization verification",
        "wall_seconds": perf_counter() - started,
        "instances": len(rows),
        "qualified": len(labels),
        "attempts": len(ds.rows(catalog["attempts"])),
        "source": source_record(),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "catalog_sha256": ds.digest((output / "data" / "catalog.json").read_bytes()),
        "memberships_sha256": ds.digest((output / "memberships.json").read_bytes()),
        "normalization_sha256": ds.digest(ds.encode(norm)),
    }
    ds.write_json(output / "preparation.json", costs)
    return costs


def infer(checkpoint, query, output):
    # No reference evaluator, dataset labels or FEniCSx stack in this path.
    from scientific_solvers._deeponet_torch import load_checkpoint, predict_field

    request = ds.obj(
        ds.decode(query.read_bytes()), {"parameters", "coordinates", "triangles"}
    )
    geometry = dn.reference_solution(
        {
            "coordinates": request["coordinates"],
            "triangles": request["triangles"],
            "values": [0.0] * len(ds.items(request["coordinates"])),
            "representation": "P1-triangles",
            "dtype": "float64",
            "times": [],
        },
        1.0,
    )
    start = perf_counter()
    model, _, state = load_checkpoint(checkpoint)
    loading = perf_counter() - start
    candidate, execution = predict_field(
        model,
        dn.physical_parameters(request["parameters"]),
        geometry.coordinates,
        geometry.triangles,
    )
    forbidden = {
        "dolfinx",
        "mpi4py",
        "petsc4py",
        "ufl",
        "jax",
        "scientific_solvers.deeponet_assessment",
        "scientific_solvers.assessment",
    }
    loaded = sorted(name for name in forbidden if name in sys.modules)
    if loaded:
        raise AssertionError(f"Reference/native imports in inference: {loaded}")
    result = {
        "solution": dn.field_record(candidate) if candidate is not None else None,
        "execution": execution,
        "checkpoint_sha256": ds.digest(checkpoint.read_bytes()),
        "checkpoint_load_seconds": loading,
        "selected_step": state["step"],
        "forbidden_imports": loaded,
        "coordinate_frame": dn.COORDINATE_FRAME,
        "L": dn.physical_parameters(request["parameters"])["L"],
    }
    ds.write_json(output, result)
    return result


def train(data, memberships, output, steps):
    started = perf_counter()
    rows, labels, norm = dn.load_experiment(data, memberships)
    output.mkdir(mode=0o700)
    from scientific_solvers._deeponet_torch import (
        fit,
        load_checkpoint,
        predict_field,
        save_checkpoint,
    )
    from scientific_solvers.deeponet_assessment import assess_prediction
    from scientific_solvers.manifest import write_manifest

    configuration = {
        "coordinate_frame": dn.COORDINATE_FRAME,
        "physical_map": "(L*xi,eta)",
        "branch_layers": [83, 64, 64, 32],
        "trunk_layers": [2, 64, 64, 32],
        "device": "cpu",
        "dtype": "float64",
        "seed": dn.SEED,
        "lr": 1e-3,
        "max_steps": steps,
        "max_training_seconds": 600.0,
        "max_rss_kib": 2 * 1024**2,
        "dataset_sha256": ds.digest((data / "catalog.json").read_bytes()),
        "memberships_sha256": ds.digest(memberships.read_bytes()),
        "source": source_record(),
        "neural_development_target": 0.05,
        "reference_admission_id": 0.005,
        "reference_admission_ood": 0.01,
    }
    ds.write_json(output / "configuration.json", configuration)
    try:
        state, training = fit(rows, labels, norm, configuration, steps=steps)
    except (TimeoutError, MemoryError, ValueError) as exc:
        failure = {
            "status": "TIMED_OUT" if isinstance(exc, TimeoutError) else "FAILED",
            "message": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": perf_counter() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        ds.write_json(output / "failure.json", failure)
        raise
    save_checkpoint(output / "checkpoint.pt", state)
    model, _, loaded = load_checkpoint(output / "checkpoint.pt")
    reports = []
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "fenics-dolfinx")
    }
    source = source_record()
    for index, (row, geometry) in enumerate(zip(rows, labels)):
        p = ds.parameters(row)
        candidate, execution = predict_field(
            model, p, geometry.coordinates, geometry.triangles
        )
        if candidate is None:
            raise RuntimeError(execution["message"])
        q8, boundary = assess_prediction(candidate, execution, p)
        q12, _ = assess_prediction(candidate, execution, p, degree=12)
        difference = abs(ds.number(q8["value"]) - ds.number(q12["value"]))
        if difference > 1e-10:
            raise ValueError("Prediction quadrature agreement failed")
        numerical = dn.p1_squared_integral(
            [x - y for x, y in zip(candidate.values, geometry.values)], geometry, p["L"]
        ) / dn.p1_squared_integral(list(geometry.values), geometry, p["L"])
        filename = f"prediction-{index}.json"
        ds.write_json(output / filename, dn.field_record(candidate))
        digest = ds.digest((output / filename).read_bytes())
        run = {
            "schema_version": 1,
            "problem": {"id": "poisson-two-mode-v1", "parameters": p},
            "configuration": {
                "coordinate_frame": dn.COORDINATE_FRAME,
                "L": p["L"],
                "checkpoint_sha256": ds.digest((output / "checkpoint.pt").read_bytes()),
                "sample_id": row["sample_id"],
                "role": row["role"],
            },
            "source": {"revision": source["revision"], "dirty": source["dirty"]},
            "versions": versions,
            "seed": dn.SEED,
            "solution_artifact": {"id": filename, "sha256": digest},
            "execution": execution,
            "assessments": [q8, boundary],
            "actions": [],
        }
        write_manifest(output / f"run-{index}.json", run)
        reports.append(
            {
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "role": row["role"],
                "parameters": p,
                "continuous_relative_l2": q8["value"],
                "physical_absolute_l2": q8["absolute_l2_error"],
                "physical_reference_norm": q8["reference_l2_norm"],
                "boundary_error": boundary["value"],
                "relative_l2_to_qualified_numerical": math.sqrt(numerical),
                "quadrature_difference": difference,
                "prediction_seconds": execution["elapsed_seconds"],
                "field_sha256": digest,
            }
        )
        if row["role"] == "validation":
            query = output / f"query-{index}.json"
            ds.write_json(
                query,
                {
                    "parameters": p,
                    "coordinates": [list(x) for x in geometry.coordinates],
                    "triangles": [list(t) for t in geometry.triangles],
                },
            )
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "infer",
                    "--checkpoint",
                    str(output / "checkpoint.pt"),
                    "--query",
                    str(query),
                    "--output",
                    str(output / f"fresh-{index}.json"),
                ],
                check=True,
                timeout=30,
                stdout=subprocess.DEVNULL,
            )
            fresh = ds.obj(ds.decode((output / f"fresh-{index}.json").read_bytes()))
            fresh_field = dn.reference_solution(fresh["solution"], 1.0)
            delta = max(
                abs(a - b) for a, b in zip(fresh_field.values, candidate.values)
            )
            if delta > 1e-12:
                raise ValueError("Fresh-process inference disagreement")
            reports[-1]["fresh_process_max_abs_difference"] = delta
            reports[-1]["fresh_checkpoint_load_seconds"] = fresh[
                "checkpoint_load_seconds"
            ]
    # Uncached P1 export timing includes preprocessing, ownership conversion and validation.
    geometry = labels[8]
    p = ds.parameters(rows[8])
    for _ in range(20):
        predict_field(model, p, geometry.coordinates, geometry.triangles)
    times = []
    for _ in range(100):
        before = perf_counter()
        predict_field(model, p, geometry.coordinates, geometry.triangles)
        times.append(perf_counter() - before)
    validation = [
        ds.number(r["continuous_relative_l2"])
        for r in reports
        if r["role"] == "validation"
    ]
    summary = {
        "status": "SUCCESS",
        "scope": "12-instance ID development smoke experiment, not model-quality or OOD certification",
        "training": training,
        "checkpoint_step": loaded["step"],
        "configuration": configuration,
        "versions": versions,
        "reports": reports,
        "mean_validation_continuous_relative_l2": sum(validation) / len(validation),
        "development_target": 0.05,
        "development_target_met": sum(validation) / len(validation) <= 0.05,
        "maximum_boundary_error": max(ds.number(r["boundary_error"]) for r in reports),
        "warm_uncached_export_median_seconds": median(times),
        "warm_uncached_export_p95_seconds": sorted(times)[94],
        "warmups": 20,
        "timing_repeats": 100,
        "gpu": "NOT RUN",
        "final_test_and_ood_labels": "NOT ACCESSED",
        "end_to_end_training_assessment_reload_seconds": perf_counter() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "artifacts": {
            path.name: {
                "sha256": ds.digest(path.read_bytes()),
                "bytes": path.stat().st_size,
            }
            for path in output.iterdir()
            if path.is_file()
        },
    }
    ds.write_json(output / "report.json", summary)
    return {
        key: summary[key]
        for key in (
            "status",
            "mean_validation_continuous_relative_l2",
            "development_target_met",
            "checkpoint_step",
            "peak_rss_kib",
            "end_to_end_training_assessment_reload_seconds",
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    fit_parser = commands.add_parser("train")
    fit_parser.add_argument("--data", type=Path, required=True)
    fit_parser.add_argument("--memberships", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--steps", type=int, default=2000)
    predict = commands.add_parser("infer")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--query", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.output)
    elif args.command == "train":
        result = train(args.data, args.memberships, args.output, args.steps)
    else:
        result = infer(args.checkpoint, args.query, args.output)
    print(ds.encode(result).decode(), end="")
