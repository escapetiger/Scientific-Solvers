"""Bounded mission evidence commands; existing environment, no package operations."""

import argparse
import json
import resource
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn

MODEL = Path(".local/t005-autonomous-01/selected.pt")
ORIGINAL = Path(".local/t005-cpu-01/data")
TRANSFORM = {
    "id": "forcing-over-pi-squared-conductivity",
    "version": 1,
    "formula": "f/(pi^2*kappa)",
}


def context():
    from scientific_solvers._deeponet_torch import load_checkpoint

    model, _, state = load_checkpoint(MODEL)
    assert state["configuration"]["input_transform"] == TRANSFORM
    rows, labels, norm = dn.load_experiment(
        ORIGINAL, Path(".local/t005-cpu-01/memberships.json")
    )
    return model, dn.frozen_plan()[:8], labels[:8], norm


def plan_for(role, count):
    # First development group in each role was already used by T004.
    pool = [r for r in ds.sample_pool("poisson") if r["role"] == role][1 : 1 + count]
    return [
        {
            **r,
            "sample_id": r["group_id"] + "-canonical",
            "canonical": True,
            "times": [],
            "configurations": [{"n": 32}, {"n": 64}],
        }
        for r in pool
    ]


def generate(root, train_rows, extra):
    """Reuse exactly eight original qualified train labels; solve only new roles."""
    from t004_reference_solvers import poisson_case

    assert len(train_rows) == 8 and all(r["role"] == "train" for r in train_rows)
    catalog = ds.obj(ds.decode((ORIGINAL / "catalog.json").read_bytes()))
    attempts = {r["attempt_id"]: r for r in ds.rows(catalog["attempts"])}
    old = {ds.digest(ds.encode(r["parameters"])): r for r in train_rows}

    def producer(benchmark, p, config):
        key = ds.digest(ds.encode(p))
        if key in old:
            row = next(
                r
                for r in ds.rows(catalog["instances"])
                if r["sample_id"] == old[key]["sample_id"]
            )
            attempt = attempts[row["qualified_attempt"]]
            return ds.obj(
                ds.load_artifact(ORIGINAL, attempt["report"])
            ), ds.load_artifact(ORIGINAL, attempt["field"])
        return poisson_case(p, **config)

    provenance = ds.local_provenance()
    for file in ("hybrid.py", "poisson_runtime.py", "_deeponet_torch.py", "schwarz.py"):
        provenance["bundle"][file] = (Path("src/scientific_solvers") / file).read_text()
    provenance["bundle"]["autonomous_pipeline.py"] = Path(__file__).read_text()
    return ds.generate(root, train_rows + extra, producer, provenance)


def calibration(output):
    from scientific_solvers._deeponet_torch import predict_field
    from scientific_solvers.deeponet_assessment import assess_prediction
    from scientific_solvers.hybrid import calibrate, run_hybrid
    from scientific_solvers.poisson_runtime import PoissonSystem

    start = perf_counter()
    output.mkdir(mode=0o700)
    model, train, _, norm = context()
    extra = plan_for("calibration", 4)
    protocol = {
        "schema_version": 1,
        "model_sha256": ds.digest(MODEL.read_bytes()),
        "normalization_sha256": ds.digest(ds.encode(norm)),
        "mesh": 32,
        "criterion": "relative algebraic Euclidean residual, strong boundary max; empirical threshold v1",
        "calibration_ids": [r["group_id"] for r in extra],
        "quality_target": 0.05,
        "threshold_rule": "largest observed safe residual with zero empirical false accepts, floor 1e-9",
        "scope": "four ID calibration groups; no population-risk guarantee; no final labels",
        "reference_access": "offline calibration only; model and criterion algorithm frozen before generation",
    }
    ds.write_json(output / "protocol.json", protocol)
    generate(output / "data", train, extra)
    ds.freeze_access(
        output / "data",
        output / "selection-freeze.json",
        model=protocol["model_sha256"],
        criterion=ds.digest(ds.encode(protocol)),
    )
    reader = ds.DatasetReader(
        output / "data", "calibration", output / "selection-freeze.json"
    )
    samples = []
    records = []
    for row in extra:
        field = reader.label(row["sample_id"])
        geometry = dn.reference_solution(field, row["parameters"]["L"])
        candidate, ex = predict_field(
            model, row["parameters"], geometry.coordinates, geometry.triangles
        )
        with PoissonSystem(row["parameters"], 32) as native:
            indicator = native.indicator(candidate)
            reference, _ = assess_prediction(candidate, ex, row["parameters"])
            samples.append(
                (
                    row["sample_id"],
                    float(indicator["relative_residual"]),
                    reference["value"],
                )
            )
            records.append(
                {
                    "id": row["sample_id"],
                    "indicator": indicator,
                    "reference": reference,
                    "assembly_seconds": native.assembly_seconds,
                }
            )
    criterion = calibrate(samples)
    ds.write_json(
        output / "criterion.json",
        {
            "schema_id": "scientific-solvers.hybrid-criterion",
            "schema_version": 1,
            "criterion": asdict(criterion),
            "protocol_sha256": ds.digest(ds.encode(protocol)),
            "model_sha256": protocol["model_sha256"],
            "observations": records,
            "empirical_false_acceptance": sum(
                r <= criterion.threshold and e > 0.05 for _, r, e in samples
            ),
            "calibration_coverage": sum(r <= criterion.threshold for _, r, e in samples)
            / len(samples),
        },
    )
    outcomes = []
    for row in extra:
        with PoissonSystem(row["parameters"], 32) as native:

            def predict():
                return predict_field(
                    model,
                    row["parameters"],
                    native.geometry.coordinates,
                    native.geometry.triangles,
                )

            outcome = run_hybrid(
                predict,
                native.indicator,
                lambda field: native.solve(field, iterations=200),
                native.solve,
                criterion,
            )
            assessed, _ = assess_prediction(
                outcome.solution, outcome.execution, row["parameters"]
            )
            outcomes.append(
                {
                    "id": row["sample_id"],
                    "actions": [e["action"] for e in outcome.trace],
                    "accepted": outcome.accepted,
                    "reference_error": assessed["value"],
                    "trace": outcome.trace,
                    "seconds_excluding_assembly": outcome.elapsed_seconds,
                    "assembly_seconds": native.assembly_seconds,
                }
            )
    reader.write_audit(output / "calibration-access.json")
    report = {
        "criterion": asdict(criterion),
        "samples": [list(s) for s in samples],
        "outcomes": outcomes,
        "wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "model_sha256": protocol["model_sha256"],
        "final_test_labels": "NOT ACCESSED",
        "training_labels": "original eight reused, not regenerated",
    }
    ds.write_json(output / "report.json", report)
    print(json.dumps(report))


def recover_calibration(output):
    """Read frozen calibration, rerun only lost outcome measurements, never labels."""
    from scientific_solvers._deeponet_torch import predict_field
    from scientific_solvers.deeponet_assessment import assess_prediction
    from scientific_solvers.hybrid import Criterion, run_hybrid
    from scientific_solvers.poisson_runtime import PoissonSystem

    start = perf_counter()
    stored = ds.obj(ds.decode((output / "criterion.json").read_bytes()))
    criterion = Criterion(**stored["criterion"])
    model, _, _, _ = context()
    assert ds.digest(MODEL.read_bytes()) == stored["model_sha256"]
    outcomes = []
    for row in plan_for("calibration", 4):
        with PoissonSystem(row["parameters"], 32) as native:
            outcome = run_hybrid(
                lambda: predict_field(
                    model,
                    row["parameters"],
                    native.geometry.coordinates,
                    native.geometry.triangles,
                ),
                native.indicator,
                lambda field: native.solve(field, iterations=200),
                native.solve,
                criterion,
            )
            assessed, _ = assess_prediction(
                outcome.solution, outcome.execution, row["parameters"]
            )
            outcomes.append(
                {
                    "id": row["sample_id"],
                    "actions": [e["action"] for e in outcome.trace],
                    "accepted": outcome.accepted,
                    "reference_error": assessed["value"],
                    "trace": outcome.trace,
                    "seconds_excluding_assembly": outcome.elapsed_seconds,
                    "assembly_seconds": native.assembly_seconds,
                }
            )
    report = {
        "recovery": True,
        "criterion": asdict(criterion),
        "outcomes": outcomes,
        "wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limits": "original calibrated criterion/data reused; no refitting, new labels or final access",
    }
    ds.write_json(output / "recovered-report.json", report)
    print(json.dumps(report))


def comparison(output):
    """Freeze methods/IDs before bounded final-role generation; never tune afterward."""
    from scientific_solvers._deeponet_torch import predict_field
    from scientific_solvers.deeponet_assessment import assess_prediction
    from scientific_solvers.hybrid import Criterion, run_hybrid
    from scientific_solvers.poisson_runtime import PoissonSystem
    from scientific_solvers.schwarz import solve_schwarz

    start = perf_counter()
    output.mkdir(mode=0o700)
    setup = perf_counter()
    model, train, _, norm = context()
    load_seconds = perf_counter() - setup
    calibration_file = Path(".local/t006-autonomous-03/criterion.json")
    calibration_record = ds.obj(ds.decode(calibration_file.read_bytes()))
    assert calibration_record["model_sha256"] == ds.digest(MODEL.read_bytes())
    criterion = Criterion(**calibration_record["criterion"])
    id_cases = plan_for("final_id", 4)
    ood_cases = [
        plan_for(role, 1)[0]
        for role in ("final_ood_parameter", "final_ood_condition", "final_ood_geometry")
    ]
    protocol = {
        "schema_id": "scientific-solvers.bounded-comparison",
        "schema_version": 1,
        "model_sha256": ds.digest(MODEL.read_bytes()),
        "calibration_sha256": ds.digest(calibration_file.read_bytes()),
        "normalization_sha256": ds.digest(ds.encode(norm)),
        "methods": [
            "classical",
            "neural",
            "correction_without_policy",
            "hybrid",
            "schwarz_classical",
            "schwarz_neural_initial",
        ],
        "instances": id_cases + ood_cases,
        "repeats": 3,
        "quality_targets": {"ID": 0.05, "OOD": 0.1},
        "mesh": 32,
        "correction_iterations": 200,
        "fallback_iterations": 1000,
        "schwarz_sweeps": 40,
        "selection": "frozen before reference generation, no final tuning",
        "cost_scope": "provided query P1 geometry; native assembly charged once to native routes, excluded for neural-only. Shared model load separate. Offline reference assessment excluded from online latency.",
        "source": ds.local_provenance(),
        "script_sha256": ds.digest(Path(__file__).read_bytes()),
    }
    ds.write_json(output / "protocol.json", protocol)
    for name, extra in [("id", id_cases), ("ood", ood_cases)]:
        generate(output / name, train, extra)
        ds.freeze_access(
            output / name,
            output / f"{name}-freeze.json",
            model=protocol["model_sha256"],
            criterion=ds.digest(ds.encode(protocol)),
            calibration=protocol["calibration_sha256"],
        )
    runtime = []
    for row in id_cases + ood_cases:
        p = row["parameters"]
        for repetition in range(3):
            with PoissonSystem(p, 32) as system:

                def predict():
                    return predict_field(
                        model, p, system.geometry.coordinates, system.geometry.triangles
                    )

                for method in protocol["methods"]:
                    tick = perf_counter()
                    trace = []
                    accepted = None
                    assembly = system.assembly_seconds
                    if method == "classical":
                        field, execution = system.solve()
                    elif method == "neural":
                        field, execution = predict()
                        assembly = 0.0
                    elif method == "correction_without_policy":
                        candidate, neural_execution = predict()
                        if candidate is None:
                            field, execution = system.solve()
                            trace = ["PREDICT_FAILED", "FALLBACK"]
                        else:
                            field, execution = system.solve(candidate, iterations=200)
                            trace = ["PREDICT", "CORRECT"]
                    elif method == "hybrid":
                        outcome = run_hybrid(
                            predict,
                            system.indicator,
                            lambda s: system.solve(s, iterations=200),
                            system.solve,
                            criterion,
                        )
                        field, execution = outcome.solution, outcome.execution
                        trace = outcome.trace
                        accepted = outcome.accepted
                    else:
                        initial = None
                        if method == "schwarz_neural_initial":
                            initial, _ = predict()
                        field, execution, coupling = solve_schwarz(system, initial)
                        trace = [coupling]
                    elapsed = perf_counter() - tick
                    record = {
                        "id": row["sample_id"],
                        "role": row["role"],
                        "parameters": p,
                        "method": method,
                        "repetition": repetition,
                        "execution": execution,
                        "runtime_accepted": accepted,
                        "trace": trace,
                        "online_seconds": elapsed + assembly,
                        "processing_seconds": elapsed,
                        "native_assembly_seconds": assembly,
                        "process_high_water_rss_kib": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                    }
                    name = f"prediction-{len(runtime)}.json"
                    if field is not None:
                        ds.write_json(output / name, dn.field_record(field))
                        record["field"] = name
                    else:
                        record["field"] = None
                    runtime.append(record)
    # No hidden-reference values enter runtime callbacks above. Offline access begins now.
    readers = {
        role: ds.DatasetReader(
            output / role, "evaluation", output / f"{role}-freeze.json"
        )
        for role in ("id", "ood")
    }
    for row in id_cases + ood_cases:
        readers["id" if row["role"] == "final_id" else "ood"].label(row["sample_id"])
    for record in runtime:
        field = (
            None
            if record["field"] is None
            else dn.reference_solution(
                ds.decode((output / record["field"]).read_bytes()), 1.0
            )
        )
        report, boundary = assess_prediction(
            field,
            record["execution"],
            record["parameters"],
            tolerance=0.05 if record["role"] == "final_id" else 0.1,
        )
        record["offline_assessment"] = report
        record["boundary"] = boundary
    for role, reader in readers.items():
        reader.write_audit(output / f"{role}-access.json")
    report = {
        "protocol_sha256": ds.digest((output / "protocol.json").read_bytes()),
        "runs": runtime,
        "load_and_existing_data_verification_seconds": load_seconds,
        "wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limitations": "7 final-role DEVELOPMENT_ONLY instances, not population certification; three repetitions; no model or policy tuning after freeze",
    }
    ds.write_json(output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["calibrate", "recover-calibration", "compare"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {
        "calibrate": calibration,
        "recover-calibration": recover_calibration,
        "compare": comparison,
    }[args.task](args.output)
