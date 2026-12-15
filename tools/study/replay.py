"""Replay a private development study from a verified wheel in an existing CPU prefix."""

import argparse
import os
import sys
from collections import Counter, defaultdict
from compression import zstd
from pathlib import Path
from statistics import median
from time import perf_counter

from scientific_solvers import dataset as ds
from scientific_solvers.development import require_development
from scientific_solvers.outcomes import observe
from scientific_solvers.physical_metrics import grade, measure_physical
from scientific_solvers.strategy import METHODS
from study.evaluate import compare_fields, observations
from study.evaluate import unpack as raw_record
from study.isolated import check_path, isolated
from study.protocol import private_root, sha, verify
from study.resources import DATA, ROLES, inventory
from study.sandbox import CONTRACTS, model_path, read, request
from study.wheel import PROBE, unpack

TOOL = Path("tools/study")
RUNTIME = """
import sys,json,platform,os
from pathlib import Path
import scientific_solvers as ss
import numpy,torch,dolfinx,ufl
from mpi4py import MPI
from petsc4py import PETSc
if not (MPI.COMM_WORLD.size==1 and numpy.dtype(PETSc.ScalarType)==numpy.float64 and torch.get_num_threads()==1 and
        Path(ss.__file__).parent==Path('/package/scientific_solvers')):
    raise ValueError("Unexpected device, precision, rank, threads or origin")
print(json.dumps({
    'python':platform.python_version(),'arch':platform.machine(),'device':'CPU','rank_count':MPI.COMM_WORLD.size,
    'numpy':numpy.__version__,'torch':str(torch.__version__),'dolfinx':dolfinx.__version__,'ufl':ufl.__version__,
    'petsc':list(PETSc.Sys.getVersion()),'mpi':list(MPI.get_vendor()),'dtype':'float64','cpu':sorted(os.sched_getaffinity(0)),
    'version':ss.__version__,'origin':str(ss.__file__),'kernel':platform.release(),
    'mapped_cuda_runtime':sorted({Path(x.split()[-1]).name for x in Path('/proc/self/maps').read_text().splitlines() if 'libcudart.so' in x})
},sort_keys=True))
"""


def _private_folder(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir(mode=0o700)
    return folder


def _mounts(package: Path, *, demo: bool = False) -> dict[str, Path]:
    """The offline reader and metric modules never enter query namespaces."""
    policy = read(CONTRACTS / "hybrid-policy.json")
    sources = set(ds.obj(policy["sources"]))
    if demo:
        sources.add("development")
    if any(
        not name.isidentifier()
        or name
        in {"validation", "stage1", "physical_metrics", "assessment", "outcomes"}
        for name in sources
    ):
        raise ValueError("Invalid input policy")
    mounts = {
        "/package/scientific_solvers/" + k + ".py": package
        / "scientific_solvers"
        / (k + ".py")
        for k in sorted(sources)
    }
    target = "/work/research/contracts/" if demo else "/contracts/"
    contracts = {*ds.obj(policy["contracts"]), "hybrid-policy"}
    if contracts != {
        "hybrid-policy",
        "stage1-models",
        *(k + "-calibration" for k in ds.BENCHMARKS),
    }:
        raise ValueError("Unexpected release bindings")
    mounts.update(
        {target + k + ".json": CONTRACTS / (k + ".json") for k in sorted(contracts)}
    )
    return mounts


def _examples(base: Path, package: Path, prefix: Path, cpu: int) -> list[ds.Record]:
    results: list[ds.Record] = []
    for family in ds.BENCHMARKS:
        for method in METHODS:
            name = family + "-" + method
            folder = _private_folder(base, name)
            mounts = {**_mounts(package), "/work/solve.py": Path("examples/solve.py")}
            command = [
                "solve.py",
                family,
                method,
                "--contracts",
                "/contracts",
                "--output",
                "/out/example.json",
            ]
            if method != "classical":
                mounts["/models/selected.pt"] = model_path(family)
                command += ["--weights", "/models/selected.pt"]
            proc = isolated(
                prefix, cpu, mounts, command, output=folder, log=base / (name + ".log")
            )
            summary = read(base / (name + ".log"))
            example = read(folder / "example.json")
            raw = ds.obj(example["query"])
            field = ds.obj(raw["field"])
            p = ds.parameters(
                {"benchmark": family, "parameters": example["parameters"]}
            )
            metrics = measure_physical(family, p, field)
            if (
                summary["field_sha256"] != ds.digest(ds.encode(field))
                or summary["execution"] != "SUCCESS"
                or summary["reference"] != "UNVERIFIED"
                or raw["method"] != method
                or raw["family"] != family
                or (method == "hybrid" and summary["runtime"] != "PASS")
            ):
                raise ValueError("Unexpected public example outcome")
            results.append(
                {
                    "family": family,
                    "method": method,
                    "execution": summary["execution"],
                    "runtime": summary["runtime"],
                    "actions": [a["action"] for a in ds.rows(summary["actions"])],
                    "validation": grade(family, metrics, 0.05),
                    "error": metrics["primary"],
                    "sha256": summary["field_sha256"],
                    "process": proc,
                }
            )
    return results


def _demo(root: Path, package: Path, prefix: Path, cpu: int) -> ds.Record:
    out = _private_folder(root, "demo")
    mounts = {
        **_mounts(package, demo=True),
        "/work/demo.py": Path("scripts/stage2_review.py"),
    }
    for family in ds.BENCHMARKS:
        mounts["/models/" + family + ".pt"] = model_path(family)
    run = isolated(
        prefix,
        cpu,
        mounts,
        ["demo.py", "demo", "/out/demo.json", "--models", "/models"],
        output=out,
        log=root / "demo.log",
    )
    check = isolated(
        prefix,
        cpu,
        {
            "/package": package,
            "/work/src": package,
            "/work/docs": Path("docs"),
            "/work/research/contracts": CONTRACTS,
            "/work/research/evidence": Path("research/evidence"),
            "/work/scripts": Path("scripts"),
            "/work/examples": Path("examples"),
            "/work/output.json": out / "demo.json",
        },
        ["scripts/stage2_review.py", "replay", "output.json"],
        log=root / "replay.log",
    )
    summary = ds.obj(read(CONTRACTS / "interim-2.json")["demo"])
    return {
        "run": run,
        "check": check,
        "attempts": summary["attempts"],
        "successes": summary["successes"],
        "exhausted": summary["exhausted"],
        "signature_sha256": summary["signature_sha256"],
        "trace_sha256": sha(out / "demo.json"),
    }


def _reference_checks(
    root: Path, package: Path, prefix: Path, cpu: int, full: bool
) -> list[ds.Record]:
    complete = ds._hash(read(CONTRACTS / "stage1-datasets.json")["complete_sha256"])
    summary = []
    for family in ds.BENCHMARKS:
        name = "references-" + family
        folder = _private_folder(root, name)
        process = isolated(
            prefix,
            cpu,
            {
                "/package": package,
                "/work/scripts": Path("scripts"),
                "/work/regenerate.py": TOOL / "regenerate.py",
            },
            ["regenerate.py", family, "all" if full else "sample"],
            output=folder,
            log=root / (name + ".log"),
            timeout=620,
            environment={"PYTHONPATH": "/package:/work/scripts"},
        )
        done = read(folder / "done.json")
        delta = 0.0
        scalar = 0.0
        exact = 0
        count = 0
        with zstd.open(folder / "fields.jsonl.zst", "rb") as stream:
            for role, n in ROLES.items():
                source = DATA / family / role
                descriptors = ds.rows(read(source / "index.json")["fields"])
                if len(descriptors) != n:
                    raise ValueError("Unreconciled development inventory")
                for descriptor in descriptors if full else descriptors[:1]:
                    record = ds.obj(ds.decode(stream.readline()))
                    gid = ds._hash(descriptor["id"])
                    if record["group_id"] != gid or record["role"] != role:
                        raise ValueError("Regenerated data order changed")
                    original = read(source / (gid + ".json"))
                    current = ds.obj(record["field"])
                    exact += int(ds.digest(ds.encode(current)) == descriptor["sha256"])
                    if family == "poisson":
                        original = {**original, "values": [original["values"]]}
                        current = {**current, "values": [current["values"]]}
                    close, diff = compare_fields(original, current)
                    if not close or diff is None:
                        raise ValueError("Reference field discrepancy at " + gid)
                    delta = max(delta, diff)
                    prior = ds.obj(
                        read(source / (gid + "-attempt-1.json"))["assessment"]
                    )
                    observed = ds.obj(record["assessment"])
                    if (
                        prior["status"] != observed["status"]
                        or prior["status"] != "PASS"
                        or prior["times"] != observed["times"]
                    ):
                        raise ValueError(
                            "Regenerated accuracy decision changed at " + gid
                        )
                    scalar = max(
                        scalar,
                        *(
                            abs(ds.number(x) - ds.number(y))
                            for x, y in zip(
                                ds.items(prior["values"]),
                                ds.items(observed["values"]),
                                strict=True,
                            )
                        ),
                    )
                    count += 1
            if (
                stream.read(1)
                or count != done["fields"]
                or done["input_data_mounted"] is not False
                or scalar > 1e-8
            ):
                raise ValueError("Incomplete or inaccurate regeneration")
        reload_log = root / ("reload-" + family + ".log")
        recovery = isolated(
            prefix,
            cpu,
            {
                "/package": package,
                "/out": model_path(family).parent,
                "/work/trial.py": Path("scripts/stage1_trial.py"),
            },
            ["trial.py", family, complete, "--reload"],
            log=reload_log,
            environment={"SS_TRIAL": "isolated"},
        )
        key, action, max_abs = reload_log.read_text().strip().split()
        if key != family or action != "reload" or not 0 <= float(max_abs) <= 1e-12:
            raise ValueError("Checkpoint probe mismatch")
        summary.append(
            {
                "family": family,
                "count": count,
                "identical": exact,
                "field_max_abs": delta,
                "scalar_max_abs": scalar,
                "selected_sha256": sha(model_path(family)),
                "reload_max_abs": float(max_abs),
                "regeneration": process,
                "reload": recovery,
                "outputs_sha256": sha(folder / "fields.jsonl.zst"),
            }
        )
    return summary


def _difference(
    original: ds.Record, measured: ds.Record, root: Path, raw: ds.Record
) -> ds.Record:
    issues = []
    for name in (
        "execution",
        "actions",
        "runtime",
        "validation",
        "intervention",
        "accepted",
        "direct",
        "corrected",
        "fallback",
    ):
        if original[name] != measured[name]:
            issues.append(name)
    identical = original["field_sha256"] == measured["field_sha256"]
    field_diff: float | None = 0.0 if identical and raw["field"] is not None else None
    if not identical:
        folder = root / "units" / str(original["unit"]).zfill(6) / "worker"
        label = "stress" if original["intervention"] is not None else "warm-1"
        prior = (
            raw_record(folder, label)["field"]
            if (folder / (label + ".end")).exists()
            else None
        )
        close, field_diff = compare_fields(prior, raw["field"])
        if not close:
            issues.append("field")
    diff = None
    if original["error"] is None or measured["error"] is None:
        if original["error"] != measured["error"]:
            issues.append("error coverage")
    else:
        diff = abs(ds.number(measured["error"]) - ds.number(original["error"]))
        if diff > 1e-8:
            issues.append("scalar error")
    return {
        "unit": original["unit"],
        "family": original["family"],
        "profile": original["profile"],
        "method": original["method"],
        "intervention": original["intervention"],
        "group": original["group"],
        "field_sha256": measured["field_sha256"],
        "field_max_abs": field_diff,
        "scalar_max_abs": diff,
        "error": measured["error"],
        "execution": measured["execution"],
        "actions": measured["actions"],
        "validation": measured["validation"],
        "issues": issues,
        "identical": identical,
        "seconds": measured["seconds"],
    }


def _unavailable(source: Path, item: ds.Record, entry: ds.Record) -> ds.Record | None:
    """Reconcile a missing primary only with its original receipt. Never rerun it."""
    anchor = "stress" if entry["intervention"] is not None else "warm-1"
    original = ds.obj(ds.obj(item["repeats"])[anchor])
    if original["returned"] is True:
        return None
    directory = source / "units" / f"{ds.integer(entry['unit']):06}"
    receipt = read(directory / "receipt.json")
    rows = [r for r in ds.rows(receipt["rows"]) if r["repeat"] == anchor]
    if (
        original["returned"] is not False
        or len(rows) != 1
        or rows[0]["returned"] is not False
        or receipt["entry"] != entry
        or receipt["worker_completed"] is not False
        or rows[0]["execution"] != item["execution"]
        or original["execution"] != item["execution"]
        or item["execution"] not in ("FAILED", "TIMED_OUT")
        or item["validation"] != "UNVERIFIED"
        or item["error"] is not None
        or item["field_sha256"] is not None
        or (directory / "worker" / (anchor + ".end")).exists()
        or "worker interrupted" not in ds.items(item["flags"])
    ):
        raise ValueError("Missing primary is inconsistent with the interruption record")
    return {
        **entry,
        "family": item["family"],
        "profile": item["profile"],
        "comparison": "SKIPPED",
        "reason": "The original primary did not return. No retry or replacement.",
        "original_execution": item["execution"],
        "original_validation": item["validation"],
        "receipt_sha256": sha(directory / "receipt.json"),
    }


def _matrix(
    root: Path,
    package: Path,
    prefix: Path,
    cpu: int,
    source: Path,
    digest: str,
    full: bool,
) -> ds.Record:
    header, pool, plan = verify(source, digest, host_required=False)
    membership = {g["group_id"]: g for g in pool}
    directory = source / ("assessed" if header["scope"] == "pilot" else "assessment")
    original = observations(source, digest, directory)
    audit = read(directory / "independent.json")
    summary = read(directory / "summary.json")
    if (
        audit["summary_sha256"] != sha(directory / "summary.json")
        or audit["freeze_sha256"] != digest
        or audit["grade_mismatches"] != 0
        or audit["head_sha256"] != read(source / "completed.json")["head_sha256"]
        or summary["observations_sha256"] != sha(directory / "observations.jsonl")
        or summary["assessment_sha256"] != sha(directory / "assessment.json")
        or summary["freeze_sha256"] != digest
    ):
        raise ValueError("Missing or altered independent summary")
    batches: dict[tuple[str, str], list[tuple[ds.Record, ds.Record]]] = defaultdict(
        list
    )
    skipped: dict[int, ds.Record] = {}
    selected: set[int] = set()
    for entry, item in zip(plan, original, strict=True):
        group = membership[entry["group"]]
        require_development(group)
        if not full and group["index"] != 0 and entry["intervention"] is None:
            continue
        uid = ds.integer(entry["unit"])
        selected.add(uid)
        if (gap := _unavailable(source, item, entry)) is not None:
            skipped[uid] = gap
            continue
        family = ds.text(group["benchmark"])
        method = ds.text(entry["method"])
        fault = entry["intervention"]
        ask = request(group, method, None if fault is None else ds.text(fault))
        del ask["repeats"]
        batches[family, "classical" if method == "classical" else "operator"].append(
            (ask, item)
        )
    actual: dict[int, ds.Record] = {}
    runs = {}
    for (family, kind), batch in batches.items():
        name = "matrix-" + family + "-" + kind
        mounts = {**_mounts(package), "/work/worker.py": TOOL / "replica_worker.py"}
        if kind == "operator":
            mounts["/models/selected.pt"] = model_path(family)
        folder = _private_folder(root, name)
        process = isolated(
            prefix,
            cpu,
            mounts,
            ["worker.py", family, kind],
            output=folder,
            log=root / (name + ".log"),
            stdin=ds.encode([a for a, _ in batch]),
            timeout=900,
        )
        done = read(folder / "done.json")
        if (
            done["policy"] != header["policy_sha256"]
            or done["count"] != len(batch)
            or done["offline_modules_visible"] is not False
            or done["cpu"] != [cpu]
        ):
            raise ValueError("Untrusted replay worker")
        records = folder / "records.jsonl.zst"
        times = []
        with zstd.open(records, "rb") as stream:
            for (ask, expected), line in zip(batch, stream, strict=True):
                value = ds.obj(ds.decode(line))
                raw = ds.obj(value["response"])
                if ds.digest(ds.encode(ask)) != value["request_sha256"] or raw[
                    "model_sha256"
                ] != (
                    None if kind == "classical" else ds.obj(header["models"])[family]
                ):
                    raise ValueError("Unexpected replay input or weights")
                group = membership[expected["group"]]
                measurement = observe(group, ds.text(ask["method"]), raw)
                uid = ds.integer(expected["unit"])
                if uid in actual:
                    raise ValueError("Duplicate replay")
                actual[uid] = _difference(expected, measurement, source, raw)
                if expected["intervention"] is None:
                    times.append(ds.number(measurement["seconds"]))
        runs[name] = {
            "process": process,
            "record_sha256": sha(records),
            "worker": done,
            "nominal_median_seconds": median(times),
        }
        print(name, len(batch), "replayed", len(actual), "total", flush=True)
    records_file = root / "differences.jsonl"
    coverage = {**actual, **skipped}
    if (
        not actual
        or (full and len(coverage) != len(plan))
        or selected != set(coverage)
        or set(actual) & set(skipped)
        or len(actual) != sum(map(len, batches.values()))
    ):
        raise ValueError("Incomplete matrix")
    with records_file.open("xb") as file:
        for i in sorted(coverage):
            file.write(ds.encode(coverage[i]))
    observations_list = list(actual.values())

    def worst(name: str) -> float | None:
        return max(
            (ds.number(o[name]) for o in observations_list if o[name] is not None),
            default=None,
        )

    nominal = [r for r in observations_list if r["intervention"] is None]
    controls = [r for r in observations_list if r["intervention"] is not None]
    timed: dict[str, list[float]] = defaultdict(list)
    for r in nominal:
        timed["/".join(ds.text(r[k]) for k in ("family", "profile", "method"))].append(
            ds.number(r["seconds"])
        )
    return {
        "source_sha256": header["source_sha256"],
        "scope": header["scope"],
        "summary_sha256": audit["summary_sha256"],
        "differences_sha256": sha(records_file),
        "mode": "all" if full else "first group per cell plus interventions",
        "accounted": len(coverage),
        "skipped": list(skipped.values()),
        "nominal": len(nominal),
        "fields": sum(r["field_sha256"] is not None for r in observations_list),
        "byte_identical_fields": sum(
            r["identical"] is True and r["field_sha256"] is not None
            for r in observations_list
        ),
        "max_field_difference": worst("field_max_abs"),
        "max_scalar_difference": worst("scalar_max_abs"),
        "interventions": len(controls),
        "nominal_validation": dict(Counter(r["validation"] for r in nominal)),
        "stress_execution": dict(Counter(r["execution"] for r in controls)),
        "issues": [r["unit"] for r in observations_list if r["issues"]],
        "batches": runs,
        "timing_scope": "Single query for numerical reproduction with shared workers. No speed comparison.",
        "median_seconds_by_cell": {
            key: median(values) for key, values in timed.items()
        },
    }


def _tests(root: Path, package: Path, prefix: Path, cpu: int) -> ds.Record:
    # The source-tree path required by subprocess fixtures also points to the wheel.
    mounts = {
        "/package": package,
        "/work/src": package,
        "/work/tests": Path("tests"),
        "/work/pyproject.toml": Path("pyproject.toml"),
        "/work/scripts": Path("scripts"),
        "/work/examples": Path("examples"),
        "/work/research/contracts": CONTRACTS,
    }
    results: ds.Record = {}
    for name, extra in (
        ("core", []),
        ("numerical", ["-m", "integration and numerical"]),
    ):
        log = root / (name + ".log")
        status = isolated(
            prefix,
            cpu,
            mounts,
            [
                "-m",
                "pytest",
                "-o",
                "pythonpath=",
                "-q",
                "-p",
                "no:cacheprovider",
                *extra,
            ],
            log=log,
            timeout=420,
            environment={"PYTHONDONTWRITEBYTECODE": "1"},
        )
        line = next(s for s in reversed(log.read_text().splitlines()) if " passed" in s)
        results[name] = {**status, "result": line}
    return results


def run(
    root: Path,
    source: Path,
    digest: str,
    prefix: Path,
    cpu: int,
    wheel: Path,
    *,
    full: bool,
    section: str,
) -> ds.Record:
    start = perf_counter()
    header, _, _ = verify(source, digest, host_required=False)
    root.mkdir(mode=0o700)
    package = root / "package"
    unpack(wheel, package)

    def probes() -> ds.Record:
        isolated(
            prefix,
            cpu,
            {"/package": package},
            ["-S", "-c", PROBE],
            log=root / "core-import.log",
        )
        isolated(
            prefix,
            cpu,
            {"/package": package},
            ["-c", RUNTIME],
            log=root / "runtime.log",
        )
        return {
            "core": read(root / "core-import.log"),
            "runtime": read(root / "runtime.log"),
            "python_binary_sha256": sha((prefix / "bin/python").resolve()),
        }

    result: ds.Record = {
        "freeze_sha256": digest,
        "wheel_sha256": sha(wheel),
        "environment": probes(),
        "stage": "developer replay",
        "client_witness": None,
        "official_labels": False,
        "section": section,
        "full": full,
        "scope": header["scope"],
        "approval": None,
        "scripts": {
            p.name: sha(p)
            for p in (
                TOOL / k
                for k in (
                    "isolated.py",
                    "replica_worker.py",
                    "regenerate.py",
                    "replay.py",
                    "wheel.py",
                    "resources.py",
                )
            )
        },
    }
    issues = []
    for selected in ("tests", "examples", "demo", "references", "matrix"):
        if section not in (selected, "all"):
            continue
        if selected == "tests":
            result[selected] = _tests(root, package, prefix, cpu)
        elif selected == "examples":
            result[selected] = _examples(root, package, prefix, cpu)
        elif selected == "demo":
            result[selected] = _demo(root, package, prefix, cpu)
        elif selected == "references":
            _, resources = inventory()
            result["resources"] = resources
            result[selected] = _reference_checks(root, package, prefix, cpu, full)
        elif selected == "matrix":
            matrix = _matrix(root, package, prefix, cpu, source, digest, full)
            if matrix["issues"]:
                issues.append(selected)
            result[selected] = matrix
        ds.write_json(root / (selected + ".json"), result[selected])
        print(
            "Completed",
            selected,
            "in",
            round(perf_counter() - start, 2),
            "s cumulative",
            flush=True,
        )
    result["seconds"] = perf_counter() - start
    result["unresolved"] = issues
    ds.write_json(root / "replay.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, default=Path(sys.prefix))
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--section",
        choices=("all", "origin", "tests", "examples", "demo", "references", "matrix"),
        default="all",
    )
    args = parser.parse_args()
    destination = private_root(args.output)
    result = run(
        destination,
        private_root(args.source),
        args.digest,
        check_path(args.prefix),
        args.cpu,
        args.wheel,
        full=args.full,
        section=args.section,
    )
    print(
        "Record", sha(destination / "replay.json"), "unresolved", result["unresolved"]
    )
    if result["unresolved"]:
        raise SystemExit(1)
