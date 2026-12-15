"""Immutable development allocation and independent preflight checks."""

import hashlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import verify_binding
from scientific_solvers.development import PROFILES, assignments, draft, groups
from scientific_solvers.splits import proposed_groups
from scientific_solvers.stage1 import read_fields
from study.sandbox import CONTRACTS, SOURCE, model_path, read

VERSION = "development-rehearsal-1"
MODULES = (
    "__init__",
    "protocol",
    "worker",
    "sandbox",
    "driver",
    "evaluate",
    "statistics",
    "charges",
)
ARTIFACTS = (
    "stage1-datasets",
    "stage1-models",
    "test-definition-draft",
    "matrix-draft",
    "hybrid-policy",
    "interim-1",
    "interim-2",
    "poisson-calibration",
    "heat-calibration",
    "transport-calibration",
)
LIMIT_BYTES = 16 * 2**30
LIMIT_SECONDS = 16 * 3600


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def sha(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources(*, pilot: bool) -> dict[str, str]:
    names = MODULES[:5] if pilot else MODULES
    paths = [
        *sorted(SOURCE.glob("*.py")),
        *(Path("tools/study", k + ".py") for k in names),
        *(CONTRACTS / (k + ".json") for k in ARTIFACTS),
        Path("scripts/compare_routes.py"),
        Path("docs/development/research-matrix.md"),
        Path("docs/project/test-schedule-v2.md"),
        Path("pyproject.toml"),
    ]
    if not pilot:
        paths.extend(
            [
                Path("docs/development/rehearsal-protocol.md"),
                Path("research/rehearsal/lifecycle-inputs.json"),
            ]
        )
    return {str(p): sha(p) for p in paths}


def host(cpu: int) -> ds.Record:
    if sys.platform != "linux" or cpu not in os.sched_getaffinity(0):
        raise RuntimeError("Need the selected Linux CPU")
    packages = (
        "numpy",
        "torch",
        "fenics-dolfinx",
        "fenics-ufl",
        "petsc4py",
        "mpi4py",
        "scipy",
    )
    versions = {k: importlib.metadata.version(k) for k in packages}
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(
        s.split(":", 1)[1].strip() for s in cpuinfo if s.startswith("model name")
    )
    ram = int(Path("/proc/meminfo").read_text().split()[1]) * 1024
    installed = sorted(
        {(d.name, d.version) for d in importlib.metadata.distributions()}
    )
    return {
        "platform": sys.platform,
        "arch": platform.machine(),
        "kernel": platform.release(),
        "libc": list(platform.libc_ver()),
        "python": platform.python_version(),
        "interpreter_sha256": sha(Path(sys.executable).resolve()),
        "versions": versions,
        "package_set_sha256": ds.digest(ds.encode([list(pair) for pair in installed])),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "pinned_cpu": cpu,
        "visible_bytes": ram,
        "meets_16_gib": ram >= 16 * 2**30,
        "device": "CPU",
        "dtype": "float64",
        "torch_intraop": 1,
        "mpi_ranks": 1,
        "clock": time.get_clock_info("perf_counter").implementation,
        "resolution_seconds": time.get_clock_info("perf_counter").resolution,
        "worker_launcher_sha256": sha(Path(shutil.which("bwrap") or "").resolve()),
        "cold_scope": "New Python process, empty tmpfs and JIT cache. OS page cache retained.",
    }


def models() -> dict[str, str]:
    model = read(CONTRACTS / "stage1-models.json")
    dataset = read(CONTRACTS / "stage1-datasets.json")
    complete = sha(Path(".local/s10-01/complete.json"))
    if complete != dataset["complete_sha256"] or model["dataset_sha256"] != complete:
        raise ValueError("Source dataset identity mismatch")
    verified = {}
    for family in ds.BENCHMARKS:
        trial = ds.obj(ds.obj(model["trials"])[family])
        path = model_path(family)
        for name, digest in ds.obj(trial["files"]).items():
            if Path(name).name != name or sha(path.parent / name) != digest:
                raise ValueError("Training artifact mismatch")
        if sha(path) != trial["model_sha256"]:
            raise ValueError("Selected weights changed")
        config = read(path.parent / "configuration.json")
        if (
            ds.digest(ds.encode(config["normalization"]))
            != trial["train_normalization_sha256"]
        ):
            raise ValueError("Preprocessing changed")
        verified[family] = sha(path)
    return verified


def access_probe() -> ds.Record:
    """Request denied roles through the normal development reader on a nonexistent root."""
    draft_record = read(CONTRACTS / "test-definition-draft.json")
    if (
        draft_record["written_agreement"] is not None
        or draft_record["final_access"] is not False
        or draft_record["status"] != "UNSIGNED_PROPOSAL"
    ):
        raise PermissionError(
            "Changed external evidence requires a separate protocol review"
        )
    requests = []
    for family in ds.BENCHMARKS:
        for profile in PROFILES:
            role = "final_" + profile
            try:
                next(
                    read_fields(
                        Path("/unmounted"), family, role, complete_sha256="0" * 64
                    )
                )
            except PermissionError:
                requests.append([family, role, "DENIED"])
            else:
                raise PermissionError("A restricted role was not denied")
    return {
        "written_agreement": None,
        "release": False,
        "requests": requests,
        "opened_test_labels": 0,
        "basis": "Unsigned Stage 1 schedule and no release authority",
    }


def exclusions() -> ds.Record:
    """Audit historical input descriptors without opening any label files."""
    prior = {ds.text(r["group_id"]) for f in ds.BENCHMARKS for r in ds.sample_pool(f)}
    for pattern in (
        "t004-*/**/inputs.json",
        "t005-cpu-01/data/inputs.json",
        "t006-autonomous-03/data/inputs.json",
        "t008-comparison-01/*/inputs.json",
        "s08-01/*/inputs.json",
    ):
        for path in Path(".local").glob(pattern):
            prior.update(ds.text(r["group_id"]) for r in ds.read_inputs(path.parent))
    for path in Path(".local").glob("t004-final-*/catalog*/catalog.json"):
        for g in ds.rows(read(path)["groups"]):
            family = ds.text(g["benchmark"])
            # The older catalogue stored all three families' parameter keys.
            params = {k: ds.number(v) for k, v in ds.obj(g["parameters"]).items()}
            prior.add(ds.physical_id(family, params))
    for path in Path(".local").glob("t004-readiness-*/dataset*/input-*.json"):
        g = read(path)
        family = ds.text(g["benchmark"])
        p = {
            "b": 0.0,
            "gamma": 0.0,
            **{k: ds.number(v) for k, v in ds.obj(g["parameters"]).items()},
        }
        prior.add(ds.physical_id(family, p))
    baseline = {
        ds.text(g["group_id"]) for f in ds.BENCHMARKS for g in proposed_groups(f)
    }
    pool = groups("integration") + groups("rehearsal")
    actual = {ds.text(g["group_id"]) for g in pool}
    if (
        len(prior) < 257
        or len(baseline) != 1440
        or len(actual) != 792
        or actual & (prior | baseline)
        or prior & baseline
    ):
        raise ValueError("Missing or repeated membership")
    return {
        "historical": len(prior),
        "stage1": len(baseline),
        "new": len(actual),
        "collisions": 0,
        "exclusions_sha256": ds.digest(ds.encode(sorted(prior | baseline))),
    }


def design(pilot: bool) -> tuple[list[ds.Record], list[ds.Record]]:
    purpose = "integration" if pilot else "rehearsal"

    def use(g: ds.Record) -> bool:
        return not pilot or (
            g["index"] == 0 and g["profile"] in ("id", "ood_parameter")
        )

    pool = [g for g in groups(purpose) if use(g)]
    plan: list[ds.Record] = []
    for stress in (False, True):
        for g, m, intervention in assignments(purpose, stress=stress):
            if use(g):
                plan.append(
                    {
                        "unit": len(plan),
                        "group": g["group_id"],
                        "method": m,
                        "intervention": intervention,
                    }
                )
    if (len(pool), len(plan)) != ((6, 66) if pilot else (768, 6180)):
        raise ValueError("Unexpected development plan")
    return pool, plan


def private_root(name: str) -> Path:
    if (
        not name
        or Path(name).name != name
        or name in (".", "..")
        or not name.startswith("study-")
    ):
        raise ValueError("Use a study-* directory name under .local")
    path = Path(".local", name)
    if Path(".local").is_symlink() or path.is_symlink():
        raise ValueError("Unsafe study location")
    return path


def freeze(path: Path, *, cpu: int, pilot: bool) -> str:
    if path.exists() or path != private_root(path.name):
        raise FileExistsError("Use a fresh private study directory")
    if shutil.disk_usage(".local").free < LIMIT_BYTES:
        raise OSError("Insufficient scratch capacity")
    policy = verify_binding(CONTRACTS)
    if read(CONTRACTS / "matrix-draft.json") != draft(
        policy, sha(CONTRACTS / "test-definition-draft.json")
    ):
        raise ValueError("Integration design drift")
    pool, plan = design(pilot)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    snapshot = sources(pilot=pilot)
    header = {
        "version": VERSION,
        "scope": "pilot" if pilot else "development",
        "created_utc": timestamp(),
        "final_access": False,
        "policy_sha256": policy,
        "revision": revision,
        "dirty": bool(subprocess.check_output(["git", "status", "--short"])),
        "software": snapshot,
        "source_sha256": ds.digest(ds.encode(snapshot)),
        "environment": host(cpu),
        "membership": exclusions(),
        "access": access_probe(),
        "models": models(),
        "units": len(plan),
        "attempts": sum(4 if x["intervention"] is None else 1 for x in plan),
        "groups": len(pool),
        "groups_sha256": ds.digest(ds.encode(pool)),
        "plan_sha256": ds.digest(ds.encode(plan)),
        "limits": {
            "wall_seconds": 1200 if pilot else LIMIT_SECONDS,
            "bytes": LIMIT_BYTES,
            "peak_worker_bytes": 2**31,
            "query_seconds": 30,
            "worker_seconds": 180,
        },
        "resume": "Append only. Close any interrupted unit as missing or failed and never rerun it.",
    }
    path.mkdir(mode=0o700)
    (path / "units").mkdir(mode=0o700)
    ds.write_json(path / "groups.json", pool)
    ds.write_json(path / "plan.json", plan)
    ds.write_json(path / "freeze.json", header)
    return sha(path / "freeze.json")


def verify(
    path: Path, expected: str, *, host_required: bool = True
) -> tuple[ds.Record, list[ds.Record], list[ds.Record]]:
    if path.is_symlink() or sha(path / "freeze.json") != ds._hash(expected):
        raise ValueError("Untrusted freeze digest")
    header = read(path / "freeze.json")
    pilot = header["scope"] == "pilot"
    if (
        header["version"] != VERSION
        or header["scope"] not in ("pilot", "development")
        or header["final_access"] is not False
    ):
        raise PermissionError("Not a development rehearsal")
    env = ds.obj(header["environment"])
    if host_required and (
        host(ds.integer(env["pinned_cpu"])) != env or models() != header["models"]
    ):
        raise RuntimeError("Host or model drift before launch")
    if (
        header["access"] != access_probe()
        or header["policy_sha256"] != verify_binding(CONTRACTS)
        or header["software"] != sources(pilot=pilot)
    ):
        raise ValueError("Source, protocol or release mismatch")
    pool, plan = design(pilot)
    for name, value in (("groups", pool), ("plan", plan)):
        if (
            sha(path / (name + ".json")) != header[name + "_sha256"]
            or ds.digest(ds.encode(value)) != header[name + "_sha256"]
        ):
            raise ValueError("Invalid group or assignment order")
    return header, pool, plan
