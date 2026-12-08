"""Bounded offline datasets, independent of numerical frameworks.

Schema v1 is distinct from run-v1. Artifacts are strict small JSON, owned on
read. Whole-instance IDs precede mesh/window derivatives and all retry attempts.
Readers enforce workflow roles, not hostile-process/OS security. Exclusive
publication prevents overwrite, but is not crash atomic or durable.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import cast

Record = dict[str, object]
Producer = Callable[
    [str, dict[str, float], dict[str, int]], tuple[Record, Record | None]
]
BENCHMARKS = ("poisson", "heat", "transport")
COUNTS = dict(
    zip(
        (
            "train",
            "validation",
            "calibration",
            "final_id",
            "final_ood_parameter",
            "final_ood_condition",
            "final_ood_geometry",
        ),
        (32, 8, 8, 8, 8, 8, 8),
        strict=True,
    )
)
TIMES = [0.0, 0.0625, 0.125, 0.25]
PROTOCOL = "t004-pilot-v1"
SCHEMA = "scientific-solvers.dataset"


def obj(value: object, keys: set[str] | None = None) -> Record:
    if type(value) is not dict or (keys is not None and set(value) != keys):
        raise ValueError("Missing/unexpected object fields")
    return cast(Record, value)


def items(value: object) -> list[object]:
    if type(value) is not list:
        raise ValueError("Expected list")
    return cast(list[object], value)


def rows(value: object) -> list[Record]:
    return [obj(v) for v in items(value)]


def text(value: object) -> str:
    if type(value) is not str or not value:
        raise ValueError("Expected nonempty string")
    return value


def integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("Expected bounded integer")
    return value


def number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError("Expected finite number, not boolean")
    try:
        result = float(cast(float, value))
    except OverflowError as exc:
        raise ValueError("Overflowed number") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite number")
    return result


def _tree(value: object, ancestors: set[int]) -> None:
    if value is None or type(value) in (str, bool):
        return
    if type(value) in (int, float):
        number(value)
        return
    if type(value) not in (dict, list) or id(value) in ancestors:
        raise ValueError("Non-JSON or cyclic data")
    ancestors.add(id(value))
    try:
        if type(value) is dict:
            for key, child in obj(value).items():
                if type(key) is not str:
                    raise ValueError("String keys required")
                _tree(child, ancestors)
        else:
            for child in items(value):
                _tree(child, ancestors)
    finally:
        ancestors.remove(id(value))


def encode(value: object) -> bytes:
    _tree(value, set())
    return (
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _unique(pairs: list[tuple[str, object]]) -> Record:
    result: Record = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject(token: str) -> object:
    raise ValueError(f"Nonstandard JSON constant: {token}")


def decode(raw: bytes) -> object:
    value: object = json.loads(raw, object_pairs_hook=_unique, parse_constant=_reject)
    _tree(value, set())
    return value


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _hash(value: object) -> str:
    value = text(value)
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256")
    return value


def write_json(path: Path, value: object) -> None:
    raw = encode(value)  # Validate/serialize completely before opening.
    with path.open("xb") as stream:
        stream.write(raw)


def _descriptor(value: object) -> Record:
    item = obj(value, {"id", "uri", "sha256", "bytes", "format"})
    if item["format"] != "strict-json-v1":
        raise ValueError("Unsupported artifact format")
    text(item["id"])
    uri = text(item["uri"])
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.json", uri) or uri.startswith("."):
        raise ValueError("Artifact URI must be a direct relative JSON filename")
    _hash(item["sha256"])
    integer(item["bytes"], 1)
    return item


def _artifact(root: Path, name: str, value: object) -> Record:
    raw = encode(value)
    descriptor: Record = {
        "id": name,
        "uri": name + ".json",
        "sha256": digest(raw),
        "bytes": len(raw),
        "format": "strict-json-v1",
    }
    _descriptor(descriptor)
    with (root / text(descriptor["uri"])).open("xb") as stream:
        stream.write(raw)
    return descriptor


def load_artifact(root: Path, descriptor: Record) -> object:
    _descriptor(descriptor)
    path = root / text(descriptor["uri"])
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("Artifact escapes dataset root")
    raw = path.read_bytes()
    if len(raw) != descriptor["bytes"] or digest(raw) != descriptor["sha256"]:
        raise ValueError("Artifact size/hash mismatch")
    return decode(raw)


def _active(benchmark: str) -> tuple[str, ...]:
    if benchmark not in BENCHMARKS:
        raise ValueError("Unknown benchmark")
    return (
        ("A", "beta", "c", "phase", "L", "gamma")
        if benchmark == "transport"
        else ("A", "beta", "kappa", "L", "b")
    )


def parameters(row: Record) -> dict[str, float]:
    benchmark = text(row["benchmark"])
    p = obj(row["parameters"], set(_active(benchmark)))
    return {key: number(value) for key, value in p.items()}


def physical_id(benchmark: str, p: dict[str, float]) -> str:
    return digest(
        encode(
            {
                "benchmark": benchmark,
                "parameters": {k: p[k] for k in _active(benchmark)},
            }
        )
    )


def _draw(base: str, key: str, lo: int, hi: int, counter: int = 0) -> Record:
    width = hi - lo + 1
    while True:
        value = int(
            digest(f"{PROTOCOL}:parameters:{base}:{key}:{counter}".encode()), 16
        )
        if value < 2**256 - 2**256 % width:
            return {"integer": lo + value % width, "scale": 1000000, "counter": counter}
        counter += 1


def sample_pool(benchmark: str, seed: int = 20261021) -> list[Record]:
    """Pure metadata sampling: 80 development IDs, no solving or publication.

    Development namespace is disjoint from any future production membership.
    Exact role counts, signed strata and rejection draws follow the proposal.
    """
    _active(benchmark)
    integer(seed)
    ids = [f"development:{benchmark}:{seed}:{i}" for i in range(80)]
    ids.sort(key=lambda name: (digest(f"{PROTOCOL}:split:{name}".encode()), name))
    result: list[Record] = []
    offset = 0
    physical: set[str] = set()
    for role, count in COUNTS.items():
        for rank, base in enumerate(ids[offset : offset + count]):
            bounds = {
                "A": (500000, 1500000),
                "beta": (-250000, 250000),
                "L": (1000000, 1000000),
            }
            if benchmark == "transport":
                bounds.update(c=(500000, 1250000), phase=(0, 999999), gamma=(0, 0))
                if role == "final_ood_parameter":
                    bounds["c"] = (1500000, 2000000)
                if role == "final_ood_condition":
                    bounds["gamma"] = (250000, 500000)
            else:
                bounds.update(
                    kappa=(10000, 100000) if benchmark == "heat" else (500000, 2000000),
                    b=(0, 0),
                )
                if role == "final_ood_parameter":
                    bounds["kappa"] = (
                        (150000, 200000)
                        if benchmark == "heat"
                        else ((250000, 400000) if rank % 2 == 0 else (2500000, 3000000))
                    )
                if role == "final_ood_condition":
                    bounds["b"] = (250000, 500000)
            if role == "final_ood_geometry":
                bounds["L"] = (1250000, 1500000)
            counter = 0
            for _ in range(16):
                draws = {
                    key: _draw(base, key, *bounds[key], counter)
                    for key in _active(benchmark)
                }
                if benchmark == "transport":
                    draws["c"]["integer"] = integer(draws["c"]["integer"]) * (
                        -1 if rank % 2 == 0 else 1
                    )
                p = {
                    key: integer(d["integer"], -10000000) / 1e6
                    for key, d in draws.items()
                }
                group = physical_id(benchmark, p)
                if group not in physical:
                    break
                counter = max(integer(d["counter"]) for d in draws.values()) + 1
            else:
                raise ValueError(
                    "Physical redraw budget exhausted; no split reassignment"
                )
            physical.add(group)
            result.append(
                {
                    "base_id": base,
                    "group_id": group,
                    "benchmark": benchmark,
                    "role": role,
                    "parameters": p,
                    "draws": draws,
                }
            )
        offset += count
    return result


def small_plan() -> list[Record]:
    """Nine development instances: all roles on Poisson, train heat/transport."""
    result: list[Record] = []
    for benchmark in BENCHMARKS:
        pool = sample_pool(benchmark)
        for role in COUNTS if benchmark == "poisson" else {"train": 1}:
            base = next(row for row in pool if row["role"] == role)
            result.append(
                {
                    **base,
                    "sample_id": text(base["group_id"]) + "-canonical",
                    "canonical": True,
                    "times": [] if benchmark == "poisson" else list(TIMES),
                    "configurations": [{"n": 8}, {"n": 32}]
                    if benchmark == "poisson"
                    else (
                        [{"n": 16, "steps": 128}, {"n": 32, "steps": 512}]
                        if benchmark == "heat"
                        else [{"n": 128}, {"n": 1024}]
                    ),
                }
            )
    return result


def _config(value: object) -> dict[str, int]:
    c = obj(value)
    if not c or set(c) - {"n", "steps", "fail_step", "max_iterations"}:
        raise ValueError("Unknown solver configuration")
    result = {k: integer(v, 1) for k, v in c.items()}
    if not 4 <= result.get("n", 0) <= 2048 or result.get("steps", 4) > 1024:
        raise ValueError("Bounded configurations only")
    return result


def _validate_plan(plan: list[Record]) -> None:
    if not 1 <= len(plan) <= 12:
        raise ValueError("Development batch cap: twelve views")
    seen: set[str] = set()
    groups: dict[str, tuple[object, ...]] = {}
    canonical: set[str] = set()
    pools = {b: {text(x["base_id"]): x for x in sample_pool(b)} for b in BENCHMARKS}
    for row in plan:
        obj(
            row,
            {
                "base_id",
                "group_id",
                "benchmark",
                "role",
                "parameters",
                "draws",
                "sample_id",
                "canonical",
                "times",
                "configurations",
            },
        )
        b = text(row["benchmark"])
        sampled = pools.get(b, {}).get(text(row["base_id"]))
        if sampled is None or any(row[k] != sampled[k] for k in sampled):
            raise ValueError("Membership/draw differs from fixed sampler")
        parameters(row)
        for draw in obj(row["draws"], set(_active(b))).values():
            detail = obj(draw, {"integer", "scale", "counter"})
            integer(detail["integer"], -10000000)
            if integer(detail["scale"], 1) != 1000000:
                raise ValueError("Fixed-point draw scale mismatch")
            integer(detail["counter"])
        for t in items(row["times"]):
            number(t)
        name, group = text(row["sample_id"]), text(row["group_id"])
        if name in seen or type(row["canonical"]) is not bool:
            raise ValueError("Duplicate sample or malformed canonical flag")
        seen.add(name)
        grouping = (b, row["role"], row["base_id"])
        if group in groups and groups[group] != grouping:
            raise ValueError("Physical-instance split leakage")
        groups[group] = grouping
        if row["canonical"]:
            if group in canonical:
                raise ValueError("Multiple canonical views")
            canonical.add(group)
        times = items(row["times"])
        expected = [] if b == "poisson" else TIMES
        if times != expected and (
            row["canonical"]
            or b == "poisson"
            or len(times) < 2
            or any(t not in TIMES for t in times)
            or times != sorted(set(cast(list[float], times)))
        ):
            raise ValueError("Invalid observation-window variant")
        configurations = items(row["configurations"])
        if not 1 <= len(configurations) <= 3:
            raise ValueError("At most three predeclared attempts")
        for config in configurations:
            _config(config)
    if set(groups) != canonical:
        raise ValueError("Each group needs exactly one canonical view")


def _field(value: object, benchmark: str, times: list[object], length: float) -> Record:
    field = obj(value)
    for time in items(field.get("times")):
        number(time)
    if field.get("dtype") != "float64" or field.get("times") != times:
        raise ValueError("Field dtype/checkpoints mismatch")
    if benchmark == "transport":
        obj(field, {"representation", "dtype", "edges", "times", "values"})
        if field["representation"] != "FV-piecewise-constant":
            raise ValueError("Wrong representation")
        edges = [number(x) for x in items(field["edges"])]
        if (
            len(edges) < 3
            or edges[0] != 0
            or edges[-1] != length
            or any(b <= a for a, b in zip(edges, edges[1:]))
        ):
            raise ValueError("Invalid FV edges")
        width = len(edges) - 1
    else:
        obj(
            field,
            {"representation", "dtype", "coordinates", "triangles", "times", "values"},
        )
        if field["representation"] != "P1-triangles":
            raise ValueError("Wrong representation")
        xy = [
            [number(v) for v in items(point)] for point in items(field["coordinates"])
        ]
        if len(xy) < 4 or any(
            len(p) != 2
            or not -2e-14 <= p[0] <= length + 2e-14
            or not -2e-14 <= p[1] <= 1 + 2e-14
            for p in xy
        ):
            raise ValueError("Invalid P1 coordinates")
        width = len(xy)
        area = 0.0
        seen: set[tuple[int, ...]] = set()
        for triangle in items(field["triangles"]):
            tri = [integer(v) for v in items(triangle)]
            if (
                len(tri) != 3
                or len(set(tri)) != 3
                or max(tri) >= width
                or tuple(sorted(tri)) in seen
            ):
                raise ValueError("Invalid/duplicate triangle")
            seen.add(tuple(sorted(tri)))
            a, b, c = [xy[i] for i in tri]
            cell = (
                abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
            )
            if cell <= 0:
                raise ValueError("Degenerate triangle")
            area += cell
        if abs(area - length) > 1e-10:
            raise ValueError("P1 total cell area mismatch")
    snapshots = items(field["values"]) if times else [field["values"]]
    if len(snapshots) != (len(times) or 1):
        raise ValueError("Snapshot shape mismatch")
    for snapshot in snapshots:
        if len(items(snapshot)) != width:
            raise ValueError("Value shape mismatch")
        for value in items(snapshot):
            number(value)
    encode(field)
    return field


def _assessment(report: Record, benchmark: str, role: str) -> Record:
    threshold = 0.01 if role.startswith("final_ood") else 0.005
    if report.get("status") != "SUCCESS":
        return {
            "status": "UNVERIFIED",
            "metric": "continuous_relative_l2",
            "threshold": threshold,
            "values": [],
            "times": [],
            "reference": benchmark + "-analytic-v1",
        }
    checkpoints = rows(report["checkpoints"]) if benchmark != "poisson" else [report]
    times: list[object] = list(TIMES) if benchmark != "poisson" else []
    if benchmark != "poisson" and [m.get("time") for m in checkpoints] != TIMES:
        raise ValueError("Incomplete reference assessment")
    errors: list[float] = []
    for m in checkpoints:
        if m.get("reference_norm") is not None and number(m["reference_norm"]) < 0:
            raise ValueError("Negative reference norm")
        if m.get("reference_norm") is None or number(m["reference_norm"]) <= 1e-12:
            return {
                "status": "UNVERIFIED",
                "metric": "continuous_relative_l2",
                "threshold": threshold,
                "values": [],
                "times": [],
                "reference": benchmark + "-analytic-v1",
            }
        if (
            number(m.get("quadrature_difference")) < 0
            or number(m.get("quadrature_difference")) > 1e-10
        ):
            raise ValueError("Quadrature agreement failed")
        absolute, error = number(m.get("absolute_l2")), number(m.get("relative_l2"))
        if (
            error < 0
            or absolute < 0
            or abs(absolute - error * number(m["reference_norm"])) > 1e-10
        ):
            raise ValueError("Inconsistent continuous L2 evidence")
        errors.append(error)
    metric = max(errors[1:] if times else errors)
    return {
        "status": "PASS" if metric <= threshold else "FAIL",
        "metric": "continuous_relative_l2",
        "threshold": threshold,
        "values": errors,
        "times": times,
        "reference": benchmark + "-analytic-v1",
    }


def _quality(assessment: Record, execution: str) -> str:
    if execution != "SUCCESS":
        return "EXECUTION_FAILED"
    return {"PASS": "QUALIFIED", "FAIL": "ACCURACY_FAILED", "UNVERIFIED": "UNVERIFIED"}[
        text(assessment["status"])
    ]


def _cost(value: object) -> Record:
    cost = obj(
        value,
        {
            "wall_seconds",
            "solver_assessment_seconds",
            "quality_seconds",
            "storage_seconds",
            "bytes_written",
            "peak_rss_kib",
        },
    )
    for key in (
        "wall_seconds",
        "solver_assessment_seconds",
        "quality_seconds",
        "storage_seconds",
    ):
        if number(cost[key]) < 0:
            raise ValueError("Negative elapsed time")
    integer(cost["bytes_written"])
    if cost["peak_rss_kib"] is not None:
        integer(cost["peak_rss_kib"])
    return cost


def _rss() -> int | None:
    if platform.system() != "Linux":
        return None
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _zero_cost() -> Record:
    return {
        "wall_seconds": 0.0,
        "solver_assessment_seconds": 0.0,
        "quality_seconds": 0.0,
        "storage_seconds": 0.0,
        "bytes_written": 0,
        "peak_rss_kib": _rss(),
    }


def local_provenance() -> Record:
    """Capture only project source/specification files, never private snapshots."""
    paths = [
        Path(__file__),
        Path("scripts/t004_reference_solvers.py"),
        Path("scripts/t004_generate_dataset.py"),
    ]
    paths += sorted(Path("docs/benchmarks").glob("*.md"))
    source = {p.name: p.read_text() for p in paths if p.is_file()}
    versions = {"python": platform.python_version()}
    for name in ("numpy", "fenics-dolfinx"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            )
        )
    except subprocess.CalledProcessError, FileNotFoundError:
        # A restored source archive has no Git objects. Keep that limitation
        # explicit rather than inventing a commit or requiring the owner's .git.
        revision, dirty = "UNVERSIONED_SOURCE_ARCHIVE", True
    return {
        "revision": revision,
        "dirty": dirty,
        "bundle": source,
        "versions": versions,
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor() or "NOT_REPORTED",
            "system": platform.system(),
            "rank": "serial-only; native adapter checks",
            "threads": "unpinned/unmeasured",
        },
    }


def validate_catalog(value: object) -> Record:
    """Check strict nested schema, memberships, retry/quality and artifact links."""
    encode(value)
    catalog = obj(
        value,
        {
            "schema_id",
            "schema_version",
            "dataset_id",
            "mode",
            "protocol",
            "source",
            "versions",
            "split_policy",
            "memberships",
            "instances",
            "attempts",
            "artifacts",
            "normalization",
            "cost",
        },
    )
    if (
        catalog["schema_id"] != SCHEMA
        or type(catalog["schema_version"]) is not int
        or catalog["schema_version"] != 1
        or catalog["mode"] != "DEVELOPMENT_ONLY"
    ):
        raise ValueError("Unsupported dataset schema/version/mode")
    text(catalog["dataset_id"])
    protocol = obj(
        catalog["protocol"],
        {"id", "status", "specification", "metric", "checkpoints", "near_zero"},
    )
    if (
        protocol["id"] != PROTOCOL
        or protocol["status"] != "PROPOSED"
        or protocol["metric"] != "continuous_relative_l2"
        or protocol["checkpoints"] != TIMES
        or number(protocol["near_zero"]) != 1e-12
    ):
        raise ValueError("Protocol mismatch; thresholds must not drift")
    source = obj(catalog["source"], {"revision", "dirty", "bundle", "hardware"})
    text(source["revision"])
    if type(source["dirty"]) is not bool:
        raise ValueError("Invalid dirty flag")
    hardware = obj(
        source["hardware"], {"machine", "processor", "system", "rank", "threads"}
    )
    for v in hardware.values():
        text(v)
    versions = obj(catalog["versions"])
    if not versions:
        raise ValueError("Missing versions")
    for k, v in versions.items():
        text(k)
        text(v)
    policy = obj(
        catalog["split_policy"],
        {"seed", "algorithm", "counts", "distributions", "normalization_fit_role"},
    )
    integer(policy["seed"])
    for count in obj(policy["counts"], set(COUNTS)).values():
        integer(count)
    if policy != {
        "seed": 20261021,
        "algorithm": "sha256-sort-development-v1",
        "counts": dict(COUNTS),
        "distributions": "fixed-point-millionths-v1",
        "normalization_fit_role": "train",
    }:
        raise ValueError("Split policy mismatch")
    registry: dict[str, Record] = {}
    uris: set[str] = set()
    for item in rows(catalog["artifacts"]):
        _descriptor(item)
        key, uri = text(item["id"]), text(item["uri"])
        if key in registry or uri in uris:
            raise ValueError("Duplicate artifact identity/path")
        registry[key] = item
        uris.add(uri)
    used: set[str] = set()

    def link(value: object) -> Record:
        descriptor = _descriptor(value)
        key = text(descriptor["id"])
        if registry.get(key) != descriptor:
            raise ValueError("Unregistered artifact link")
        used.add(key)
        return descriptor

    link(protocol["specification"])
    link(source["bundle"])
    instances = rows(catalog["instances"])
    plan: list[Record] = []
    samples: dict[str, Record] = {}
    plan_keys = {
        "base_id",
        "group_id",
        "benchmark",
        "role",
        "parameters",
        "draws",
        "sample_id",
        "canonical",
        "times",
        "configurations",
    }
    for row in instances:
        obj(row, plan_keys | {"input", "qualified_attempt", "label_status", "cost"})
        plan.append({k: row[k] for k in plan_keys})
        samples[text(row["sample_id"])] = row
        link(row["input"])
        _cost(row["cost"])
    _validate_plan(plan)
    expected_groups: dict[str, Record] = {}
    for row in instances:
        group = text(row["group_id"])
        if group not in expected_groups:
            expected_groups[group] = {
                "group_id": group,
                "role": row["role"],
                "sample_ids": [],
            }
        items(expected_groups[group]["sample_ids"]).append(row["sample_id"])
    memberships = rows(catalog["memberships"])
    for membership in memberships:
        obj(membership, {"group_id", "role", "sample_ids"})
    if memberships != list(expected_groups.values()):
        raise ValueError("Membership/split leakage or missing group")
    histories: dict[str, list[Record]] = {key: [] for key in samples}
    attempt_ids: set[str] = set()
    for attempt in rows(catalog["attempts"]):
        obj(
            attempt,
            {
                "attempt_id",
                "sample_id",
                "configuration",
                "execution_status",
                "assessment",
                "label_status",
                "field",
                "report",
                "retry_of",
                "retry_reason",
                "cost",
            },
        )
        aid, sid = text(attempt["attempt_id"]), text(attempt["sample_id"])
        if aid in attempt_ids or sid not in samples:
            raise ValueError("Duplicate/orphan attempt")
        attempt_ids.add(aid)
        history, row = histories[sid], samples[sid]
        configs = items(row["configurations"])
        if (
            len(history) >= len(configs)
            or attempt["configuration"] != configs[len(history)]
        ):
            raise ValueError("Undeclared retry/configuration")
        _config(attempt["configuration"])
        previous = history[-1] if history else None
        if attempt["retry_of"] != (
            previous["attempt_id"] if previous else None
        ) or attempt["retry_reason"] != (
            previous["label_status"] if previous else None
        ):
            raise ValueError("Retry lineage mismatch")
        if previous and previous["label_status"] == "QUALIFIED":
            raise ValueError("Retry after qualification")
        execution = text(attempt["execution_status"])
        if execution not in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"):
            raise ValueError("Unknown execution status")
        assessment = obj(
            attempt["assessment"],
            {"status", "metric", "threshold", "values", "times", "reference"},
        )
        if (
            assessment["metric"] != "continuous_relative_l2"
            or assessment["reference"] != text(row["benchmark"]) + "-analytic-v1"
            or number(assessment["threshold"])
            != (0.01 if text(row["role"]).startswith("final_ood") else 0.005)
        ):
            raise ValueError("Assessment criterion/reference mismatch")
        measured = [number(v) for v in items(assessment["values"])]
        if assessment["status"] == "UNVERIFIED":
            if measured or assessment["times"] != []:
                raise ValueError("Unknown reference measurements must be absent")
        else:
            times = [] if row["benchmark"] == "poisson" else TIMES
            if (
                assessment["times"] != times
                or len(measured) != (len(times) or 1)
                or any(e < 0 for e in measured)
            ):
                raise ValueError("Invalid assessment checkpoints")
            expected = (
                "PASS"
                if max(measured[1:] if times else measured)
                <= number(assessment["threshold"])
                else "FAIL"
            )
            if assessment["status"] != expected:
                raise ValueError("Accuracy status contradicts measurements")
        if execution != "SUCCESS" and (
            attempt["field"] is not None or assessment["status"] != "UNVERIFIED"
        ):
            raise ValueError("Failed execution cannot yield a final label")
        if execution == "SUCCESS":
            link(attempt["field"])
        if attempt["label_status"] != _quality(assessment, execution):
            raise ValueError("Unqualified label promotion")
        link(attempt["report"])
        _cost(attempt["cost"])
        history.append(attempt)
    for sid, history in histories.items():
        row = samples[sid]
        if not history:
            raise ValueError("Missing attempts")
        last = history[-1]
        qualified = last["attempt_id"] if last["label_status"] == "QUALIFIED" else None
        if (
            row["qualified_attempt"] != qualified
            or row["label_status"] != last["label_status"]
        ):
            raise ValueError("Instance qualification contradicts attempt history")
        if qualified is None and len(history) != len(items(row["configurations"])):
            raise ValueError("Unrecorded retry; incomplete sample")
    normalization = obj(catalog["normalization"], set(BENCHMARKS))
    for descriptor in normalization.values():
        if descriptor is not None:
            link(descriptor)
    if used != set(registry):
        raise ValueError("Unreferenced artifact")
    _cost(catalog["cost"])
    return catalog


def _moments(field: Record) -> tuple[float, float]:
    times = [number(t) for t in items(field["times"])]
    values = (
        [items(v) for v in items(field["values"])]
        if times
        else [items(field["values"])]
    )
    weights = (
        [1.0]
        if not times
        else [
            ((times[i] - times[i - 1]) if i else 0.0) / 2
            + ((times[i + 1] - times[i]) if i + 1 < len(times) else 0.0) / 2
            for i in range(len(times))
        ]
    )
    if times:
        weights = [w / (times[-1] - times[0]) for w in weights]
    first: list[float] = []
    second: list[float] = []
    for snapshot in values:
        v = [number(x) for x in snapshot]
        if field["representation"] == "FV-piecewise-constant":
            edges = [number(x) for x in items(field["edges"])]
            widths = [b - a for a, b in zip(edges, edges[1:])]
            volume = math.fsum(widths)
            first.append(math.fsum(h * x for h, x in zip(widths, v)) / volume)
            second.append(math.fsum(h * x * x for h, x in zip(widths, v)) / volume)
        else:
            xy = [[number(x) for x in items(p)] for p in items(field["coordinates"])]
            m, s, volume = [], [], 0.0
            for triangle in items(field["triangles"]):
                ids = [integer(i) for i in items(triangle)]
                a, b, c = [xy[i] for i in ids]
                area = (
                    abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                    / 2
                )
                u, w, z = [v[i] for i in ids]
                volume += area
                m.append(area * (u + w + z) / 3)
                s.append(area * (u * u + w * w + z * z + u * w + u * z + w * z) / 6)
            first.append(math.fsum(m) / volume)
            second.append(math.fsum(s) / volume)
    return math.fsum(w * m for w, m in zip(weights, first)), math.fsum(
        w * s for w, s in zip(weights, second)
    )


def _channel(mean: float, variance: float) -> Record:
    if not math.isfinite(mean) or not math.isfinite(variance) or variance < -1e-12:
        raise ValueError("Invalid normalization moments")
    scale = math.sqrt(max(variance, 0.0))
    return {
        "mean": mean,
        "scale": scale if scale > 1e-12 else 1.0,
        "constant": scale <= 1e-12,
    }


def fit_normalization(
    catalog: Record, root: Path, benchmark: str, *, role: str = "train"
) -> Record:
    """Fit one canonical QUALIFIED label per training physical instance only."""
    if role != "train":
        raise PermissionError("Normalization is training-only")
    views = [
        v
        for v in rows(catalog["instances"])
        if v["benchmark"] == benchmark
        and v["role"] == "train"
        and v["canonical"]
        and v["label_status"] == "QUALIFIED"
    ]
    if not views:
        raise ValueError("No qualified canonical training group")
    history = {text(a["attempt_id"]): a for a in rows(catalog["attempts"])}
    moments = [
        _moments(
            obj(
                load_artifact(root, obj(history[text(v["qualified_attempt"])]["field"]))
            )
        )
        for v in views
    ]
    mean = math.fsum(m for m, _ in moments) / len(moments)
    second = math.fsum(s for _, s in moments) / len(moments)
    parameter_stats: Record = {}
    for k in _active(benchmark):
        values = [parameters(v)[k] for v in views]
        center = math.fsum(values) / len(values)
        parameter_stats[k] = _channel(
            center, math.fsum((v - center) ** 2 for v in values) / len(values)
        )
    ids = sorted(text(v["group_id"]) for v in views)
    return {
        "benchmark": benchmark,
        "fit_role": "train",
        "group_ids": ids,
        "membership_sha256": digest(encode(ids)),
        "weighting": "equal-instance/physical-volume/trapezoidal-time-v1",
        "field": _channel(mean, second - mean**2),
        "parameters": parameter_stats,
    }


def generate(
    root: Path, plan: list[Record], producer: Producer, provenance: Record
) -> Record:
    """Generate <=12 development views with <=3 declared attempts each.

    Expected numerical exceptions become explicit failed attempts. Storage errors
    propagate and leave an incomplete directory with no success catalog. Retry
    configs are predeclared; thresholds never change. Measured timings vary;
    reproducibility compares physical inputs, configs, statuses and field bytes.
    """
    started = perf_counter()
    provenance = deepcopy(provenance)
    _validate_plan(plan)  # No filesystem mutation for invalid/leaking plans.
    root.mkdir(mode=0o700)
    artifacts: list[Record] = []

    def store(name: str, value: object) -> Record:
        artifact = _artifact(root, name, value)
        artifacts.append(artifact)
        return artifact

    source = store("source-bundle", provenance["bundle"])
    spec = store(
        "specification",
        {
            "protocol": PROTOCOL,
            "status": "PROPOSED",
            "specifications": provenance["bundle"],
        },
    )
    catalog: Record = {
        "schema_id": SCHEMA,
        "schema_version": 1,
        "dataset_id": "development-t004-v1",
        "mode": "DEVELOPMENT_ONLY",
        "protocol": {
            "id": PROTOCOL,
            "status": "PROPOSED",
            "specification": spec,
            "metric": "continuous_relative_l2",
            "checkpoints": list(TIMES),
            "near_zero": 1e-12,
        },
        "source": {
            "revision": provenance["revision"],
            "dirty": provenance["dirty"],
            "bundle": source,
            "hardware": provenance["hardware"],
        },
        "versions": provenance["versions"],
        "split_policy": {
            "seed": 20261021,
            "algorithm": "sha256-sort-development-v1",
            "counts": dict(COUNTS),
            "distributions": "fixed-point-millionths-v1",
            "normalization_fit_role": "train",
        },
        "memberships": [],
        "instances": [],
        "attempts": [],
        "artifacts": artifacts,
        "normalization": dict.fromkeys(BENCHMARKS),
        "cost": _zero_cost(),
    }
    public_inputs: list[Record] = []
    for row in deepcopy(plan):
        instance_started = perf_counter()
        initial_bytes = sum(integer(a["bytes"]) for a in artifacts)
        sid, b, role = text(row["sample_id"]), text(row["benchmark"]), text(row["role"])
        index = len(items(catalog["instances"]))
        query = {
            "sample_id": sid,
            "group_id": row["group_id"],
            "benchmark": b,
            "parameters": row["parameters"],
            "times": row["times"],
        }
        inp = store(f"input-{index}", query)
        public_inputs.append(inp)
        attempts: list[Record] = []
        for attempt_index, configuration in enumerate(items(row["configurations"])):
            before = perf_counter()
            execute_start = perf_counter()
            raw_field: Record | None = None
            field: Record | None = None
            report: Record
            message: str | None = None
            try:
                report, raw_field = producer(b, parameters(row), _config(configuration))
            except (ValueError, ArithmeticError, RuntimeError, AssertionError) as exc:
                report = {"status": "FAILED", "message": f"{type(exc).__name__}: {exc}"}
            solver_time = perf_counter() - execute_start
            quality_start = perf_counter()
            try:
                encode(report)
                execution = text(report.get("status"))
                if execution not in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"):
                    raise ValueError("Unknown producer execution")
                if execution == "SUCCESS":
                    field = _field(
                        raw_field,
                        b,
                        [] if b == "poisson" else cast(list[object], TIMES),
                        parameters(row)["L"],
                    )
                elif raw_field is not None:
                    raise ValueError("Failed producer returned candidate")
                assessment = _assessment(report, b, role)
                if field is not None and items(field["times"]) != items(row["times"]):
                    field = deepcopy(field)
                    field["values"] = [
                        items(field["values"])[TIMES.index(number(t))]
                        for t in items(row["times"])
                    ]
                    field["times"] = row["times"]
                if field is not None:
                    _field(field, b, items(row["times"]), parameters(row)["L"])
            except (ValueError, ArithmeticError, KeyError, TypeError) as exc:
                message = f"Invalid producer output: {type(exc).__name__}: {exc}"
                report = {"status": "FAILED", "message": message}
                field, execution = None, "FAILED"
                assessment = _assessment(report, b, role)
            quality_time = perf_counter() - quality_start
            storage_start = perf_counter()
            name = f"sample-{index}-attempt-{attempt_index}"
            ref = store(name + "-field", field) if field is not None else None
            rep = store(name + "-report", report)
            storage_time = perf_counter() - storage_start
            label = _quality(assessment, execution)
            cost: Record = {
                "wall_seconds": perf_counter() - before,
                "solver_assessment_seconds": solver_time,
                "quality_seconds": quality_time,
                "storage_seconds": storage_time,
                "bytes_written": integer(rep["bytes"])
                + (integer(ref["bytes"]) if ref else 0),
                "peak_rss_kib": _rss(),
            }
            attempt: Record = {
                "attempt_id": name,
                "sample_id": sid,
                "configuration": configuration,
                "execution_status": execution,
                "assessment": assessment,
                "label_status": label,
                "field": ref,
                "report": rep,
                "retry_of": attempts[-1]["attempt_id"] if attempts else None,
                "retry_reason": attempts[-1]["label_status"] if attempts else None,
                "cost": cost,
            }
            attempts.append(attempt)
            items(catalog["attempts"]).append(attempt)
            if label == "QUALIFIED":
                break
        last = attempts[-1]
        cost = _zero_cost()
        for key in ("solver_assessment_seconds", "quality_seconds", "storage_seconds"):
            cost[key] = math.fsum(number(obj(a["cost"])[key]) for a in attempts)
        cost["wall_seconds"] = perf_counter() - instance_started
        cost["peak_rss_kib"] = _rss()
        cost["bytes_written"] = (
            sum(integer(a["bytes"]) for a in artifacts) - initial_bytes
        )
        instance = {
            **row,
            "input": inp,
            "qualified_attempt": last["attempt_id"]
            if last["label_status"] == "QUALIFIED"
            else None,
            "label_status": last["label_status"],
            "cost": cost,
        }
        items(catalog["instances"]).append(instance)
    groups: dict[str, Record] = {}
    for row in rows(catalog["instances"]):
        gid = text(row["group_id"])
        if gid not in groups:
            groups[gid] = {"group_id": gid, "role": row["role"], "sample_ids": []}
        items(groups[gid]["sample_ids"]).append(row["sample_id"])
    catalog["memberships"] = list(groups.values())
    for b in BENCHMARKS:
        eligible = any(
            v["benchmark"] == b
            and v["role"] == "train"
            and v["canonical"]
            and v["label_status"] == "QUALIFIED"
            for v in rows(catalog["instances"])
        )
        if eligible:
            obj(catalog["normalization"])[b] = store(
                "normalization-" + b, fit_normalization(catalog, root, b)
            )
    input_index = {
        "schema_id": SCHEMA + ".inputs",
        "schema_version": 1,
        "inputs": public_inputs,
    }
    write_json(root / "inputs.json", input_index)
    cost = _zero_cost()
    for key in ("solver_assessment_seconds", "quality_seconds", "storage_seconds"):
        cost[key] = math.fsum(
            number(obj(a["cost"])[key]) for a in rows(catalog["attempts"])
        )
    cost["wall_seconds"] = perf_counter() - started
    cost["peak_rss_kib"] = _rss()
    cost["bytes_written"] = sum(p.stat().st_size for p in root.iterdir())
    catalog["cost"] = cost
    validate_catalog(catalog)
    write_json(root / "catalog.json", catalog)
    return catalog


def reproducibility_digest(catalog: Record) -> str:
    """Stable scientific semantics; exclude variable timing/provenance bundles."""
    return digest(
        encode(
            {
                "plan": [
                    {
                        k: row[k]
                        for k in (
                            "sample_id",
                            "group_id",
                            "role",
                            "parameters",
                            "times",
                            "configurations",
                            "label_status",
                        )
                    }
                    for row in rows(catalog["instances"])
                ],
                "attempts": [
                    {
                        k: a[k]
                        for k in (
                            "configuration",
                            "execution_status",
                            "assessment",
                            "label_status",
                            "retry_of",
                        )
                    }
                    | {
                        "field_sha256": obj(a["field"])["sha256"]
                        if a["field"]
                        else None
                    }
                    for a in rows(catalog["attempts"])
                ],
            }
        )
    )


def read_inputs(root: Path) -> list[Record]:
    """Input-only consumer: never opens catalog, normalization or reference data."""
    index = obj(
        decode((root / "inputs.json").read_bytes()),
        {"schema_id", "schema_version", "inputs"},
    )
    if (
        index["schema_id"] != SCHEMA + ".inputs"
        or type(index["schema_version"]) is not int
        or index["schema_version"] != 1
    ):
        raise ValueError("Unsupported input index")
    result = []
    seen: set[str] = set()
    for descriptor in rows(index["inputs"]):
        query = obj(
            load_artifact(root, descriptor),
            {"sample_id", "group_id", "benchmark", "parameters", "times"},
        )
        if query["group_id"] != physical_id(
            text(query["benchmark"]), parameters(query)
        ):
            raise ValueError("Input physical identity mismatch")
        sid = text(query["sample_id"])
        if sid in seen:
            raise ValueError("Duplicate public input")
        seen.add(sid)
        times = items(query["times"])
        if times != ([] if query["benchmark"] == "poisson" else TIMES) and (
            len(times) < 2 or any(t not in TIMES for t in times)
        ):
            raise ValueError("Invalid input checkpoints")
        result.append(query)
    return result


def freeze_access(
    root: Path,
    path: Path,
    *,
    model: str,
    criterion: str,
    calibration: str | None = None,
) -> None:
    """Exclusively bind selected method and optional calibration to exact catalog.

    This records external artifact identities; it does not train/calibrate a model.
    Selection permits calibration, final evaluation also needs a calibration hash.
    """
    reader = DatasetReader(root, "train")
    value = {
        "schema_id": SCHEMA + ".access",
        "schema_version": 1,
        "catalog_sha256": digest((root / "catalog.json").read_bytes()),
        "normalization_sha256": digest(encode(reader._catalog["normalization"])),
        "model_sha256": _hash(model),
        "criterion_sha256": _hash(criterion),
        "calibration_sha256": _hash(calibration) if calibration is not None else None,
    }
    write_json(path, value)


class DatasetReader:
    """Offline role-limited reader with eager artifact verification and access log.

    Public membership copies contain no reference/error/qualification data. A caller with
    direct filesystem access can bypass this API; use separate OS identities or
    stores for genuinely sealed final labels. No cryptographic authentication is
    promised. Access events can be exclusively exported for an offline audit.
    """

    def __init__(self, root: Path, purpose: str, freeze: Path | None = None) -> None:
        if purpose not in ("train", "validation", "calibration", "evaluation"):
            raise ValueError("Unknown read purpose")
        self._root = root
        self._catalog = deepcopy(
            validate_catalog(decode((root / "catalog.json").read_bytes()))
        )
        self._purpose = purpose
        self._catalog_hash = digest((root / "catalog.json").read_bytes())
        self._frozen: Record | None = None
        self._audit: list[Record] = []
        if purpose in ("calibration", "evaluation"):
            if freeze is None:
                raise PermissionError("Frozen selection/evaluation record required")
            record = obj(
                decode(freeze.read_bytes()),
                {
                    "schema_id",
                    "schema_version",
                    "catalog_sha256",
                    "normalization_sha256",
                    "model_sha256",
                    "criterion_sha256",
                    "calibration_sha256",
                },
            )
            if (
                record["schema_id"] != SCHEMA + ".access"
                or type(record["schema_version"]) is not int
                or record["schema_version"] != 1
            ):
                raise ValueError("Invalid access schema")
            _hash(record["model_sha256"])
            _hash(record["criterion_sha256"])
            if record["catalog_sha256"] != self._catalog_hash or record[
                "normalization_sha256"
            ] != digest(encode(self._catalog["normalization"])):
                raise PermissionError("Frozen catalog/normalization changed")
            if purpose == "evaluation" and record["calibration_sha256"] is None:
                raise PermissionError("Freeze calibration before final access")
            if record["calibration_sha256"] is not None:
                _hash(record["calibration_sha256"])
            self._frozen = record
        self.verify()

    @property
    def memberships(self) -> list[Record]:
        """Public IDs and roles only; never expose held-out errors or labels."""
        return deepcopy(rows(self._catalog["memberships"]))

    def verify(self) -> None:
        for descriptor in rows(self._catalog["artifacts"]):
            load_artifact(self._root, descriptor)
        for instance in rows(self._catalog["instances"]):
            query = obj(load_artifact(self._root, obj(instance["input"])))
            expected = {
                k: instance[k]
                for k in ("sample_id", "group_id", "benchmark", "parameters", "times")
            }
            if query != expected:
                raise ValueError("Input artifact differs from catalog")
        instances = {text(i["sample_id"]): i for i in rows(self._catalog["instances"])}
        for attempt in rows(self._catalog["attempts"]):
            row = instances[text(attempt["sample_id"])]
            b = text(row["benchmark"])
            report = obj(load_artifact(self._root, obj(attempt["report"])))
            if (
                report.get("status") != attempt["execution_status"]
                or _assessment(report, b, text(row["role"])) != attempt["assessment"]
            ):
                raise ValueError("Report/assessment contradiction")
            if attempt["field"] is not None:
                _field(
                    load_artifact(self._root, obj(attempt["field"])),
                    b,
                    items(row["times"]),
                    parameters(row)["L"],
                )
        for b, normalization_descriptor in obj(self._catalog["normalization"]).items():
            if normalization_descriptor is not None:
                observed = load_artifact(self._root, obj(normalization_descriptor))
                if observed != fit_normalization(self._catalog, self._root, b):
                    raise ValueError("Normalization differs from training-only moments")

    def label(self, sample_id: str) -> Record:
        row = next(
            (
                r
                for r in rows(self._catalog["instances"])
                if r["sample_id"] == sample_id
            ),
            None,
        )
        if row is None:
            raise ValueError("Unknown sample ID")
        role = text(row["role"])
        allowed = role == self._purpose or (
            self._purpose == "evaluation" and role.startswith("final_")
        )
        if not allowed:
            raise PermissionError("Reference role/purpose mismatch")
        if (
            self._purpose != "train"
            and obj(self._catalog["normalization"])[text(row["benchmark"])] is None
        ):
            raise PermissionError("Training normalization must be frozen first")
        if digest((self._root / "catalog.json").read_bytes()) != self._catalog_hash:
            raise PermissionError("Catalog changed after reader opened")
        if row["label_status"] != "QUALIFIED":
            raise ValueError("Reference label is not qualified")
        attempt = next(
            a
            for a in rows(self._catalog["attempts"])
            if a["attempt_id"] == row["qualified_attempt"]
        )
        field = obj(load_artifact(self._root, obj(attempt["field"])))
        self._audit.append(
            {
                "sample_id": sample_id,
                "role": role,
                "purpose": self._purpose,
                "catalog_sha256": self._catalog_hash,
                "freeze": self._frozen,
            }
        )
        return field

    def write_audit(self, path: Path) -> None:
        write_json(path, {"schema_version": 1, "events": self._audit})
