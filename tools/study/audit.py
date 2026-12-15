"""Cross-check raw development fields with analytic element moments and independent totals."""

import argparse
import math
from collections import Counter, defaultdict
from compression import zstd
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from typing import Any

import numpy as np

from scientific_solvers import dataset as ds
from study.protocol import private_root, sha, verify
from study.sandbox import read

Key = tuple[str, str, str]
Triangle = tuple[int, int, int]
Point = tuple[float, float]


def _wave(vertices: Any, k: int, sign: int) -> Any:
    """Integrals of cos(pi*(k*x + sign*y)) times each local P1 basis.

    Expand the phase relative to vertex zero. The order n integral of
    (b*l1+c*l2)**n/n! times basis j has denominator (n+3)! and factors
    (1,r+1,n-r+1) for the term b**r*c**(n-r). The determinant is separate.
    """
    phi = math.pi * (k * vertices[:, :, 0] + sign * vertices[:, :, 1])
    b = phi[:, 1] - phi[:, 0]
    c = phi[:, 2] - phi[:, 0]
    if np.max(np.abs([b, c])) > 0.30:
        raise ValueError("Phase increment exceeds the expansion bound")
    out = np.zeros_like(vertices[:, :, 0], dtype=np.complex128)
    for n in range(15):
        coeff = (1j) ** n / math.factorial(n + 3)
        for r in range(n + 1):
            term = coeff * b**r * c ** (n - r)
            out[:, 0] += term
            out[:, 1] += term * (r + 1)
            out[:, 2] += term * (n - r + 1)
    return (out * np.exp(1j * phi[:, :1])).real


@lru_cache(maxsize=4)
def _geometry(
    points: tuple[Point, ...], triangles: tuple[Triangle, ...]
) -> tuple[Any, Any, Any, Any]:
    ids: Any = np.asarray(triangles, dtype=np.int64)
    xy: Any = np.asarray(points, dtype=np.float64)
    if (
        ids.shape != (2048, 3)
        or xy.shape != (1089, 2)
        or ids.min() != 0
        or ids.max() != 1088
    ):
        raise ValueError("Incorrect P1 resolution")
    vertices = xy[ids]
    a = vertices[:, 1] - vertices[:, 0]
    b = vertices[:, 2] - vertices[:, 0]
    det = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    if not np.allclose(det, 1 / 1024, atol=1e-14, rtol=0):
        raise ValueError("Nonuniform or degenerate cells")

    def mode(k: int) -> Any:
        return (det[:, None] / 2) * (_wave(vertices, k, -1) - _wave(vertices, k, 1))

    return ids, det, mode(1), mode(2)


def _p1(
    family: str, p: dict[str, float], field: ds.Record, t: float, v: Any
) -> tuple[float, float, float]:
    def point(item: object) -> Point:
        x, y = ds.items(item)
        return ds.number(x), ds.number(y)

    def triangle(item: object) -> Triangle:
        i, j, k = ds.items(item)
        return ds.integer(i), ds.integer(j), ds.integer(k)

    ids, det, f1, f2 = _geometry(
        tuple(map(point, ds.items(field["coordinates"]))),
        tuple(map(triangle, ds.items(field["triangles"]))),
    )
    width = p["L"]
    u = v[ids] - p["b"]
    mass = float(np.sum(det * ((u.sum(axis=1)) ** 2 + (u * u).sum(axis=1)))) / 24

    def amplitude(k: int) -> float:
        factor = p["A"] * (1 if k == 1 else p["beta"])
        if family == "poisson":
            return factor / p["kappa"]
        eigenvalue = (k * math.pi / width) ** 2 + math.pi**2
        return factor * math.exp(-t * p["kappa"] * eigenvalue)

    x, y = amplitude(1), amplitude(2)
    inner = float(np.sum(u * (x * f1 + y * f2)))
    fluct = (x * x + y * y) / 4
    reference = fluct + p["b"] * (p["b"] + 8 * x / math.pi**2)
    error = math.fsum([mass, fluct, -2 * inner])
    return width * error, width * reference, width * fluct


def _p0(
    p: dict[str, float], field: ds.Record, t: float, v: Any
) -> tuple[float, float, float]:
    width = p["L"]
    edges = np.asarray(field["edges"], dtype=float)
    h = np.diff(edges)
    if (
        h.shape != (512,)
        or abs(edges[0]) > 1e-14
        or not np.allclose(h, width / 512, rtol=0, atol=1e-14)
    ):
        raise ValueError("Incorrect P0 geometry")
    amplitude = (p["A"], p["beta"] * p["A"], p["gamma"])
    center = (edges[1:] + edges[:-1]) / 2 - p["c"] * t
    phase = 2 * math.pi * (center / width - p["phase"])
    projection = sum(
        a * np.sinc(k * h / width) * np.sin(k * phase)
        for k, a in enumerate(amplitude, 1)
    )
    norm2 = width * sum(a * a for a in amplitude) / 2
    error = math.fsum([norm2, float(np.sum(h * v * (v - 2 * projection)))])
    return error, norm2, norm2


def independent_error(group: ds.Record, field: ds.Record) -> ds.Record:
    """Element mass and analytic sine moments. No production quadrature calls."""
    p = ds.parameters(group)
    family = ds.text(group["benchmark"])
    steady = family == "poisson"
    times = [] if steady else [0.0, 0.0625, 0.125, 0.25]
    if field["times"] != times:
        raise ValueError("Incorrect checkpoint times")
    norms = []
    errors = []
    ratios = []
    fluctuations = []
    for t, frame in zip(times or [0.0], ds.items(field["values"]), strict=True):
        values = np.asarray(frame, dtype=float)
        if (
            values.shape != ((512,) if family == "transport" else (1089,))
            or not np.isfinite(values).all()
        ):
            raise ValueError("Bad detached values")
        e, n, f = (
            _p0(p, field, t, values)
            if family == "transport"
            else _p1(family, p, field, t, values)
        )
        if min(n, f) <= 1e-24 or e < 0:
            raise ArithmeticError("Degenerate expression outside audit domain")
        errors.append(math.sqrt(e))
        norms.append(math.sqrt(n))
        ratios.append(math.sqrt(e / n))
        fluctuations.append(math.sqrt(e / f))
    weights = [1] if steady else [1, 2, 3, 2]

    def weighted(samples: list[float]) -> float:
        return math.fsum(w * x * x for w, x in zip(weights, samples, strict=True))

    return {
        "absolute": errors,
        "norm": norms,
        "relative": ratios,
        "fluctuation_relative": fluctuations,
        "weighted_ratio": math.sqrt(weighted(errors) / weighted(norms)),
        "primary": max(ratios if steady else ratios[1:]),
    }


def delta(a: object, b: object, key: str) -> float:
    if a is None and b is None:
        return 0.0
    if isinstance(a, list):
        return max(
            (delta(x, y, key) for x, y in zip(a, ds.items(b), strict=True)), default=0.0
        )
    difference = abs(ds.number(a) - ds.number(b))
    if difference > 1e-8:
        raise ValueError(f"{key} disagreement {difference:.4g}")
    return difference


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(values) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])


def _rate(item: object, count: int, n: int) -> None:
    r = ds.obj(item)
    if r["count"] != count or r["denominator"] != n:
        raise ValueError("Rate denominator mismatch")
    if n == 0:
        if r["fraction"] is not None or r["wilson"] is not None:
            raise ValueError("Empty denominator was estimated")
        return
    delta(r["fraction"], count / n, "rate")
    z = 1.959963984540054
    x = count + z * z / 2
    y = z * math.sqrt(count * (1 - count / n) + z * z / 4)
    delta(r["wilson"], [(x - y) / (n + z * z), (x + y) / (n + z * z)], "interval")


def _aggregate(cell: ds.Record, group: list[ds.Record]) -> float:
    n = len(group)
    if n != cell["n"] or len(set(r["group"] for r in group)) != n:
        raise ValueError("Incomplete cell")
    passes = sum(r["grade"] == "PASS" for r in group)
    accepted = sum("ACCEPT" in ds.items(r["actions"]) for r in group)
    direct = sum(r["actions"] == ["ACCEPT"] for r in group)
    bad = sum(
        "ACCEPT" in ds.items(r["actions"]) and r["grade"] == "FAIL" for r in group
    )
    bad_direct = sum(r["actions"] == ["ACCEPT"] and r["grade"] == "FAIL" for r in group)
    _rate(cell["pass"], passes, n)
    _rate(cell["false_per_accepted"], bad, accepted)
    _rate(cell["false_per_query"], bad, n)
    _rate(cell["false_per_direct"], bad_direct, direct)
    _rate(cell["direct"], direct, n)
    for key, action in (("corrections", "CORRECT"), ("fallbacks", "FALLBACK")):
        if cell[key] != sum(action in ds.items(r["actions"]) for r in group):
            raise ValueError("Mechanism count changed")
    if cell["execution"] != dict(Counter(r["execution"] for r in group)):
        raise ValueError("Status counts changed")
    diffs = []
    for key, source, factor, q in (
        ("error_mean", "error", 1, None),
        ("error_median", "error", 1, 0.5),
        ("error_p95", "error", 1, 0.95),
        ("warm_median_ms", "warm", 1000, 0.5),
        ("warm_p95_ms", "warm", 1000, 0.95),
        ("cold_median_ms", "cold", 1000, 0.5),
        ("cold_p95_ms", "cold", 1000, 0.95),
        ("first_use_median_ms", "first", 1000, 0.5),
        ("warm_mean_seconds", "mean", 1, None),
    ):
        vals = [factor * ds.number(r[source]) for r in group if r[source] is not None]
        record = ds.obj(cell[key])
        if record["n"] != len(vals):
            raise ValueError("Measured count changed")
        expected = (fmean(vals) if q is None else _quantile(vals, q)) if vals else None
        diffs.append(delta(record["value"], expected, key))
    diffs.append(
        delta(
            cell["worst"],
            max(
                (ds.number(r["error"]) for r in group if r["error"] is not None),
                default=None,
            ),
            "worst",
        )
    )
    return max(diffs)


def _one(
    root: Path, item: ds.Record, group: ds.Record, entry: ds.Record, previous: str
) -> tuple[str, ds.Record, dict[str, float]]:
    folder = root / "units" / str(entry["unit"]).zfill(6)
    output = folder / "worker"
    receipt = read(folder / "receipt.json")
    process = ds.obj(receipt["process"])
    if (
        entry != receipt["entry"]
        or receipt["previous_sha256"] != previous
        or any(item[k] != v for k, v in entry.items())
    ):
        raise ValueError("Broken receipt or assessment order")
    intent = folder / "intent.json"
    if intent.is_file():
        start = read(intent)
        if (
            start["entry"] != entry
            or start["previous_sha256"] != previous
            or datetime.fromisoformat(ds.text(start["started_utc"]))
            > datetime.fromisoformat(ds.text(receipt["completed_utc"]))
        ):
            raise ValueError("Intent mismatch")
    elif not process.get("interrupted"):
        raise ValueError("Intent absent")
    artifacts = ds.obj(receipt["artifacts"])
    if {p.name: sha(p) for p in output.iterdir()} != artifacts:
        raise ValueError("Changed trial bytes")
    anchor = "stress" if entry["intervention"] else "warm-1"
    elapsed = {}
    actions = []
    raw = None
    status = None
    cases = ds.rows(receipt["rows"])
    expected = (
        ["stress"] if entry["intervention"] else ["cold", "warm-1", "warm-2", "warm-3"]
    )
    if [r["repeat"] for r in cases] != expected:
        raise ValueError("Wrong number or order of attempts")
    for row in cases:
        key = ds.text(row["repeat"])
        replica = ds.obj(ds.obj(item["repeats"])[key])
        if (
            row["execution"] != replica["execution"]
            or row["returned"] != replica["returned"]
        ):
            raise ValueError("Attempt status discrepancy")
        if key == anchor:
            status = ds.text(row["execution"])
        if not row["returned"]:
            continue
        end = read(output / (key + ".end"))
        if (
            artifacts[key + ".json.zst"] != end["sha256"]
            or end["execution"] != row["execution"]
        ):
            raise ValueError("Execution or hash mismatch")
        elapsed[key] = ds.number(end["query_seconds"])
        if replica["seconds"] != elapsed[key]:
            raise ValueError("Wrong repeat latency")
        if key == anchor:
            buf = zstd.decompress((output / (key + ".json.zst")).read_bytes())
            if ds.digest(buf) != end["raw_sha256"]:
                raise ValueError("Wrong decompressed bytes")
            raw = ds.obj(ds.decode(buf))
            executed = ds.obj(raw["execution"])
            if raw["wall_seconds"] != elapsed[key] or executed["status"] != status:
                raise ValueError("Mismatched primary")
            actions = [
                ds.text(a["action"])
                for a in ds.rows(ds.obj(executed["details"])["actions"])
            ]
    if status != item["execution"] or actions != item["actions"]:
        raise ValueError("Incorrect actions or status")
    error = None
    grade = "UNVERIFIED"
    diffs = {}
    if status == "SUCCESS" and raw is not None:
        field = ds.obj(raw["field"])
        if ds.digest(ds.encode(field)) != item["field_sha256"]:
            raise ValueError("Field hash mismatch")
        metrics = independent_error(group, field)
        error = ds.number(metrics["primary"])
        for k, v in metrics.items():
            diffs[k] = delta(v, ds.obj(item["metrics"])[k], k)
        diffs["error"] = delta(item["error"], error, "error")
        grade = (
            "PASS" if error <= (0.05 if group["profile"] == "id" else 0.10) else "FAIL"
        )
    elif item["error"] is not None or (raw is not None and raw["field"] is not None):
        raise ValueError("Failure contributed a field")
    if item["validation"] != grade:
        raise ValueError("Reference classification differs")
    warm = [dt for k, dt in elapsed.items() if k.startswith("warm")]
    cold = elapsed.get("cold")
    first = None
    if cold is not None and "started" in process:
        loaded = ds.number(read(output / "provider.json")["loaded"])
        first = loaded - ds.number(process["started"]) + cold
    result: ds.Record = {
        "group": entry["group"],
        "execution": status,
        "grade": grade,
        "error": error,
        "actions": actions,
        "cold": cold,
        "first": first,
        "warm": median(warm) if warm else None,
        "mean": fmean(warm) if warm else None,
        "attempts": len(cases),
        "elapsed": len(elapsed),
    }
    return sha(folder / "receipt.json"), result, diffs


def key(row: ds.Record) -> Key:
    return ds.text(row["family"]), ds.text(row["profile"]), ds.text(row["method"])


def audit(root: Path, digest: str, directory: Path) -> ds.Record:
    started = perf_counter()
    header, pool, plan = verify(root, digest, host_required=False)
    report = read(directory / "summary.json")
    assessment = read(directory / "assessment.json")
    completion = read(root / "completed.json")
    observations = directory / "observations.jsonl"
    if (
        report["freeze_sha256"] != digest
        or assessment["freeze_sha256"] != digest
        or completion["freeze_sha256"] != digest
        or report["assessment_sha256"] != sha(directory / "assessment.json")
        or report["observations_sha256"] != sha(observations)
        or assessment["observations_sha256"] != sha(observations)
        or assessment["completed_sha256"] != sha(root / "completed.json")
    ):
        raise ValueError("Altered analysis chain")
    membership = {g["group_id"]: g for g in pool}
    totals: dict[Key, list[ds.Record]] = defaultdict(list)
    differences: dict[str, float] = {}
    previous = digest
    measured = attempts = returned = stress = 0
    with observations.open("rb") as stream:
        for i, (entry, buf) in enumerate(zip(plan, stream, strict=True)):
            item = ds.obj(ds.decode(buf))
            group = membership[entry["group"]]
            if (
                item["family"] != group["benchmark"]
                or item["profile"] != group["profile"]
            ):
                raise ValueError("Population mismatch")
            previous, row, diffs = _one(root, item, group, entry, previous)
            if entry["intervention"] is None:
                totals[key(item)].append(row)
            else:
                stress += 1
            attempts += ds.integer(row["attempts"])
            returned += ds.integer(row["elapsed"])
            measured += int(row["error"] is not None)
            for name, value in diffs.items():
                differences[name] = max(value, differences.get(name, 0.0))
            if (i + 1) % 512 == 0:
                print(i + 1, "units checked independently", flush=True)
    cells = ds.rows(report["cells"])
    if (
        len(cells) != len(totals)
        or set(map(key, cells)) != set(totals)
        or attempts != header["attempts"]
        or previous != completion["head_sha256"]
        or previous != assessment["head_sha256"]
    ):
        raise ValueError("Incomplete audit")
    aggregate = max(_aggregate(c, totals[key(c)]) for c in cells)
    return {
        "scope": header["scope"],
        "freeze_sha256": digest,
        "head_sha256": previous,
        "summary_sha256": sha(directory / "summary.json"),
        "script_sha256": sha(Path(__file__)),
        "measurement": "P1 element mass and Fourier load by order-14 phase expansion, exact P0 sine averages",
        "units": len(plan),
        "attempts": attempts,
        "recorded_times": returned,
        "interventions": stress,
        "primary_fields_checked": measured,
        "cells_checked": len(cells),
        "grade_mismatches": 0,
        "maximum_differences": differences,
        "largest_summary_difference": aggregate,
        "seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input", default="assessment")
    args = parser.parse_args()
    if Path(args.input).name != args.input or args.input.startswith("."):
        parser.error("Use a child assessment directory")
    path = private_root(args.name)
    source = path / args.input
    result = audit(path, args.digest, source)
    ds.write_json(source / "independent.json", result)
    print(ds.encode(result).decode().strip())
