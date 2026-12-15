"""Assemble a private offline view of measured fields from a closed development run."""

import argparse
import base64
import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.development import require_development
from scientific_solvers.strategy import METHODS
from study.evaluate import observations, unpack
from study.protocol import private_root, sha, verify
from study.sandbox import read

# Interior, non-node coordinates on both sides of the diagonal.
PROBES = ((0.13623046875, 0.6826171875), (0.72802734375, 0.251953125))


def _reference(
    family: str, params: dict[str, float], time: float, x: float, y: float
) -> float:
    p = params
    if family == "transport":
        phase = math.tau * (x - p["phase"] - p["c"] * time / p["L"])
        return math.fsum(
            a * math.sin(m * phase)
            for m, a in enumerate((p["A"], p["A"] * p["beta"], p["gamma"]), start=1)
        )
    result = p["b"]
    for m, amplitude in ((1, p["A"]), (2, p["A"] * p["beta"])):
        lam = math.pi**2 * (1 + (m / p["L"]) ** 2)
        response = (
            1 / p["kappa"]
            if family == "poisson"
            else math.exp(-p["kappa"] * time * lam)
        )
        result += (
            amplitude * response * math.sin(math.pi * m * x) * math.sin(math.pi * y)
        )
    return result


def _p1_order(field: ds.Record) -> list[int]:
    """Accept only the documented grid and diagonals, in arbitrary node order."""
    order = []
    for point in ds.items(field["coordinates"]):
        x, y = map(ds.number, ds.items(point))
        i, j = round(32 * x), round(32 * y)
        if not (
            0 <= i <= 32
            and 0 <= j <= 32
            and abs(x - i / 32) < 1e-13
            and abs(y - j / 32) < 1e-13
        ):
            raise ValueError("Unsupported P1 geometry")
        order.append(33 * j + i)
    if sorted(order) != list(range(33**2)):
        raise ValueError("Missing or repeated P1 node")
    triangles = ds.items(field["triangles"])
    expected: set[tuple[int, ...]] = set()
    for j in range(32):
        for i in range(32):
            a = 33 * j + i
            expected.update(((a, a + 1, a + 34), (a, a + 33, a + 34)))
    for tri in triangles:
        ids = [ds.integer(n) for n in ds.items(tri)]
        if len(ids) != 3 or max(ids) >= len(order):
            raise ValueError("Malformed P1 cell")
        key = tuple(sorted(order[n] for n in ids))
        if key not in expected:
            raise ValueError("Changed or repeated P1 cell")
        expected.remove(key)
    if expected:
        raise ValueError("Incomplete P1 connectivity")
    return sorted(range(len(order)), key=order.__getitem__)


def _point(values: list[float], x: float, y: float) -> float:
    """Reference probes use a local barycentric solve on the exported triangular grid."""
    if len(values) == 512:
        return values[math.floor(512 * x)]
    import numpy as np

    i, j = int(x * 32), int(y * 32)
    left = j * 33 + i
    for other in (left + 1, left + 33):
        nodes = [left, other, left + 34]
        basis = np.array([[k % 33 / 32, k // 33 / 32, 1.0] for k in nodes])
        coeff = np.linalg.solve(basis.T, [x, y, 1.0])
        if min(coeff) >= -1e-14:
            return float(coeff @ np.array([values[k] for k in nodes]))
    raise ValueError("Invalid probe")


def _field(family: str, length: float, field: ds.Record) -> ds.Record:
    """Keep the original double values, with an explicit little-endian wire format."""
    if field["times"] != ([] if family == "poisson" else ds.TIMES):
        raise ValueError("Unknown observation grid")
    if family == "transport":
        edges = [ds.number(e) for e in ds.items(field["edges"])]
        if len(edges) != 513 or any(
            abs(x - i * length / 512) > 1e-13 for i, x in enumerate(edges)
        ):
            raise ValueError("Unexpected periodic grid")
        order = list(range(512))
    elif family in ("poisson", "heat"):
        order = _p1_order(field)
    else:
        raise ValueError("Unsupported physical family")
    frames = ds.items(field["values"])
    if len(frames) != (1 if family == "poisson" else 4):
        raise ValueError("Missing observation")
    encoded = []
    checks = []
    for frame in frames:
        native = [ds.number(value) for value in ds.items(frame)]
        if len(native) != len(order):
            raise ValueError("Wrong number of values")
        vector = [native[k] for k in order]
        encoded.append(
            base64.b64encode(struct.pack(f"<{len(order)}d", *vector)).decode()
        )
        checks.append([_point(vector, x, y) for x, y in PROBES])
    return {"frames": encoded, "checks": checks}


def _query(root: Path, group: ds.Record, row: ds.Record) -> ds.Record:
    """Anchor images to warm one and retain a missing primary as missing."""
    require_development(group)
    family = ds.text(group["benchmark"])
    if (
        row["intervention"] is not None
        or row["group"] != group["group_id"]
        or row["family"] != family
        or row["profile"] != group["profile"]
    ):
        raise ValueError("Unexpected study observation")
    result = {
        k: row[k]
        for k in (
            "unit",
            "execution",
            "runtime",
            "validation",
            "error",
            "limit",
            "field_sha256",
            "flags",
            "work",
            "warm_median",
            "seconds",
            "score",
            "cutoff",
            "subsolves",
            "sweeps",
            "correction_steps",
            "fallback_steps",
            "partition_steps",
            "shared_flux_weight",
            "accepted",
            "direct",
            "corrected",
            "fallback",
        )
    }
    result["steps"] = []
    result["frames"] = []
    result["relative"] = []
    result["absolute"] = []
    returned = ds.obj(ds.obj(row["repeats"])["warm-1"])["returned"]
    if returned is not True:
        if (
            row["field_sha256"] is not None
            or row["validation"] != "UNVERIFIED"
            or row["error"] is not None
        ):
            raise ValueError("Unreturned primary cannot provide a field")
        return result
    output = root / "units" / f"{ds.integer(row['unit']):06}" / "worker"
    raw = unpack(output, "warm-1")
    state = ds.obj(raw["execution"])
    details = ds.obj(state["details"])
    steps = ds.rows(details["actions"])
    if (
        raw["method"] != row["method"]
        or raw["family"] != family
        or raw["intervention"] is not None
        or row["execution"] != state["status"]
        or row["seconds"] != raw["wall_seconds"]
        or row["actions"] != [a["action"] for a in steps]
    ):
        raise ValueError("Inconsistent query or decision trace")
    result["steps"] = steps
    if raw["field"] is None:
        if row["field_sha256"] is not None or row["validation"] != "UNVERIFIED":
            raise ValueError("Unexpected absent field")
        return result
    field = ds.obj(raw["field"])
    if (
        ds.digest(ds.encode(field)) != row["field_sha256"]
        or row["execution"] != "SUCCESS"
    ):
        raise ValueError("Changed or failed field")
    result.update(_field(family, ds.parameters(group)["L"], field))
    metrics = ds.obj(row["metrics"])
    for k in ("relative", "absolute"):
        if len(ds.items(metrics[k])) != len(ds.items(result["frames"])):
            raise ValueError("Mismatched metrics")
        result[k] = metrics[k]
    return result


def choose(pool: list[ds.Record], rows: list[ds.Record]) -> dict[str, list[str]]:
    """First in frozen stratum order plus two explicitly labelled population extremes."""
    picks: dict[str, list[str]] = defaultdict(list)
    strata: set[tuple[object, ...]] = set()
    peaks: dict[tuple[str, str, str], tuple[str, float]] = {}
    mapped: dict[str, dict[str, ds.Record]] = defaultdict(dict)
    for row in rows:
        m = ds.text(row["method"])
        if m not in METHODS or row["intervention"] is not None:
            continue
        key = ds.text(row["group"])
        if m in mapped[key]:
            raise ValueError("Repeated route in group")
        mapped[key][m] = row
    for g in pool:
        require_development(g)
        key = ds.text(g["group_id"])
        block = mapped[key]
        if (
            set(block) != set(METHODS)
            or len({v["stratum"] for v in block.values()}) != 1
        ):
            raise ValueError("Unpaired field group")
        stratum = ds.text(block["hybrid"]["stratum"])
        f, p = ds.text(g["benchmark"]), ds.text(g["profile"])
        if (f, p, stratum) not in strata:
            picks[key].append(
                "First in "
                + (stratum + " stratum" if stratum != "all" else "population")
            )
            strata.add((f, p, stratum))
        for m in ("neural", "hybrid"):
            if block[m]["error"] is None:
                continue
            value = ds.number(block[m]["error"])
            if (f, p, m) not in peaks or value > peaks[f, p, m][1]:
                peaks[f, p, m] = key, value
    if set(mapped) != {g["group_id"] for g in pool}:
        raise ValueError("Unrecognized study case")
    for (_, _, m), (key, _) in peaks.items():
        picks[key].append(f"Largest {m} error")
    return dict(picks)


def collect(root: Path, digest: str) -> ds.Record:
    header, pool, plan = verify(root, digest, host_required=False)
    directory = root / ("assessed" if header["scope"] == "pilot" else "assessment")
    rows = observations(root, digest, directory)
    report = read(directory / "summary.json")
    independent = read(directory / "independent.json")
    if (
        independent["summary_sha256"] != sha(directory / "summary.json")
        or independent["freeze_sha256"] != digest
        or independent["grade_mismatches"] != 0
        or independent["head_sha256"] != read(root / "completed.json")["head_sha256"]
        or report["observations_sha256"] != sha(directory / "observations.jsonl")
        or report["assessment_sha256"] != sha(directory / "assessment.json")
        or report["freeze_sha256"] != digest
    ):
        raise ValueError("An audited development study is required")
    picks = choose(pool, rows)
    cases = []
    mapped = {(r["group"], r["method"]): r for r in rows if r["intervention"] is None}
    for g in pool:
        key = ds.text(g["group_id"])
        if key not in picks:
            continue
        p = ds.parameters(g)
        family = ds.text(g["benchmark"])
        times = [0.0] if family == "poisson" else ds.TIMES
        cases.append(
            {
                **g,
                "selection": picks[key],
                "stratum": mapped[key, "hybrid"]["stratum"],
                "times": times,
                "references": [
                    [_reference(family, p, t, x, y) for x, y in PROBES] for t in times
                ],
                "methods": {
                    method: _query(root, g, mapped[key, method]) for method in METHODS
                },
            }
        )
    events = ds.rows(report["interventions"])
    if [r["unit"] for r in events] != [
        e["unit"] for e in plan if e["intervention"] is not None
    ]:
        raise ValueError("Missing or reordered intervention")
    return {
        "scope": header["scope"],
        "summary_sha256": independent["summary_sha256"],
        "freeze_sha256": digest,
        "observations_sha256": report["observations_sha256"],
        "groups": len(pool),
        "cases": cases,
        "events": events,
        "probes": [list(p) for p in PROBES],
        "order": list(METHODS),
    }


def document(data: ds.Record) -> bytes:
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    js = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    script_hash = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    encoded = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    encoded = (
        encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    if re.search(r"</script", js, flags=re.I):
        raise ValueError("Unexpected inline closing tag")
    return (
        template.replace("{{SCRIPT_HASH}}", script_hash)
        .replace("{{SCRIPT}}", js)
        .replace("{{DATA}}", encoded)
        .encode()
    )


def generate(root: Path, digest: str, name: str) -> ds.Record:
    if name != "fields" and (
        Path(name).name != name or not name.startswith("preview-fields-")
    ):
        raise ValueError("Use fields or a fresh preview-fields-*")
    data = collect(root, digest)
    if name == "fields" and data["scope"] != "development":
        raise ValueError("Use a preview for the pilot")
    page = document(data)
    cases = ds.rows(data["cases"])
    routes = [ds.obj(v) for g in cases for v in ds.obj(g["methods"]).values()]
    report: ds.Record = {
        **{
            k: data[k]
            for k in (
                "scope",
                "freeze_sha256",
                "observations_sha256",
                "summary_sha256",
                "groups",
            )
        },
        "selection": "First in each planned stratum plus the largest measured neural and hybrid errors in each population. Ties use frozen order.",
        "representation": "P1 nodal values on the verified 32 by 32 triangular grid or P0 physical averages on 512 cells. Little-endian binary64.",
        "selected": [
            {"group": g["group_id"], "reasons": g["selection"]} for g in cases
        ],
        "units": [v["unit"] for v in routes],
        "missing_fields": [v["unit"] for v in routes if not v["frames"]],
        "frames": sum(len(ds.items(v["frames"])) for v in routes),
        "events": len(ds.items(data["events"])),
        "software": {
            p.name: sha(p)
            for p in (
                Path(__file__).with_suffix(ext) for ext in (".html", ".py", ".js")
            )
        },
        "page_sha256": ds.digest(page),
        "bytes": len(page),
    }
    directory = root / name
    directory.mkdir(mode=0o700)
    with (directory / "index.html").open("xb") as file:
        file.write(page)
    ds.write_json(directory / "manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--output", default="fields")
    args = parser.parse_args()
    result = generate(private_root(args.study), args.digest, args.output)
    print(
        "Selected",
        len(ds.items(result["selected"])),
        "groups,",
        result["frames"],
        "frames,",
        result["events"],
        "forced events. SHA256",
        result["page_sha256"],
    )
