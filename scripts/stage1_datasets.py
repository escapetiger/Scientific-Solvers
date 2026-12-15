"""Bounded local Stage 1 generation. Keep all reference stores private."""

import argparse
import json
import resource
from collections import Counter
from pathlib import Path
from time import perf_counter

from runtime_isolation import check_isolation, query_inputs
from t004_reference_solvers import heat_case, poisson_case

from scientific_solvers import dataset as ds
from scientific_solvers.splits import COUNTS, PROTOCOL, proposed_groups
from scientific_solvers.transport_reference import projected_transport

PRODUCERS = {
    "poisson": "poisson-p1-n64-v1",
    "heat": "heat-p1-n32-be128-retry512-v1",
    "transport": "transport-analytic-translated-p0-n512-v2",
}

# Digests of the ordered physical groups checked against earlier development cases.
EXPECTED = {
    "poisson": "a2abf14a53a02f0ac3328188f21c0acc314c1dc631e630ba255d270fb611fcdb",
    "heat": "a24b12fc36c72d65dcd2cc95b489bfbe31e085f9b7d337bd3ae01d1f86adc244",
    "transport": "e52c75e8c3cb147cf12351019664dd78e73a3023ee86b54af12349ee1efbe0f1",
}


def solve(family, p, retry):
    if family == "poisson":
        return poisson_case(p, n=64)
    if family == "heat":
        return heat_case(p, n=32, steps=512 if retry else 128)
    if family == "transport":
        return projected_transport(p)
    raise ValueError("Unknown reference family")


def check_pilot(root, groups):
    """Re-estimate at 60 batches, a 25% contingency and one local replica."""
    data = ds.decode((root / "complete.json").read_bytes())
    if (
        data["scope"] != "pilot"
        or ds.decode((root / "producers.json").read_bytes()) != PRODUCERS
    ):
        raise ValueError("Incompatible pilot")
    if ds.decode((root / "groups.json").read_bytes()) != {
        k: v[:8] for k, v in groups.items()
    }:
        raise ValueError("Pilot membership changed")
    for family, rows in groups.items():
        train = data["families"][family]["roles"]["train"]
        raw = (root / family / "train/index.json").read_bytes()
        if (
            train["counts"] != {"QUALIFIED": 8}
            or ds.digest(raw) != train["index_sha256"]
            or ds.decode(raw)["groups"] != rows[:8]
        ):
            raise ValueError("Invalid pilot result")
    seconds = ds.number(data["wall_seconds"])
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if seconds <= 0 or seconds * 76 > 7100 or size * 151 > 4 * 1024**3:
        raise RuntimeError("Projected resource cap exceeded")
    return ds.digest(ds.encode(data))


def family_dataset(root, family, groups, pilot, deadline, write):
    folder = root / family
    folder.mkdir(mode=0o700)
    query_dir = folder / "queries"
    query_dir.mkdir(mode=0o700)
    write(query_dir / "inputs.json", query_inputs(groups))
    summaries = {}
    replayed = False
    for role in ("train",) if pilot else COUNTS:
        output = folder / role
        output.mkdir(mode=0o700)
        selected = [g for g in groups if g["role"] == role]
        counts = Counter()
        fields = []
        qualified = []
        for g in selected:
            p = ds.parameters(g)
            gid = g["group_id"]
            times = [] if family == "poisson" else ds.TIMES
            for retry in range(2 if family == "heat" else 1):
                started = perf_counter()
                if started > deadline:
                    raise TimeoutError("Generation budget exhausted")
                try:
                    report, candidate = solve(family, p, retry)
                    assessment = ds._assessment(report, family, role)
                    label = ds._quality(assessment, report["status"])
                    if label == "QUALIFIED":
                        field = ds._field(candidate, family, times, p["L"])
                except Exception as exc:
                    write(
                        output / f"{gid}-attempt-{retry + 1}.json",
                        {
                            "group_id": gid,
                            "attempt": retry + 1,
                            "disposition": "UNVERIFIED",
                            "error_type": type(exc).__name__,
                            "seconds": perf_counter() - started,
                        },
                    )
                    raise
                counts[label] += 1
                entry = {
                    "group_id": gid,
                    "producer": PRODUCERS[family],
                    "attempt": retry + 1,
                    "disposition": label,
                    "seconds": perf_counter() - started,
                    "assessment": assessment,
                    "execution": report,
                }
                write(output / f"{gid}-attempt-{retry + 1}.json", entry)
                if label == "QUALIFIED":
                    break
                if label != "ACCURACY_FAILED":
                    raise RuntimeError(f"Unusable reference in {family}/{role}")
            else:
                raise RuntimeError(f"Exhausted accuracy budget in {family}/{role}")
            raw = write(output / f"{gid}.json", field)
            artifact = ds._descriptor(
                {
                    "id": gid,
                    "uri": f"{gid}.json",
                    "format": "strict-json-v1",
                    "sha256": ds.digest(raw),
                    "bytes": len(raw),
                }
            )
            fields.append(artifact)
            if role == "train":
                qualified.append(
                    {
                        **g,
                        "canonical": True,
                        "qualified_attempt": gid,
                        "label_status": label,
                    }
                )
            if not replayed:
                again, second = solve(family, p, retry)
                if (
                    again["status"] != "SUCCESS"
                    or ds.digest(ds.encode(second)) != artifact["sha256"]
                ):
                    raise ValueError("Regenerated field mismatch")
                replayed = True
        if counts["QUALIFIED"] != len(selected) or len(fields) != len(selected):
            raise ValueError("Unreconciled role")
        if role == "train":
            catalog = {
                "instances": qualified,
                "attempts": [{"attempt_id": d["id"], "field": d} for d in fields],
            }
            norm = ds.fit_normalization(catalog, output, family)
            if norm["group_ids"] != sorted(g["group_id"] for g in selected):
                raise ValueError("Normalizer membership mismatch")
            write(output / "normalization.json", norm)
        index = {"protocol": PROTOCOL, "groups": selected, "fields": fields}
        write(output / "index.json", index)
        summaries[role] = {
            "counts": dict(counts),
            "index_sha256": ds.digest(ds.encode(index)),
        }
        if role == "train":
            summaries[role]["normalization_sha256"] = ds.digest(ds.encode(norm))
        print(family, role, dict(counts), flush=True)
    return summaries


def generate(root, pilot_root):
    if not __debug__:
        raise RuntimeError("Numerical checks require assertions")
    check_isolation()
    started = perf_counter()
    pilot = pilot_root is None
    groups = {family: proposed_groups(family) for family in ds.BENCHMARKS}
    pilot_digest = None if pilot else check_pilot(pilot_root, groups)
    total = 0

    def write(path, value):
        nonlocal total
        raw = ds.encode(value)
        total += len(raw)
        if total > 1900 * 1024**2 or perf_counter() - started > (
            110 if pilot else 7000
        ):
            raise RuntimeError("Generation or storage cap exceeded")
        with path.open("xb") as stream:
            stream.write(raw)
        return raw

    for family, rows in groups.items():
        if ds.digest(ds.encode(rows)) != EXPECTED[family]:
            raise ValueError("Unreviewed split design")
        if pilot:
            groups[family] = rows[:8]
    root.mkdir(mode=0o700)
    write(root / "groups.json", groups)
    write(root / "producers.json", PRODUCERS)
    sources = [
        Path(__file__),
        Path("scripts/runtime_isolation.py"),
        Path("scripts/t004_reference_solvers.py"),
        *(
            Path("src/scientific_solvers") / (name + ".py")
            for name in ("dataset", "splits", "transport_reference")
        ),
    ]
    source_hashes = {
        str(p.resolve().relative_to(Path.cwd())): ds.digest(p.read_bytes())
        for p in sources
    }
    write(root / "sources.json", source_hashes)
    summary = {}
    for family, rows in groups.items():
        begin = perf_counter()
        roles = family_dataset(
            root, family, rows, pilot, started + (110 if pilot else 7000), write
        )
        size = sum(p.stat().st_size for p in (root / family).rglob("*") if p.is_file())
        summary[family] = {
            "roles": roles,
            "seconds": perf_counter() - begin,
            "bytes": size,
        }
        print(family, len(rows), size, summary[family]["seconds"], flush=True)
    result = {
        "scope": "pilot" if pilot else "stage1",
        "pilot_sha256": pilot_digest,
        "sources_sha256": ds.digest(ds.encode(source_hashes)),
        "families": summary,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall_seconds": perf_counter() - started,
    }
    write(root / "complete.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--full-from",
        type=Path,
        help="Generate the full roster using a verified pilot directory",
    )
    args = parser.parse_args()
    generate(args.output, args.full_from)
