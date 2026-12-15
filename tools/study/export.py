"""Export audited development summaries and keep an exact input-to-output manifest."""

import argparse
import csv
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from scientific_solvers import dataset as ds
from study.evaluate import observations
from study.protocol import private_root, sha
from study.sandbox import read
from study.statistics import summarize

ID_KEYS = ("family", "profile", "method")


def select(row: ds.Record, *names: str) -> ds.Record:
    return {k: row[k] for k in names}


def flatten(row: ds.Record, prefix: str = "") -> ds.Record:
    """Scalar columns with explicit interval endpoints and empty missing values."""
    out: ds.Record = {}
    for name, value in row.items():
        key = prefix + name
        if key in out:
            raise ValueError("Duplicate column")
        if isinstance(value, dict):
            sub = flatten(ds.obj(value), key + "_")
            if set(sub) & set(out):
                raise ValueError("Duplicate column")
            out.update(sub)
        elif name in ("interval", "wilson"):
            lower, upper = ds.items(value) if value is not None else (None, None)
            out[key + "_low"], out[key + "_high"] = lower, upper
        elif isinstance(value, list):
            out[key] = " | ".join(ds.text(s) for s in value)
        else:
            out[key] = value
    return out


def _csv(path: Path, rows: list[ds.Record]) -> None:
    if not rows:
        raise ValueError("Empty table requires a declared schema")
    records = [flatten(r) for r in rows]
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def tables(report: ds.Record, measured: list[ds.Record]) -> dict[str, list[ds.Record]]:
    """One row per cell, per interval, per effect or per checkpoint as appropriate."""
    output: dict[str, list[ds.Record]] = defaultdict(list)
    records: dict[tuple[object, ...], list[ds.Record]] = defaultdict(list)
    for r in measured:
        if r["intervention"] is None:
            records[tuple(r[k] for k in ID_KEYS)].append(r)
    for cell in ds.rows(report["cells"]):
        keys = select(cell, *ID_KEYS)
        cases = records[tuple(keys.values())]
        limit = 0.05 if keys["profile"] == "id" else 0.1
        if len(cases) != cell["n"] or any(row["limit"] != limit for row in cases):
            raise ValueError("Unexpected cell coverage")
        weighted_misses = sum(
            r["validation"] == "FAIL"
            and r["metrics"] is not None
            and ds.obj(r["metrics"])["weighted_ratio"] is not None
            and ds.number(ds.obj(r["metrics"])["weighted_ratio"]) <= limit
            for r in cases
        )
        output["quality"].append(
            {
                **keys,
                "limit": limit,
                **select(
                    cell,
                    "n",
                    "pass",
                    "misses",
                    "unverified",
                    "failed",
                    "worst",
                    "max_weighted_ratio",
                    "discrepancies",
                ),
                "weighted_would_mask_miss": weighted_misses,
                "measured": ds.obj(cell["error_mean"])["n"],
                **{
                    name: ds.obj(cell[name])["value"]
                    for name in ("error_mean", "error_median", "error_p95")
                },
                "primary_status": cell["execution"],
                "all_repeats": cell["repeated_execution"],
            }
        )
        output["policy"].append(
            {
                **keys,
                **select(
                    cell,
                    "n",
                    "direct",
                    "accepted",
                    "accepted_missing",
                    "false_per_query",
                    "false_per_accepted",
                    "false_per_direct",
                    "corrections",
                    "fallbacks",
                    "work",
                    "diagnostics",
                ),
            }
        )
        output["timing"].append(
            {
                **keys,
                **select(
                    cell,
                    "n",
                    "peak_bytes",
                    "first_use_seconds_mean",
                    "setup_seconds",
                    "serialization_mean_seconds",
                    "stage_mean_seconds",
                ),
                **{
                    name: ds.obj(cell[name])["value"]
                    for name in (
                        "warm_median_ms",
                        "warm_p95_ms",
                        "warm_mean_seconds",
                        "cold_median_ms",
                        "cold_p95_ms",
                        "first_use_median_ms",
                    )
                },
            }
        )
        for name, value in cell.items():
            if isinstance(value, dict) and "valid_draws" in value:
                output["estimates"].append({**keys, "metric": name, **ds.obj(value)})
        for frame in ds.rows(cell["checkpoints"]):
            output["checkpoints"].append({**keys, **frame})
        cost = ds.obj(cell["lifecycle"])
        output["cost"].append(
            {
                **keys,
                **{k: v for k, v in cost.items() if k != "costs"},
                **{
                    f"total_seconds_q{q}": v
                    for q, v in zip(
                        ds.items(report["query_counts"]),
                        ds.items(cost["costs"])
                        if cost["costs"] is not None
                        else [None] * len(ds.items(report["query_counts"])),
                        strict=True,
                    )
                },
            }
        )
        # Exploratory drift check in dispatch order, without changing primary results.
        if len(cases) == 64:
            for start in range(0, 64, 16):
                block = cases[start : start + 16]
                values = [
                    ds.number(r["warm_median"])
                    for r in block
                    if r["warm_median"] is not None
                ]
                output["timing-blocks"].append(
                    {
                        **keys,
                        "first_index": start,
                        "last_index": start + 15,
                        "measured": len(values),
                        "median_ms": 1000 * median(values) if values else None,
                        "min_unit": min(ds.integer(r["unit"]) for r in block),
                        "max_unit": max(ds.integer(r["unit"]) for r in block),
                    }
                )
    for pair in ds.rows(report["contrasts"]):
        identity = select(pair, "family", "profile", "left", "right")
        for metric, direction in ds.obj(pair["directions"]).items():
            output["effects"].append(
                {
                    **identity,
                    "metric": metric,
                    "direction": direction,
                    **ds.obj(pair[metric]),
                }
            )
    output["strata"] = ds.rows(report["subgroups"])
    output["stress"] = ds.rows(report["interventions"])
    return dict(output)


def verified(
    root: Path, digest: str, directory: Path
) -> tuple[ds.Record, list[ds.Record]]:
    """Rebuild the predeclared analysis before exporting any table or plot."""
    rows = observations(root, digest, directory)
    verification = read(directory / "independent.json")
    report = read(directory / "summary.json")
    pilot = read(root / "freeze.json")["scope"] == "pilot"
    if (
        verification["script_sha256"] != sha(Path(__file__).with_name("audit.py"))
        or verification["summary_sha256"] != sha(directory / "summary.json")
        or verification["grade_mismatches"] != 0
        or verification["freeze_sha256"] != digest
    ):
        raise ValueError("Missing or stale independent audit")
    rebuilt = summarize(rows, pilot=pilot)
    rebuilt.update(
        freeze_sha256=digest,
        assessment_sha256=sha(directory / "assessment.json"),
        observations_sha256=sha(directory / "observations.jsonl"),
    )
    if ds.encode(rebuilt) != ds.encode(report):
        raise ValueError("Summary cannot be reconstructed")
    return report, rows


def _output(root: Path, name: str) -> Path:
    if name == "results" and read(root / "freeze.json")["scope"] == "development":
        return Path("research/rehearsal/results")
    if name.startswith("preview-") and name == Path(name).name:
        return root / name
    raise ValueError("Use results for the main study or a fresh preview-*")


def export(root: Path, digest: str, directory: Path, destination: Path) -> ds.Record:
    import matplotlib

    from study.figures import figures

    report, rows = verified(root, digest, directory)
    output = tables(report, rows)
    destination.mkdir(mode=0o700)
    for name, data in output.items():
        _csv(destination / (name + ".csv"), data)
    for path in (
        root / "completed.json",
        directory / "assessment.json",
        directory / "independent.json",
    ):
        with (destination / path.name).open("xb") as stream:
            stream.write(path.read_bytes())
    figures(report, destination)
    effects = Counter(ds.text(r["direction"]) for r in output["effects"])
    result: ds.Record = {
        "scope": report["scope"],
        "freeze_sha256": digest,
        "summary_sha256": sha(directory / "summary.json"),
        "observations_sha256": report["observations_sha256"],
        "software": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            **{
                f: sha(Path(__file__).with_name(f))
                for f in ("export.py", "figures.py", "audit.py", "statistics.py")
            },
        },
        "rows": {k: len(v) for k, v in output.items()},
        "effect_directions": dict(effects),
        "stress_issues": sum(bool(i["issues"]) for i in output["stress"]),
        "flagged": report["flagged"],
        "files": {p.name: sha(p) for p in sorted(destination.iterdir())},
    }
    ds.write_json(destination / "index.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--input", default="assessment")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    if Path(args.input).name != args.input or args.input.startswith("."):
        parser.error("Use a child assessment directory")
    path = private_root(args.name)
    result = export(path, args.digest, path / args.input, _output(path, args.output))
    print(
        ds.encode(
            select(
                result, "scope", "rows", "effect_directions", "stress_issues", "flagged"
            )
        )
        .decode()
        .strip()
    )
