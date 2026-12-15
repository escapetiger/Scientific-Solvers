"""Descriptive follow-up on paired actions, warm positions and cost sensitivity."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from scientific_solvers import dataset as ds
from scientific_solvers.strategy import METHODS
from study.evaluate import observations
from study.protocol import private_root, sha
from study.sandbox import read

OUTPUT = Path("research/rehearsal")
type Rows = list[ds.Record]


def positions(rows: Rows) -> list[ds.Record]:
    """Describe each recorded warm position without treating it as another case."""
    out: Rows = []
    for label in ("warm-1", "warm-2", "warm-3"):
        samples = [ds.obj(ds.obj(item["repeats"])[label]) for item in rows]
        ms = [1000 * ds.number(s["seconds"]) for s in samples if s["returned"] is True]
        out.append(
            {"repeat": label, "n": len(ms), "median_ms": median(ms) if ms else None}
        )
    return out


def describe(block: dict[str, Rows]) -> ds.Record:
    """Compare method outcomes at the same physical inputs. Keep missing results."""
    original = block["classical"]
    keys = [row["group"] for row in original]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or set(block) != set(METHODS)
        or any([r["group"] for r in rows] != keys for rows in block.values())
    ):
        raise ValueError("Invalid pairing of primary routes")
    learned, hybrid = block["neural"], block["hybrid"]
    misses = [i for i, r in enumerate(learned) if r["validation"] == "FAIL"]
    paired_delta = [
        abs(ds.number(h["error"]) - ds.number(c["error"]))
        for h, c in zip(hybrid, original, strict=True)
        if h["error"] is not None and c["error"] is not None
    ]
    accepted = [hybrid[i] for i in misses if hybrid[i]["direct"]]
    return {
        "groups": len(keys),
        "neural_misses": len(misses),
        "on_neural_misses": {
            "hybrid_passes": sum(hybrid[i]["validation"] == "PASS" for i in misses),
            "direct": len(accepted),
            "corrected": sum(hybrid[i]["corrected"] is True for i in misses),
            "fallback": sum(hybrid[i]["fallback"] is True for i in misses),
            "direct_with_changed_fields": sum(
                hybrid[i]["direct"] is True
                and hybrid[i]["field_sha256"] is not None
                and hybrid[i]["field_sha256"] != learned[i]["field_sha256"]
                for i in misses
            ),
        },
        "hybrid_vs_classical": {
            "measured_pairs": len(paired_delta),
            "max_absolute_error_difference": max(paired_delta, default=None),
        },
        "warm_by_position": {m: positions(rows) for m, rows in block.items()},
    }


def sensitivity(
    classical: ds.Record, hybrid: ds.Record, effect: ds.Record
) -> ds.Record | None:
    """Illustrate sensitivity to the saving alone. Keep the one-time costs fixed."""
    if hybrid.get("both_meet_all") is not True or hybrid.get("crossing") is None:
        return None
    premium = ds.number(hybrid["first_total_seconds"]) - ds.number(
        classical["first_total_seconds"]
    )
    delta = ds.number(effect["value"])
    if not math.isclose(
        -delta, ds.number(hybrid["savings_per_query"]), rel_tol=1e-10, abs_tol=1e-15
    ):
        raise ValueError("Unmatched timing contrast")

    def first(shift: float) -> int | None:
        if shift >= 0:
            return None
        return 1 + max(0, math.ceil(premium / -shift))

    if first(delta) != hybrid["crossing"]:
        raise ValueError("Unmatched projected crossover")
    return {
        "first_query_premium_seconds": premium,
        "observed_saving_seconds": -delta,
        "crossing": hybrid["crossing"],
        "scenarios": [
            {"saving_seconds": -ds.number(v), "crossing": first(ds.number(v))}
            for v in ds.items(effect["interval"])
        ],
    }


def detail(root: Path, digest: str) -> ds.Record:
    index = read(OUTPUT / "results/index.json")
    folder = root / "assessment"
    report = read(folder / "summary.json")
    if (
        digest != sha(OUTPUT / "freeze.json")
        or index["freeze_sha256"] != digest
        or index["summary_sha256"] != sha(folder / "summary.json")
        or index["observations_sha256"] != sha(folder / "observations.jsonl")
        or report["scope"] != "independent development rehearsal"
    ):
        raise ValueError("Use the original closed development assessment")
    grouped: dict[tuple[str, str], dict[str, Rows]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in observations(root, digest, folder):
        method = ds.text(row["method"])
        if row["intervention"] is None and method in METHODS:
            grouped[ds.text(row["family"]), ds.text(row["profile"])][method].append(row)
    costs = {
        (r["family"], r["profile"], r["method"]): ds.obj(r["lifecycle"])
        for r in ds.rows(report["cells"])
    }
    effects = {
        (r["family"], r["profile"]): ds.obj(r["warm_mean_seconds"])
        for r in ds.rows(report["contrasts"])
        if r["left"] == "hybrid" and r["right"] == "classical"
    }
    result = {}
    for (f, p), block in grouped.items():
        cell = describe(block)
        cell["hybrid_sensitivity"] = sensitivity(
            costs[f, p, "classical"], costs[f, p, "hybrid"], effects[f, p]
        )
        result[f + "/" + p] = cell
    if len(result) != 12 or any(row["groups"] != 64 for row in result.values()):
        raise ValueError("Incomplete follow-up")
    return {
        "scope": "Exploratory follow-up after the primary analysis. No effect on the frozen estimates or policy.",
        "freeze_sha256": digest,
        "script_sha256": sha(Path(__file__)),
        "summary_sha256": index["summary_sha256"],
        "observations_sha256": index["observations_sha256"],
        "populations": result,
        "interpretation": "Warm positions are descriptive. Cost scenarios insert the two paired mean time difference interval endpoints at fixed one-time premium. They give no joint uncertainty interval for a crossover.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    base = private_root(args.study)
    result_record = detail(base, args.digest)
    dst = OUTPUT / "diagnostics.json"
    if not args.check:
        ds.write_json(dst, result_record)
    if read(dst) != result_record:
        raise ValueError("Follow-up differs from recorded values")
    print(sha(dst), len(ds.obj(result_record["populations"])), "populations")
