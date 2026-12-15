"""Generate the English development report from the audited tables and replay receipt."""

import argparse
import base64
import csv
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime
from math import fsum
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.development import PROFILES
from scientific_solvers.strategy import METHODS
from study.figures import NAMES, SHIFTS, VARIANTS
from study.protocol import private_root, sha, verify
from study.reconcile import reconcile
from study.sandbox import CONTRACTS, read

type Cells = dict[tuple[str, str, str], ds.Record]
type Contrasts = dict[tuple[str, str, str, str], ds.Record]
FAMILIES = ds.BENCHMARKS
OUTPUT = Path("research/rehearsal")
SOURCE = Path("tools/study/manuscript.md")
TEMPLATE = Path("tools/study/report.html")
RULE = "\n\n<!-- page -->\n\n"
SINGLE = {
    "classical": "Classical",
    "neural": "Neural",
    "corrected": "Corrected",
    "hybrid": "Hybrid",
}
ABBREV = {
    "id": "ID",
    "ood_parameter": "Param.",
    "ood_condition": "Cond.",
    "ood_geometry": "Geom.",
}


def _table(
    header: Sequence[str], rows: Iterable[Sequence[object]], left: int = 1
) -> str:
    def line(items: Sequence[object]) -> str:
        if len(items) != len(header) or any(
            "|" in str(x) or "\n" in str(x) for x in items
        ):
            raise ValueError("Malformed table row")
        return "| " + " | ".join(str(x) for x in items) + " |"

    return "\n".join(
        [
            line(header),
            line(["---" if j < left else "---:" for j in range(len(header))]),
            *(line(r) for r in rows),
        ]
    )


def _fmt(value: object, scale: float = 1, places: int = 2) -> str:
    return "—" if value is None else f"{scale * ds.number(value):,.{places}f}"


def _pct(value: object, places: int = 3) -> str:
    return _fmt(value, 100, places) + ("%" if value is not None else "")


def _sci(value: object) -> str:
    if value is None:
        return "—"
    return "0" if ds.number(value) == 0 else f"{ds.number(value):.2e}"


def _count(r: ds.Record, name: str = "pass") -> int:
    return ds.integer(ds.obj(r[name])["count"])


def _ratio(r: ds.Record, name: str = "pass") -> str:
    n = ds.integer(ds.obj(r[name])["denominator"])
    return f"{_count(r, name)}/{n}" if n else "—"


def _stat(r: ds.Record, name: str) -> object:
    return ds.obj(r[name])["value"]


def _ci(item: object) -> str:
    bounds = ds.obj(item)["interval"]
    if bounds is None:
        return "—"
    a, b = ds.items(bounds)
    return f"[{_fmt(a)}, {_fmt(b)}]"


def _all(c: ds.Record) -> bool:
    return _count(c) == c["n"]


def _by_method(cells: Cells, method: str) -> list[ds.Record]:
    return [c for (_, _, m), c in cells.items() if m == method]


def _populations(n: int) -> str:
    return f"{n} population" + ("" if n == 1 else "s")


def _overview(
    cells: Cells,
    profiles: list[str],
    head: ds.Record,
    closed: ds.Record,
    root: Path,
    data: Path,
) -> dict[str, str]:
    n = len(profiles) * len(FAMILIES)
    size = ds.integer(head["groups"])
    pilot = head["scope"] == "pilot"
    date = ds.text(closed["closed_utc"])[:10]
    summary = {}
    for m in METHODS:
        block = _by_method(cells, m)
        summary[m] = sum(_all(c) for c in block)
    count = sum(
        ds.number(_stat(cells[f, p, "hybrid"], "warm_median_ms"))
        < ds.number(_stat(cells[f, p, "classical"], "warm_median_ms"))
        for f in FAMILIES
        for p in profiles
    )
    hit = (
        "The hybrid met the proposed target on every scheduled case in "
        + str(summary["hybrid"])
        + " of "
        + str(n)
        + " populations."
    )
    primary = " ".join(
        [
            hit,
            f"The corresponding counts were {summary['classical']} for classical, {summary['neural']} for neural and {summary['corrected']} for global correction.",
            f"The hybrid had a lower median warm time than classical in {count} of {n} populations.",
        ]
    )
    crossings = {
        (f, p): ds.integer(life["crossing"])
        for (f, p, m), c in cells.items()
        if m == "hybrid"
        and (life := ds.obj(c["lifecycle"])).get("crossing") is not None
        and life.get("both_meet_all") is True
    }
    misses = sum(ds.integer(c["misses"]) for c in _by_method(cells, "neural"))
    direct = sum(_count(c, "direct") for c in _by_method(cells, "hybrid"))
    if len(crossings) == 1:
        (family, profile), q = next(iter(crossings.items()))
        amortized = f"Only {family.title()} {SHIFTS[profile]} combined full attainment with a projected cost advantage over classical, starting at query {q:,} in one process."
    else:
        amortized = f"At full observed attainment on both routes, {_populations(len(crossings))} had a projected hybrid cost crossover against classical."
    corrections = sum(ds.integer(c["corrections"]) for c in _by_method(cells, "hybrid"))
    narrative = (
        f"Of {size} hybrid queries, {direct} finished by direct acceptance and {corrections} used correction. "
        f"The standalone operator missed the limit on {misses} queries. "
        f"{amortized} Costs depend on the host and query mix."
    )
    headline = _table(
        ["Hybrid", *(SHIFTS[p] for p in profiles)],
        [
            [
                f.title(),
                *(
                    _ratio(cells[f, p, "hybrid"])
                    + " · "
                    + _pct(cells[f, p, "hybrid"]["worst"])
                    for p in profiles
                ),
            ]
            for f in FAMILIES
        ],
    )
    env = ds.obj(head["environment"])
    warm_count = size * 8 * 4
    attempts = ds.integer(head["attempts"])
    first = read(root / "units/000000/intent.json")["started_utc"]
    elapsed = (
        datetime.fromisoformat(ds.text(closed["closed_utc"]))
        - datetime.fromisoformat(ds.text(first))
    ).total_seconds()
    recorded = ds.integer(read(data / "independent.json")["recorded_times"])
    design = (
        f"On {size:,} physical groups the experiment scheduled {size * 4:,} primary route outputs and {size * 4:,} ablations, "
        f"with {warm_count:,} nominal executions and {attempts - warm_count} separate fault probes. "
        f"The {ds.integer(head['units']):,} assignments were serial, using one logical CPU, one real float64 rank and one thread. "
        f"Elapsed time including pauses was {_fmt(elapsed, 1 / 3600, 3)} hours. The driver accounted for {_fmt(closed['seconds_including_dispatch'], 1 / 3600, 3)} hours. "
        f"Returned query times covered {recorded:,} of {attempts:,} scheduled executions. "
        "A 30 s query limit, 180 s process limit and 2 GiB peak worker RSS check bounded the study."
    )
    return {
        "subtitle": (
            "**PILOT LAYOUT CHECK**"
            if pilot
            else "**English research report · independent development study**"
        )
        + f" · {date} UTC",
        "principal": primary,
        "headline": headline,
        "implications": narrative,
        "cover_identity": f"Scientific Solvers · {env['cpu_model']} · {size:,} independent queries · {attempts:,} executions scheduled",
        "run_design": design,
    }


def _training(resources: ds.Record) -> dict[str, str]:
    trials = ds.obj(read(CONTRACTS / "stage1-models.json")["trials"])
    sources = ds.obj(read(OUTPUT / "lifecycle-inputs.json")["families"])
    train = []
    calibration = []
    costs = []
    for f in FAMILIES:
        t = ds.obj(trials[f])
        errors = ds.obj(ds.obj(resources["maximum_reference_errors"])[f])
        train.append(
            [
                f.title(),
                _pct(max(map(ds.number, errors.values()))),
                t["step"],
                _pct(t["validation_score"]),
                t["seed"],
            ]
        )
        fit = read(CONTRACTS / (f + "-calibration.json"))
        raw = ds.obj(ds.obj(fit["methods"])["assembled"]) if f == "poisson" else fit
        rates = ds.obj(raw["calibration"]) if f == "poisson" else fit
        calibration.append(
            [
                f.title(),
                _fmt(raw["cutoff"], 1, 8),
                f"{rates['accepted']}/64",
                rates["false_accepts"],
            ]
        )
        record = ds.obj(sources[f])
        if (
            record["cutoff"] != raw["cutoff"]
            or record["model_sha256"] != t["model_sha256"]
        ):
            raise ValueError("Incompatible costs")
        times = [
            ds.number(record[key + "_seconds"])
            for key in ("dataset", "training", "calibration")
        ]
        costs.append([f.title(), *(_fmt(v) for v in times), _fmt(fsum(times))])
    return {
        "training": _table(
            ("Family", "Reference max", "Chosen step", "Validation mean", "Seed"), train
        ),
        "calibration": _table(
            ("Family", "Cutoff", "Within cutoff", "False accepts"), calibration
        ),
        "charges": _table(
            ("Family", "Generation s", "Training s", "Calibration s", "Hybrid total s"),
            costs,
        ),
    }


def _percentage_points(error: object) -> str:
    if error is None:
        return "—"
    value = ds.number(error) * 100
    if 0 < abs(value) < 1e-4:
        return _sci(value)
    return _fmt(value, 1, 4)


def _family(
    f: str, profiles: list[str], cells: Cells, contrasts: Contrasts, note: str | None
) -> str:
    rows = []
    subgroup = []
    for p in profiles:
        for m in METHODS:
            c = cells[f, p, m]
            rows.append(
                [
                    ABBREV[p],
                    SINGLE[m],
                    _ratio(c),
                    _pct(_stat(c, "error_median")),
                    _pct(_stat(c, "error_p95")),
                    _pct(c["worst"]),
                    _fmt(_stat(c, "warm_median_ms")),
                    _fmt(_stat(c, "warm_p95_ms")),
                    _fmt(_stat(c, "cold_median_ms"), 1, 1),
                ]
            )
        c = cells[f, p, "hybrid"]
        difference = contrasts[f, p, "hybrid", "classical"]
        subgroup.append(
            [
                SHIFTS[p],
                _ratio(c, "direct"),
                c["corrections"],
                c["fallbacks"],
                _percentage_points(_stat(difference, "error")),
                ds.obj(difference["directions"])["error"],
            ]
        )
    primary = _table(
        ("Shift", "Route", "Pass", "Median", "p95", "Worst", "Warm", "p95 ms", "Cold"),
        rows,
        left=2,
    )
    mechanisms = _table(
        ("Population", "Direct", "Corrections", "Fallbacks", "Δ error pp", "Direction"),
        subgroup,
    )
    text = {
        "poisson": "The contrast between operator and global correction isolates what a global solve recovers after prediction. The strip route also pays for overlap exchange, assembly and the residual test. More local work saved need not mean less elapsed time.",
        "heat": "The hybrid can project all 64 steps without an iterative solve when its diagnostics permit. A late transition to correction still propagates the committed prefix. Interpret the maximum over post-initial checkpoints alongside the energy checks.",
        "transport": "Even direct acceptance pays for a low-order update and an energy filter. Global correction also uses a learned flux remainder. A difference from upwind can reflect its higher-order flux as well as a learned contribution. The cold-correction ablation helps distinguish them.",
    }[f]
    adverse = max(profiles, key=lambda p: ds.number(cells[f, p, "neural"]["worst"]))
    cell = cells[f, adverse, "neural"]
    detail = (
        f"The largest neural error was {_pct(cell['worst'])} in {SHIFTS[adverse].lower() if adverse != 'id' else 'ID'} cases. "
        f"In that population the full hybrid reached {_pct(cells[f, adverse, 'hybrid']['worst'])} at worst. "
    )
    return "\n\n".join(
        [
            f"## {5 + FAMILIES.index(f)}. {f.title()} results",
            "Errors are percentages of the reference norm. Warm and cold columns give median milliseconds. The warm p95 uses the distribution of group medians. Pass decisions precede rounding.",
            primary,
            "### Policy workload and paired accuracy",
            mechanisms,
            "Δ error is the mean within-group hybrid error minus classical error in percentage points. Direction uses the paired interval. A small directional difference can have little practical consequence.",
            detail + (note or text),
        ]
    )


def _direction(c: ds.Record, metric: str) -> str:
    return ds.text(ds.obj(c["directions"])[metric])


def _non_null(cells: Iterable[ds.Record], stat: str) -> list[float]:
    return [ds.number(r[stat]) for r in cells if r.get(stat) is not None]


def _diagnostic(cells: Cells, family: str, key: str) -> str:
    values = []
    for (f, _, m), c in cells.items():
        diag = ds.obj(c["diagnostics"])
        if f == family and m == "hybrid" and key in diag:
            values.extend(_non_null([ds.obj(diag[key])], "max"))
    return _sci(max(values, default=None))


def _transients(cells: Cells, report: ds.Record, data: Path) -> dict[str, str]:
    with (data / "quality.csv").open(newline="", encoding="utf-8") as file:
        rows = [
            r
            for r in csv.DictReader(file)
            if r["family"] != "poisson" and r["method"] in METHODS
        ]
    masked = Counter(
        {
            m: sum(int(r["weighted_would_mask_miss"]) for r in rows if r["method"] == m)
            for m in METHODS
        }
    )
    lines = f"Across the four primary routes, replacing the worst positive time with the weighted ratio would hide {masked.total()} transient misses, including {masked['neural']} neural and {masked['hybrid']} hybrid outcomes. "
    if ("heat", "ood_condition", "hybrid") in cells:
        shifted = cells["heat", "ood_condition", "hybrid"]
        fluct = [
            ds.obj(r["fluctuation_relative"])
            for r in ds.rows(shifted["checkpoints"])
            if r["time"] != 0
        ]
        worst = max(_non_null(fluct, "max"), default=None)
        lines += f"For shifted heat traces the worst hybrid error changes from {_pct(shifted['worst'])} to {_pct(worst)} when measured against the fluctuation."
    grouped = {
        (
            ds.text(r["family"]),
            ds.text(r["profile"]),
            ds.text(r["stratum"]),
            ds.text(r["method"]),
        ): r
        for r in ds.rows(report["subgroups"])
    }
    result = []
    for (f, p, s, m), hybrid in grouped.items():
        if m != "hybrid":
            continue
        neural = grouped[f, p, s, "neural"]
        result.append(
            [
                f.title(),
                SHIFTS[p],
                s,
                _ratio(neural),
                _pct(neural["worst"]),
                _ratio(hybrid),
                _pct(hybrid["worst"]),
            ]
        )
    return {
        "trajectory_findings": lines.strip(),
        "strata": _table(
            ("Family", "Population", "Stratum", "Neural", "Worst", "Hybrid", "Worst"),
            result,
            left=3,
        ),
    }


def _effects(cells: Cells, contrasts: Contrasts, index: ds.Record) -> dict[str, str]:
    variants = []
    for variant, label in VARIANTS.items():
        block = [
            r for (_, _, m, v), r in contrasts.items() if m == variant and v == "hybrid"
        ]
        primary = _by_method(cells, variant)
        short = [
            sum(_direction(c, k) == direction for c in block)
            for k, direction in (
                ("warm_median_ms", "lower"),
                ("warm_median_ms", "higher"),
                ("error", "lower"),
                ("error", "higher"),
                ("subsolves", "lower"),
            )
        ]
        variants.append(
            [
                label,
                *short,
                sum(ds.integer(r["misses"]) for r in primary),
                sum(ds.integer(r["unverified"]) for r in primary),
                sum(ds.integer(r["fallbacks"]) for r in primary),
            ]
        )
    table = _table(
        (
            "Variant",
            "Faster",
            "Slower",
            "E ↓",
            "E ↑",
            "Solves ↓",
            "Misses",
            "Unknown",
            "Fallbacks",
        ),
        variants,
    )
    counts = ds.obj(index["effect_directions"])
    low, high, inc, ins = (
        ds.integer(counts.get(k, 0))
        for k in ("lower", "higher", "inconclusive", "insufficient")
    )
    findings = f"Counts through Solves ↓ give populations with directional paired effects for warm time, error E or subsolves. Misses and fallbacks count individual queries. Across all {low + high + inc + ins:,} contrasts in `effects.csv`, {low} were lower, {high} higher, {inc} inconclusive and {ins} insufficient."
    gaps = []
    for (f, p, m), row in cells.items():
        if m in VARIANTS and row["unverified"]:
            measured = ds.obj(row["error_mean"])["n"]
            gaps.append(
                f"{f.title()} {SHIFTS[p]} with {VARIANTS[m].lower()} ({measured}/{row['n']})"
            )
    if gaps:
        findings += (
            " Missing errors occurred in "
            + " and ".join(gaps)
            + ". Both retain full pass denominators and have no cost projection."
        )
    return {"ablation_findings": table + "\n\n" + findings}


def _upper_bound(row: ds.Record) -> str:
    bounds = ds.obj(row["false_per_direct"])["wilson"]
    return "—" if bounds is None else _pct(ds.items(bounds)[1], 1)


def _reliability(
    cells: Cells, profiles: list[str], report: ds.Record
) -> dict[str, str]:
    table = []
    for f in FAMILIES:
        for p in profiles:
            row = cells[f, p, "hybrid"]
            table.append(
                [
                    f.title(),
                    SHIFTS[p],
                    _ratio(row, "direct"),
                    _ratio(row, "false_per_direct"),
                    _upper_bound(row),
                    _ratio(row, "false_per_accepted"),
                    row["accepted_missing"],
                    _fmt(ds.obj(row["work"])["subsolves"], 1, 1),
                ]
            )
    policies = _table(
        (
            "Family",
            "Population",
            "Direct",
            "False / D",
            "Upper",
            "False / A",
            "Missing",
            "Solves",
        ),
        table,
        left=2,
    )
    definitions = "D includes direct outputs. Upper gives the Wilson upper limit for their false fraction. A includes all accepted outputs. Missing counts unverified acceptances. Solves gives the mean number of subdomain solves per query."
    events = ds.rows(report["interventions"])

    def event(key: str, method: str = "hybrid") -> str:
        trials = [
            r for r in events if r["method"] == method and r["intervention"] == key
        ]
        return f"{sum(not r['issues'] for r in trials)}/{len(trials)}"

    stress = _table(
        ("Reject", "Recover", "Exhaust", "Timeout", "Cancel", "Recovery off"),
        [
            [event(k) for k in ["reject", "recover", "exhaust", "timeout", "cancel"]]
            + [event("recover", "no_fallback")]
        ],
    )
    statuses = Counter(r["execution"] for r in events)
    invariant = (
        f"On nominal hybrid queries the maximum Poisson overlap mismatch was {_diagnostic(cells, 'poisson', 'proposal_jump')} and the heat balance defect {_diagnostic(cells, 'heat', 'max_balance')}. "
        f"Transport maxima were {_diagnostic(cells, 'transport', 'max_mass_drift')} for mass drift, {_diagnostic(cells, 'transport', 'max_block_imbalance')} for block imbalance and {_diagnostic(cells, 'transport', 'max_energy_growth')} for energy growth. "
        "Diagnostics describe internal consistency. Independent fields determine accuracy."
    )
    return {
        "reliability": policies + "\n\n" + definitions,
        "stress": stress
        + f"\n\nEntries count matches to expected behavior. There were {statuses['SUCCESS']} successful returns, {statuses['FAILED']} failures, {statuses['TIMED_OUT']} timeouts and {statuses['CANCELLED']} cancellations. Only the successful returns had verifiable fields. See `stress.csv`.",
        "invariants": invariant,
    }


def _cross(cell: ds.Record) -> str:
    life = ds.obj(cell["lifecycle"])
    value = life.get("crossing")
    if value is None:
        return "—"
    return f"{ds.integer(value):,}" + ("" if life["both_meet_all"] else "∗")


def _times(cells: Cells, profiles: list[str], contrasts: Contrasts) -> dict[str, str]:
    table = []
    directions: Counter[str] = Counter()
    counts = []
    stages: Counter[str] = Counter()
    for f in FAMILIES:
        for p in profiles:
            cell = cells[f, p, "hybrid"]
            diff = contrasts[f, p, "hybrid", "classical"]
            directions[_direction(diff, "warm_median_ms")] += 1
            timing = ds.obj(cell["stage_mean_seconds"])
            stage = max(timing, key=lambda k: ds.number(timing[k]), default="—")
            stages[stage] += 1
            key = stage.replace("proposal_and_exchange", "proposal + join").replace(
                "_", " "
            )
            table.append(
                [
                    f.title(),
                    SHIFTS[p],
                    _fmt(_stat(diff, "warm_median_ms")),
                    _ci(diff["warm_median_ms"]),
                    _fmt(_stat(cell, "first_use_median_ms"), 1, 1),
                    key,
                    _fmt(timing.get(stage), 1000),
                ]
            )
            counts.append(
                [
                    f.title(),
                    SHIFTS[p],
                    *(
                        _cross(cells[f, p, m])
                        for m in ("neural", "corrected", "hybrid")
                    ),
                ]
            )
    num = max(stages.values())
    most_frequent = [
        stage.replace("_", " ") for stage, count in stages.items() if count == num
    ]
    leaders = " and ".join(most_frequent)
    each = " each" if len(most_frequent) > 1 else ""
    description = (
        f"Paired intervals favoured hybrid in {_populations(directions['lower'])} and classical in {directions['higher']}. "
        + (
            f"They included zero in {directions['inconclusive']} and had insufficient evidence in {directions['insufficient']}. "
            if directions["inconclusive"] or directions["insufficient"]
            else ""
        )
        + f"The largest stage by mean time was most often {leaders} ({_populations(num)}{each})."
    )
    return {
        "time_table": _table(
            (
                "Family",
                "Population",
                "Paired Δ",
                "95% interval",
                "First use",
                "Hybrid stage",
                "Mean",
            ),
            table,
            left=2,
        ),
        "timing_findings": description,
        "crossings": _table(
            ("Family", "Population", "Neural", "Corrected", "Hybrid"), counts, left=2
        ),
    }


def _recommend(cells: Cells, profiles: list[str]) -> str:
    eligible: Counter[str] = Counter()
    for f in FAMILIES:
        for p in profiles:
            candidates = {
                m: ds.number(t)
                for m in METHODS
                if _all(cells[f, p, m])
                and (t := _stat(cells[f, p, m], "warm_median_ms")) is not None
            }
            eligible[
                min(candidates, key=lambda k: candidates[k]) if candidates else "none"
            ] += 1
    counts = ", ".join(f"{NAMES[m].lower()} {eligible[m]}" for m in METHODS)
    return (
        f"Among routes that passed every case, the first-place counts for median warm time were {counts}. "
        + (
            f"No route qualified in {_populations(eligible['none'])}. "
            if eligible["none"]
            else "Each population had at least one qualifying route. "
        )
        + "These ranks describe the observed sample. They cannot select an algorithm for a new query without further validation.\n\n"
        "Start with classical when inputs vary or the model cannot be trusted. Test the fast standalone operator on narrowly defined workloads such as the heat family here. The hybrid provides a record of acceptance and recovery, at a measurable cost. For shifted transport, compare its accuracy against an inexpensive higher-order flux before attributing the gain over upwind to learning. Recheck both quality and cost on the deployment hardware."
    )


def _audit(head: ds.Record, report: ds.Record, data: Path) -> str:
    tests = read(data / "independent.json")
    status = read(data / "assessment.json")
    comparisons = ds.obj(tests["maximum_differences"])
    failures = sum(ds.integer(c["misses"]) for c in ds.rows(report["cells"]))
    grades = ds.obj(status["primary"])
    if failures != grades["nominal_FAIL"]:
        raise ValueError("Check nominal failures")
    unknown = sum(ds.integer(c["unverified"]) for c in ds.rows(report["cells"]))
    env = ds.obj(head["environment"])
    return (
        f"The audit checked {ds.integer(tests['primary_fields_checked']):,} primary fields and {tests['cells_checked']} nominal cells. "
        f"The largest primary error difference was {_sci(comparisons.get('primary'))}, with {tests['grade_mismatches']} changed decisions. "
        f"Repeat checks flagged {len(ds.items(report['flagged']))} units. Across eight methods, {ds.integer(grades['nominal_PASS']):,} nominal queries passed, {failures} exceeded the accuracy limit and {unknown} remained unverified. "
        f"Peak worker memory was {_fmt(status['peak_bytes'], 1 / 2**20, 1)} MiB. The host exposed {_fmt(env['visible_bytes'], 1 / 2**30, 2)} GiB, below the proposed 16 GiB."
    )


def _statistics(data: Path, replay: Path | None) -> str:
    if replay is None:
        return (
            "The third check compares independently computed paired effects and costs."
        )
    repeated = read(OUTPUT / "crosscheck.json")
    cells = read(replay / "reconciliation.json")
    if repeated["export_sha256"] != sha(data / "index.json") or repeated[
        "script_sha256"
    ] != sha(Path(__file__).with_name("crosscheck.py")):
        raise ValueError("Check the independent statistics record")
    return (
        f"The third check recomputed {ds.integer(repeated['estimates']):,} estimates and {ds.integer(repeated['paired_metrics']):,} contrasts with separate sampling and order-statistic code. "
        f"The largest difference across metrics was {_sci(repeated['largest_absolute_difference_across_metrics'])}. "
        f"Of {repeated['cost_cells']} cost cells, {len(ds.items(repeated['suppressed']))} had incomplete timings and no projection. "
        f"Rebuilding the error summaries from the wheel replay below changed a statistic by at most {_sci(cells['maximum_aggregate_difference'])}."
    )


def _reproduction(info: ds.Record) -> str:
    data = ds.obj(info["matrix"])
    examples = ds.rows(info["examples"])
    refs = ds.rows(info["references"])
    demo = ds.obj(info["demo"])
    runtime = ds.obj(ds.obj(info["environment"])["runtime"])
    missing = ds.rows(data["skipped"])
    gap = (
        (
            "Two worker interruptions left eight scheduled attempts without results. The replay skipped units "
            + " and ".join(str(r["unit"]) for r in missing)
            + ". "
        )
        if missing
        else ""
    )
    return (
        f"Using the existing separate CPU environment on this host with Python {runtime['python']}, DOLFINx {runtime['dolfinx']} and PyTorch {runtime['torch']}, the rebuilt package ran {len(examples)} public examples and {demo['attempts']} demonstration requests, including {demo['exhausted']} forced exhaustions. "
        f"Regeneration checked {sum(ds.integer(r['count']) for r in refs)} development fields and reloaded all three selected checkpoints. "
        f"The replay compared {ds.integer(data['nominal']):,} nominal queries and {data['interventions']} interventions. "
        f"{gap}"
        f"Of {ds.integer(data['fields']):,} available fields, {ds.integer(data['byte_identical_fields']):,} were byte-identical. "
        f"Maximum discrepancies were {_sci(data['max_field_difference'])} per field value and {_sci(data['max_scalar_difference'])} in error, with {len(ds.items(data['issues']))} unresolved comparisons."
    )


def _check_data(
    root: Path, digest: str, folder: Path, data: Path, resources: Path
) -> tuple[ds.Record, ds.Record, ds.Record, ds.Record, ds.Record]:
    head, _, _ = verify(root, digest, host_required=False)
    closed = read(root / "completed.json")
    report = read(folder / "summary.json")
    index = read(data / "index.json")
    assessment = read(folder / "assessment.json")
    audit = read(folder / "independent.json")
    inputs = read(resources / "summary.json")
    if (
        any(
            d["freeze_sha256"] != digest
            for d in (closed, index, report, assessment, audit)
        )
        or report["scope"] != index["scope"]
        or (report["scope"] == "pilot") != (head["scope"] == "pilot")
        or closed["head_sha256"] != audit["head_sha256"]
        or closed["head_sha256"] != assessment["head_sha256"]
        or closed["units"] != head["units"]
        or head["attempts"] != assessment["attempts"]
        or audit["grade_mismatches"] != 0
        or audit["script_sha256"] != sha(Path(__file__).with_name("audit.py"))
        or sha(folder / "summary.json") != index["summary_sha256"]
        or audit["summary_sha256"] != index["summary_sha256"]
        or sha(folder / "observations.jsonl") != report["observations_sha256"]
        or assessment["observations_sha256"] != report["observations_sha256"]
        or index["observations_sha256"] != report["observations_sha256"]
        or sha(folder / "assessment.json") != report["assessment_sha256"]
        or sha(root / "completed.json") != assessment["completed_sha256"]
        or inputs["file_list_sha256"] != sha(resources / "files.json")
        or inputs["policy_sha256"] != head["policy_sha256"]
        or inputs["models"] != head["models"]
        or inputs["final_label_reads"] != 0
        or inputs["fields"] != 672
        or inputs["denied_roles"] != 12
    ):
        raise ValueError("Unmatched study evidence")
    entries = ds.obj(index["files"])
    for p in (
        root / "completed.json",
        folder / "assessment.json",
        folder / "independent.json",
    ):
        if sha(p) != entries[p.name]:
            raise ValueError("Unmatched exported record")
    if (
        set(entries) != {p.name for p in data.iterdir() if p.name != "index.json"}
        or any(sha(data / name) != value for name, value in entries.items())
        or any(
            ds.obj(index["software"])[k] != sha(Path(__file__).with_name(k))
            for k in ("export.py", "figures.py", "audit.py", "statistics.py")
        )
    ):
        raise ValueError("Study export has changed")
    return head, closed, report, index, inputs


def _check_replay(
    path: Path, head: ds.Record, index: ds.Record, inputs: ds.Record
) -> ds.Record:
    record = read(path / "replay.json")
    matrix = ds.obj(record["matrix"])
    refs = ds.rows(record["references"])
    if (
        record["full"] is not True
        or record["section"] != "all"
        or record["official_labels"] is not False
        or record["client_witness"] is not None
        or record["scope"] != "development"
        or record["freeze_sha256"] != index["freeze_sha256"]
        or matrix["mode"] != "all"
        or matrix["source_sha256"] != head["source_sha256"]
        or matrix["summary_sha256"] != index["summary_sha256"]
        or matrix["differences_sha256"] != sha(path / "differences.jsonl")
        or matrix["accounted"] != head["units"]
        or ds.integer(matrix["nominal"])
        + sum(r["intervention"] is None for r in ds.rows(matrix["skipped"]))
        != ds.integer(head["groups"]) * 8
        or ds.integer(matrix["nominal"])
        + ds.integer(matrix["interventions"])
        + len(ds.rows(matrix["skipped"]))
        != head["units"]
        or ds.obj(record["resources"])["file_list_sha256"] != inputs["file_list_sha256"]
        or {r["family"]: r["selected_sha256"] for r in refs} != inputs["models"]
        or len(refs) != 3
        or any(r["count"] != 224 for r in refs)
        or len(ds.rows(record["examples"])) != 12
        or ds.obj(record["demo"])["attempts"] != 24
        or any(
            ds.encode(record[key]) != (path / (key + ".json")).read_bytes()
            for key in ("tests", "examples", "demo", "references", "matrix")
        )
        or any(
            Path(name).name != name or sha(Path(__file__).with_name(name)) != value
            for name, value in ds.obj(record["scripts"]).items()
        )
    ):
        raise ValueError("Incompatible replay evidence")
    return record


def _identities(digest: str, index: ds.Record, data: Path) -> str:
    items = [
        ("Design", digest),
        ("Summary", ds.text(index["summary_sha256"])),
        ("Export", sha(data / "index.json")),
    ]
    return "SHA256 digests in full\n\n" + "\n".join(
        f"- {k} \u2009 `{v}`" for k, v in items
    )


def _follow_up(
    index: ds.Record, report: ds.Record, cells: Cells, contrasts: Contrasts
) -> dict[str, str]:
    """Describe the archived run without changing the preregistered estimates."""
    details = read(OUTPUT / "diagnostics.json")
    if any(
        details[key] != index[key]
        for key in ("freeze_sha256", "summary_sha256", "observations_sha256")
    ) or details["script_sha256"] != sha(Path(__file__).with_name("supplement.py")):
        raise ValueError("Unmatched follow-up")
    populations = ds.obj(details["populations"])
    if len(populations) != 12:
        raise ValueError("Incomplete diagnostic populations")

    def get(family: str, profile: str, key: str) -> ds.Record:
        item = ds.obj(populations[family + "/" + profile])
        if (
            item["groups"] != cells[family, profile, "hybrid"]["n"]
            or item["neural_misses"] != cells[family, profile, "neural"]["misses"]
        ):
            raise ValueError("Mismatched population")
        return ds.obj(item[key])

    def largest(family: str) -> str:
        value = max(
            ds.number(
                get(family, p, "hybrid_vs_classical")["max_absolute_error_difference"]
            )
            for p in PROFILES
            if p != "id"
        )
        return _sci(value)

    strata = {
        row["stratum"]: _ratio(row)
        for row in ds.rows(report["subgroups"])
        if row["family"] == "poisson"
        and row["method"] == "neural"
        and row["profile"] == "ood_parameter"
    }
    compared = get("transport", "id", "on_neural_misses")
    # Retain narrative conclusions only while the data still support them.
    misses = [ds.obj(ds.obj(r)["on_neural_misses"]) for r in populations.values()]
    if (
        compared["direct"] != compared["direct_with_changed_fields"]
        or sum(ds.integer(r["direct"]) for r in misses) != compared["direct"]
        or any(
            ds.obj(ds.obj(r)["on_neural_misses"])["hybrid_passes"]
            != ds.obj(r)["neural_misses"]
            for r in populations.values()
        )
        or not all(
            _all(cells["heat", p, "neural"])
            and all(
                ds.number(_stat(cells["heat", p, "neural"], "warm_median_ms"))
                < ds.number(_stat(cells["heat", p, other], "warm_median_ms"))
                for other in METHODS
                if other != "neural"
            )
            for p in PROFILES
        )
        or not all(
            _direction(contrasts[f, p, "cold_correction", "hybrid"], k) == d
            for f, k, d in [
                ("poisson", "subsolves", "higher"),
                ("poisson", "warm_median_ms", "lower"),
                ("transport", "error", "lower"),
                ("transport", "warm_median_ms", "lower"),
            ]
            for p in PROFILES
            if p != "id"
        )
    ):
        raise ValueError("Check empirical interpretation against current evidence")
    positions = ds.rows(get("poisson", "id", "warm_by_position")["hybrid"])
    times = ", ".join(_fmt(r["median_ms"]) for r in positions)
    life = get("heat", "id", "hybrid_sensitivity")
    early, late = ds.rows(life["scenarios"])
    cold = [
        contrasts["poisson", p, "cold_correction", "hybrid"]
        for p in PROFILES
        if p != "id"
    ]
    extra = _non_null([ds.obj(r["subsolves"]) for r in cold], "value")
    gains = [-ds.number(_stat(r, "warm_median_ms")) for r in cold]
    corrected = sum(ds.integer(r["corrected"]) for r in misses)
    return {
        "poisson": f"The neural pass rate split sharply by shifted conductivity, {strata['low']} for low κ and {strata['high']} for high κ. "
        f"Across all three shifts the largest absolute difference between hybrid and classical relative errors was {largest('poisson')}. The strip solve added latency on all three shifts.",
        "heat": "The operator alone passed all four populations and had the shortest median warm time in each. The hybrid projected the ID trajectories without iterative correction. "
        f"On shifts the support check forced correction. Hybrid and classical relative errors then had a maximum absolute difference of {largest('heat')}.",
        "transport": f"Of {compared['hybrid_passes']} ID queries outside the neural limit, {compared['corrected']} required correction. The other {compared['direct']} had distinct hybrid fields even on direct acceptance. "
        "The hybrid advances conservative fluxes with an energy filter. Direct acceptance therefore cannot validate the standalone forecast.",
        "actions": f"A follow-up on standalone neural misses found {corrected} hybrid corrections and {compared['direct']} direct passes on different fields. All direct passes on those inputs were transport ID.",
        "mechanisms": f"Across the Poisson shifts cold correction used {_fmt(min(extra))}–{_fmt(max(extra))} more subsolves on average yet saved {_fmt(min(gains))}–{_fmt(max(gains))} ms in paired medians. On all transport shifts removing the learned flux remainder reduced both mean error and paired time.",
        "timing": f"An exploratory check found Poisson ID hybrid medians of {times} ms in successive warm positions. The cause is unresolved. The cost model retains all three measurements.",
        "cost": f"Heat ID saved {_fmt(life['observed_saving_seconds'], 1000, 3)} ms per warm query on average. At a fixed {_fmt(life['first_query_premium_seconds'])} s premium, inserting the two interval endpoints gives {ds.integer(early['crossing']):,} or {ds.integer(late['crossing']):,} queries. These scenarios omit uncertainty in the premium.",
    }


def _pages(
    root: Path, digest: str, resources: Path, preview: str | None, replay: Path | None
) -> tuple[str, Path, ds.Record]:
    pilot = preview is not None
    if preview is None:
        data = OUTPUT / "results"
    elif preview.startswith("preview-") and Path(preview).name == preview:
        data = root / preview
    else:
        raise ValueError("Use a pilot preview-* export")
    if data.is_symlink() or resources.is_symlink():
        raise ValueError("Unsafe evidence folder")
    folder = root / ("assessed" if pilot else "assessment")
    head, closed, report, index, inputs = _check_data(
        root, digest, folder, data, resources
    )
    if (head["scope"] == "pilot") != pilot or (replay is None) != pilot:
        raise ValueError(
            "Provide the full replay for the independent study and only use previews with the pilot"
        )
    if not pilot and sha(OUTPUT / "freeze.json") != digest:
        raise ValueError("Unmatched separately retained freeze")
    record = None if replay is None else _check_replay(replay, head, index, inputs)
    if replay is not None and read(replay / "reconciliation.json") != reconcile(
        root, replay, digest
    ):
        raise ValueError("Numerical replay no longer reconciles with the frozen cells")
    profiles = list(PROFILES[:2] if pilot else PROFILES)
    cells = {
        (ds.text(r["family"]), ds.text(r["profile"]), ds.text(r["method"])): r
        for r in ds.rows(report["cells"])
    }
    contrasts = {
        (
            ds.text(r["family"]),
            ds.text(r["profile"]),
            ds.text(r["left"]),
            ds.text(r["right"]),
        ): r
        for r in ds.rows(report["contrasts"])
    }
    n = len(FAMILIES) * len(profiles)
    if (
        len(cells) != 8 * n
        or len(contrasts) != 9 * n
        or any(c["n"] != (1 if pilot else 64) for c in cells.values())
    ):
        raise ValueError("Invalid study cardinality")
    follow = {} if pilot else _follow_up(index, report, cells, contrasts)
    parts = {
        **_overview(cells, profiles, head, closed, root, data),
        **_training(inputs),
        "families": RULE.join(
            _family(f, profiles, cells, contrasts, follow.get(f)) for f in FAMILIES
        ),
        "fig": "../../research/rehearsal/results"
        if not pilot
        else "../" + root.name + "/" + data.name,
        **_transients(cells, report, data),
        **_effects(cells, contrasts, index),
        **_reliability(cells, profiles, report),
        **_times(cells, profiles, contrasts),
        "audit": _audit(head, report, data),
        "statistical_check": _statistics(data, replay),
        "reproduction": "**Layout pilot only.** A separate CPU replay is required for the full report. Numerical conclusions on the pilot would be premature."
        if record is None
        else _reproduction(record),
        "recommendations": _recommend(cells, profiles),
        "identities": _identities(digest, index, data),
    }
    if follow:
        for key, attachment in [
            ("timing_findings", "timing"),
            ("crossings", "cost"),
            ("ablation_findings", "mechanisms"),
            ("reliability", "actions"),
        ]:
            parts[key] += "\n\n" + follow[attachment]
    template = SOURCE.read_text(encoding="utf-8")
    keys = re.findall(r"\{\{([a-z_]+)\}\}", template)
    if set(keys) != set(parts):
        raise ValueError("Manuscript inputs have changed")
    body = re.sub(r"\{\{([a-z_]+)\}\}", lambda match: parts[match[1]], template)
    if "{{" in body or len(body.split(RULE)) != 16:
        raise ValueError("Incomplete report")
    return (
        body,
        data,
        {
            "scope": report["scope"],
            "freeze_sha256": digest,
            "summary_sha256": index["summary_sha256"],
            "export_sha256": sha(data / "index.json"),
            "resources_sha256": sha(resources / "summary.json"),
            "diagnostics_sha256": None if pilot else sha(OUTPUT / "diagnostics.json"),
            "crosscheck_sha256": None if pilot else sha(OUTPUT / "crosscheck.json"),
            "replay_sha256": None if replay is None else sha(replay / "replay.json"),
            "reconciliation_sha256": (
                None if replay is None else sha(replay / "reconciliation.json")
            ),
        },
    )


def _document(body: str, data: Path, pilot: bool) -> str:
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    pages = body.strip().split(RULE)
    output = []
    names = set()

    def inline(match: re.Match[str]) -> str:
        name = Path(match[1]).name
        if not re.fullmatch(r"[a-z-]+\.png", name) or (data / name).is_symlink():
            raise ValueError("Unknown illustration")
        names.add(name)
        return (
            'src="data:image/png;base64,'
            + base64.b64encode((data / name).read_bytes()).decode()
            + '"'
        )

    for i, part in enumerate(pages):
        content = re.sub(r'src="([^"]+)"', inline, md.render(part))
        caption = "Pilot layout only" if pilot else "Development study"
        output.append(
            f'<section class="sheet page-{i}" aria-label="Page {i + 1}">'
            f"<header><strong>SCIENTIFIC SOLVERS</strong><span>{caption.upper()}</span></header>"
            f"<main>{content}</main><footer><span>Private · {caption} · No official test release</span><strong>{i + 1:02} / {len(pages)}</strong></footer></section>"
        )
    if names != {
        "comparison.png",
        "pass-rates.png",
        "trajectories.png",
        "mechanisms.png",
        "lifecycle.png",
    }:
        raise ValueError("Missing or unexpected figures")
    return TEMPLATE.read_text(encoding="utf-8").replace("{{PAGES}}", "\n".join(output))


def _bind(folder: Path, check: Path, manifest: ds.Record) -> None:
    audit = read(check / "inspection.json")
    pdf = check / "research-report.pdf"
    pages = ds.rows(ds.obj(audit["layout"])["pages"])
    if (
        manifest["scope"] == "pilot"
        or manifest["replay_sha256"] is None
        or read(folder / "manifest.json") != manifest
        or sha(folder / "paper.html") != audit["document_sha256"]
        or sha(folder / "paper.html") != manifest["html_sha256"]
        or sha(folder / "paper.md") != manifest["markdown_sha256"]
        or ds.obj(audit["research-report.pdf"])["sha256"] != sha(pdf)
        or audit["exceptions"] != []
        or len(pages) != 16
        or ds.obj(audit["layout"])["images"] != 5
        or any(
            ds.integer(r["overflow"]) > 1 or ds.integer(r["excess"]) > 1 for r in pages
        )
        or len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) != len(pages)
    ):
        raise ValueError("Unverified PDF or source")
    docs = Path("docs/reports")
    for suffix in ("md", "pdf"):
        dst = docs / ("final-research." + suffix)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
    for src, suffix in ((folder / "paper.md", "md"), (pdf, "pdf")):
        with (docs / ("final-research." + suffix)).open("xb") as file:
            file.write(src.read_bytes())


def generate(
    root: Path,
    folder: Path,
    digest: str,
    resources: Path,
    preview: str | None,
    replay: Path | None,
    bind: Path | None,
) -> ds.Record:
    body, data, manifest = _pages(root, digest, resources, preview, replay)
    document = _document(body, data, preview is not None)
    manifest.update(
        software={
            p.name: sha(p)
            for p in (
                SOURCE,
                TEMPLATE,
                Path(__file__),
                Path(__file__).with_name("browser.py"),
            )
        },
        markdown_sha256=ds.digest(body.encode()),
        html_sha256=ds.digest(document.encode()),
    )
    if bind is not None:
        _bind(folder, bind, manifest)
    else:
        folder.mkdir(mode=0o700)
        for name, value in (("paper.md", body), ("paper.html", document)):
            with (folder / name).open("xb") as file:
                file.write(value.encode())
        ds.write_json(folder / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("output")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--resources", required=True)
    parser.add_argument("--preview")
    parser.add_argument("--replay")
    parser.add_argument(
        "--bind", help="Copy verified Markdown and PDF from this browser inspection"
    )
    args = parser.parse_args()
    print(
        ds.encode(
            generate(
                private_root(args.study),
                private_root(args.output),
                args.digest,
                private_root(args.resources),
                args.preview,
                private_root(args.replay) if args.replay else None,
                private_root(args.bind) if args.bind else None,
            )
        )
        .decode()
        .strip()
    )
