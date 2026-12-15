"""Verify the development report and its requirement coverage without private inputs."""

import argparse
import csv
import json
import re
from pathlib import Path

from ss_os.ledger import BLOCKED, PLANNED, Ledger
from ss_os.plan import Plan, Record, file_hash, path, read_json, require
from ss_os.views import reports

BASE = "research/rehearsal/"
RESULTS = BASE + "results/"
REGISTER = BASE + "review.json"
FREEZE = "9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704"
DOCS = "docs/reports/"
TOOLS = "tools/study/"
REQUIREMENTS = "docs/project/requirements.md"
EVIDENCE = {
    "S25": [
        BASE + "freeze.json",
        BASE + "resources.json",
        "docs/development/rehearsal-protocol.md",
    ],
    "S26": [
        BASE + "segments.json",
        BASE + "dispatch.json",
        RESULTS + "completed.json",
        RESULTS + "quality.csv",
        RESULTS + "timing.csv",
    ],
    "S27": [RESULTS + k + ".csv" for k in ("effects", "stress", "policy", "strata")],
    "S28": [
        BASE + "crosscheck.json",
        BASE + "diagnostics.json",
        RESULTS + "index.json",
        RESULTS + "independent.json",
        RESULTS + "cost.csv",
    ],
    "S29": [
        BASE + "reproduction.json",
        BASE + "reconciliation.json",
        DOCS + "reproduction.md",
    ],
    "S30": [
        DOCS + "final-research.md",
        DOCS + "final-research.pdf",
        DOCS + "study-explorer.html",
        BASE + "presentation.json",
    ],
    "S31": [
        BASE + "notices.json",
        "docs/delivery/local-replay.md",
        TOOLS + "bundle.py",
        TOOLS + "unpack_kit.py",
    ],
    "S32": [
        "docs/delivery/review.md",
        "docs/delivery/development-review.md",
        TOOLS + "review.py",
    ],
}


def coverage(root: Path) -> Record:
    """Compare every requirement row with the OS graph and its live evidence."""
    db = Ledger(Plan(root))
    db.validate_history()
    reports(db, False)
    private = list(EVIDENCE)
    require(
        not db.stale and db.good == set(db.plan.covered("G2")), "Unmatched G2 evidence"
    )
    require(
        private == db.plan.gates["G3"]["tasks"]
        and db.work["S25"].status == BLOCKED
        and all(db.work[name].status == PLANNED for name in private[1:]),
        "Formal status changed. Review the dated development index separately.",
    )
    table = path(root, REQUIREMENTS).read_text(encoding="utf-8")
    mapping: Record = {}
    for line in table.splitlines():
        if not re.match(r"^\| R\d\d \|", line):
            continue
        key, description, _, packages = [v.strip() for v in line.strip("|").split("|")]
        expected = [
            n for n, task in db.plan.tasks.items() if key in task["requirements"]
        ]
        require(
            key not in mapping and packages.split(", ") == expected,
            "Plan mismatch for " + key,
        )
        mapping[key] = {
            "requirement": description,
            "verified": [n for n in expected if n in db.good],
            "formal_open": [n for n in expected if n in private],
        }
    require(
        list(mapping) == [f"R{i:02}" for i in range(1, 13)],
        "Incomplete requirement matrix",
    )
    return {
        "requirements": mapping,
        "review_subjects": {n: db.work[n].accepted["subject"] for n in sorted(db.good)},
        "formal_open": private,
        "private_evidence": EVIDENCE,
    }


def _files(root: Path, folder: str, digests: Record) -> None:
    for name, value in digests.items():
        require(
            file_hash(path(root, folder + name)) == value,
            "Stale evidence " + folder + name,
        )


def preflight(root: Path) -> Record:
    record = coverage(root)
    require(
        file_hash(path(root, BASE + "freeze.json")) == FREEZE,
        "Unrecognized development freeze",
    )
    head = read_json(path(root, BASE + "freeze.json"))
    data = read_json(path(root, BASE + "resources.json"))
    notices = read_json(path(root, BASE + "notices.json"))
    _files(root, "", head["software"])
    _files(root, "", notices["declarations"])
    access = head["access"]
    require(
        head["scope"] == "development"
        and head["final_access"] is False
        and head["units"] == 6180
        and head["attempts"] == 24612
        and head["groups"] == 768
        and access["release"] is False
        and access["opened_test_labels"] == 0
        and access["written_agreement"] is None
        and len(access["requests"]) == 12
        and all(row[-1] == "DENIED" for row in access["requests"])
        and head["policy_sha256"] == data["policy_sha256"]
        and head["models"] == data["models"]
        and data["fields"] == 672
        and data["sealed_fields_excluded"] == 768
        and data["final_label_reads"] == 0
        and data["files"] == data["backups_checked"] == 1380
        and notices["archives_checked"] == {"conda": 425, "wheel": 7}
        and notices["script_sha256"] == file_hash(path(root, TOOLS + "notices.py")),
        "Unmatched design, scope, model or resource evidence",
    )
    return {
        **record,
        "base": head["revision"],
        "dirty": head["dirty"],
        "freeze_sha256": FREEZE,
    }


def _exports(root: Path) -> Record:
    index = read_json(path(root, RESULTS + "index.json"))
    rows = {
        "quality": 96,
        "policy": 96,
        "cost": 96,
        "timing": 96,
        "timing-blocks": 384,
        "checkpoints": 288,
        "strata": 80,
        "effects": 1296,
        "estimates": 864,
        "stress": 36,
    }
    files = {
        *(k + ".csv" for k in rows),
        "assessment.json",
        "independent.json",
        "completed.json",
        "comparison.png",
        "trajectories.png",
        "lifecycle.png",
        "pass-rates.png",
        "mechanisms.png",
    }
    require(
        index["scope"] == "independent development rehearsal"
        and index["freeze_sha256"] == FREEZE
        and index["rows"] == rows
        and set(index["files"]) == files
        and set(index["software"])
        == {
            "python",
            "matplotlib",
            "audit.py",
            "export.py",
            "figures.py",
            "statistics.py",
        }
        and sum(index["effect_directions"].values()) == rows["effects"],
        "Unexpected export coverage",
    )
    _files(root, RESULTS, index["files"])
    _files(
        root, TOOLS, {k: v for k, v in index["software"].items() if k.endswith(".py")}
    )
    for name, n in index["rows"].items():
        with path(root, RESULTS + name + ".csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            require(
                sum(1 for _ in csv.DictReader(stream)) == n,
                "Unmatched CSV row count for " + name,
            )
    return index


def _comparison_tables(root: Path, reconciled: Record) -> Record:
    """Check all printed primary rows against CSV and replay without the solver."""

    def rows(name: str) -> dict[str, dict[str, str]]:
        with path(root, RESULTS + name + ".csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            records = {
                "/".join((r["family"], r["profile"], r["method"])): r
                for r in csv.DictReader(stream)
            }
        require(
            len(records) == 96 and records.keys() == reconciled.keys(),
            "Missing, duplicated or unrelated cells in " + name,
        )
        return records

    grades, times, policy, costs = map(rows, ("quality", "timing", "policy", "cost"))
    paper = path(root, DOCS + "final-research.md").read_text(encoding="utf-8")
    headings = {
        "poisson": "## 5. Poisson results",
        "heat": "## 6. Heat results",
        "transport": "## 7. Transport results",
    }
    names = {
        "id": "ID",
        "ood_parameter": "Param.",
        "ood_condition": "Cond.",
        "ood_geometry": "Geom.",
    }
    pages = {}
    for family, title in headings.items():
        require(paper.count(title) == 1, "Missing family section " + family)
        pages[family] = paper.split(title)[1].split("<!-- page -->")[0].splitlines()
    routes = ("classical", "neural", "corrected", "hybrid")
    per_route: Record = {
        m: {"pass": 0, "scheduled": 0, "populations": 0, "complete": 0} for m in routes
    }
    totals: Record = {
        "direct": 0,
        "corrections": 0,
        "fallbacks": 0,
        "false_per_query_count": 0,
    }
    crossovers: Record = {}
    for key, r in grades.items():
        f, p, m = key.split("/")
        k = reconciled[key]
        require(
            int(r["pass_count"]) == k["passed"]
            and int(r["pass_denominator"]) == int(r["n"]) == k["scheduled"] == 64
            and k["missed"] == int(r["misses"])
            and k["measured"] == int(r["measured"])
            and k["unverified"] == int(r["unverified"])
            and k["passed"] + k["missed"] + k["unverified"] == k["scheduled"]
            and k["replayed"] + k["skipped"] == k["scheduled"]
            and float(r["limit"]) == (0.05 if p == "id" else 0.1),
            "Reconciliation and published counts differ for " + key,
        )
        if m not in routes:
            continue
        per_route[m]["populations"] += 1
        per_route[m]["scheduled"] += k["scheduled"]
        per_route[m]["pass"] += k["passed"]
        per_route[m]["complete"] += int(k["passed"] == k["scheduled"])
        t = times[key]
        fields = [
            names[p],
            m.title(),
            r["pass_count"] + "/" + r["pass_denominator"],
            *(
                f"{float(r[col]) * 100:,.3f}%"
                for col in ("error_median", "error_p95", "worst")
            ),
            f"{float(t['warm_median_ms']):,.2f}",
            f"{float(t['warm_p95_ms']):,.2f}",
            f"{float(t['cold_median_ms']):,.1f}",
        ]
        require(
            pages[f].count("| " + " | ".join(fields) + " |") == 1,
            "Unmatched report row for " + key,
        )
        if m == "hybrid":
            for col in totals:
                totals[col] += int(
                    policy[key]["direct_count" if col == "direct" else col]
                )
            if costs[key]["crossing"] and costs[key]["both_meet_all"] == "True":
                crossovers[f + "/" + p] = int(costs[key]["crossing"])
    require(
        all(v["populations"] == 12 for v in per_route.values()), "Missing primary route"
    )
    return {"by_method": per_route, "hybrid": totals, "hybrid_crossovers": crossovers}


def _reproduction(root: Path, index: Record) -> Record:
    dispatch = read_json(path(root, BASE + "dispatch.json"))
    independent = read_json(path(root, RESULTS + "independent.json"))
    checked = read_json(path(root, BASE + "crosscheck.json"))
    details = read_json(path(root, BASE + "diagnostics.json"))
    repeated = read_json(path(root, BASE + "reproduction.json"))
    cells = read_json(path(root, BASE + "reconciliation.json"))
    assessment = read_json(path(root, RESULTS + "assessment.json"))
    closed = read_json(path(root, RESULTS + "completed.json"))
    log = read_json(path(root, BASE + "segments.json"))
    for item in (
        dispatch,
        independent,
        checked,
        details,
        repeated,
        cells,
        assessment,
        closed,
        log,
    ):
        require(item["freeze_sha256"] == FREEZE, "Unrelated study receipt")
    segments = log["segments"]
    require(
        len(segments) == 80
        and segments[-1]["head"] == closed["head_sha256"]
        and segments[-1]["attempts"] == closed["attempts"]
        and all(
            r["first"] == 1071 + 64 * i
            and r["exit"] == 0
            and r["sealed"] == min(r["first"] + 64, closed["units"])
            for i, r in enumerate(segments)
        ),
        "Unmatched continuation boundary",
    )
    _files(
        root,
        TOOLS,
        {
            name + ".py": record["script_sha256"]
            for name, record in [
                ("audit", independent),
                ("crosscheck", checked),
                ("dispatch_audit", dispatch),
                ("reconcile", cells),
                ("supplement", details),
            ]
        },
    )
    _files(root, TOOLS, repeated["scripts"])
    populations = details["populations"]
    require(
        details["summary_sha256"] == index["summary_sha256"]
        and details["observations_sha256"] == index["observations_sha256"]
        and set(populations)
        == {
            f"{f}/{p}"
            for f in ("poisson", "heat", "transport")
            for p in ("id", "ood_parameter", "ood_condition", "ood_geometry")
        }
        and all(r["groups"] == 64 for r in populations.values()),
        "Exploratory follow-up lacks supporting observations",
    )
    matrix = repeated["matrix"]
    require(
        dispatch["head_sha256"]
        == independent["head_sha256"]
        == closed["head_sha256"]
        == assessment["head_sha256"]
        and dispatch["completed_sha256"]
        == assessment["completed_sha256"]
        == index["files"]["completed.json"]
        and assessment["observations_sha256"] == index["observations_sha256"]
        and closed["statuses"] == assessment["execution"]
        and dispatch["scheduled"]
        == closed["attempts"]
        == independent["attempts"]
        == 24612
        and dispatch["returned"] == independent["recorded_times"]
        and independent["cells_checked"]
        == checked["cost_cells"]
        == len(cells["cells"])
        == 96
        and independent["grade_mismatches"] == 0
        and checked["export_sha256"] == file_hash(path(root, RESULTS + "index.json"))
        and checked["directions"] == index["effect_directions"]
        and checked["estimates"] == 864
        and checked["paired_metrics"] == 1296
        and checked["charges_sha256"]
        == file_hash(path(root, BASE + "lifecycle-inputs.json")),
        "Mismatch in dispatch, independent integration or statistical verification",
    )
    require(
        repeated["scope"] == "development"
        and repeated["client_witness"] is None
        and repeated["approval"] is None
        and repeated["official_labels"] is False
        and repeated["full"] is True
        and repeated["section"] == "all"
        and not repeated["unresolved"]
        and not matrix["issues"]
        and matrix["summary_sha256"]
        == cells["summary_sha256"]
        == independent["summary_sha256"]
        == index["summary_sha256"]
        and cells["replay_sha256"] == file_hash(path(root, BASE + "reproduction.json"))
        and cells["differences_sha256"] == matrix["differences_sha256"]
        and matrix["accounted"] == cells["scheduled_units"] == 6180
        and dispatch["primary_unavailable"]
        == cells["skipped_units"]
        == [x["unit"] for x in matrix["skipped"]]
        and cells["replayed_units"]
        == dispatch["primary_returned"]
        == matrix["nominal"] + matrix["interventions"]
        and 0 <= cells["maximum_aggregate_difference"] <= 1e-8
        and len(repeated["examples"]) == 12
        and {
            (r["family"], r["method"])
            for r in repeated["examples"]
            if r["execution"] == "SUCCESS" and r["validation"] == "PASS"
        }
        == {
            (f, m)
            for f in ("poisson", "heat", "transport")
            for m in ("classical", "neural", "corrected", "hybrid")
        }
        and repeated["demo"]["attempts"] == 24
        and repeated["demo"]["successes"] == 18
        and repeated["demo"]["exhausted"] == 6
        and all(repeated["tests"][s]["exit_code"] == 0 for s in ("core", "numerical"))
        and matrix["fields"] == independent["primary_fields_checked"]
        and not index["stress_issues"]
        and {r["family"]: r["count"] for r in repeated["references"]}
        == dict.fromkeys(("poisson", "heat", "transport"), 224),
        "Numerical replay or discrepancy status changed",
    )
    return {
        "attempts": dispatch["scheduled"],
        "replayed_units": cells["replayed_units"],
        "skipped_units": cells["skipped_units"],
        "unreturned_attempts": dispatch["scheduled"] - dispatch["returned"],
        "stress_issues": index["stress_issues"],
        "withheld_projections": checked["suppressed"],
        "quality": _comparison_tables(root, cells["cells"]),
    }


def _presentation(root: Path, index: Record) -> None:
    visual = read_json(path(root, BASE + "presentation.json"))
    report, render, explorer, fields, viewer = (
        visual[k] for k in ("report", "render", "explorer", "fields", "viewer")
    )
    _files(root, TOOLS, report["software"])
    _files(root, TOOLS, fields["software"])
    _files(root, TOOLS, visual["other_sources"])
    require(
        report["freeze_sha256"] == fields["freeze_sha256"] == FREEZE
        and report["summary_sha256"]
        == fields["summary_sha256"]
        == index["summary_sha256"]
        and fields["observations_sha256"] == index["observations_sha256"]
        and report["export_sha256"] == file_hash(path(root, RESULTS + "index.json"))
        and report["crosscheck_sha256"]
        == file_hash(path(root, BASE + "crosscheck.json"))
        and report["diagnostics_sha256"]
        == file_hash(path(root, BASE + "diagnostics.json"))
        and report["resources_sha256"] == file_hash(path(root, BASE + "resources.json"))
        and report["replay_sha256"] == file_hash(path(root, BASE + "reproduction.json"))
        and report["reconciliation_sha256"]
        == file_hash(path(root, BASE + "reconciliation.json"))
        and report["markdown_sha256"]
        == file_hash(path(root, DOCS + "final-research.md"))
        and report["html_sha256"] == render["document_sha256"]
        and render["research-report.pdf"]["sha256"]
        == file_hash(path(root, DOCS + "final-research.pdf"))
        and len(render["layout"]["pages"]) == 16
        and render["layout"]["images"] == 5
        and all(
            r["excess"] <= 1 and r["overflow"] <= 1 for r in render["layout"]["pages"]
        )
        and explorer["document_sha256"]
        == file_hash(path(root, DOCS + "study-explorer.html"))
        and viewer["document_sha256"] == fields["page_sha256"]
        and fields["events"] == 36
        and render["exceptions"]
        == viewer["exceptions"]
        == explorer["exceptions"]
        == [],
        "Unrelated report, chart or rendering evidence",
    )
    for viewport in ("390", "1280"):
        output = explorer[viewport]
        require(
            output["populations"] == 12
            and output["pairs"] == 1296
            and output["projectionChecks"] == 192
            and sum(f["observations"] for f in viewer[viewport].values())
            == fields["frames"]
            and sum(f["cases"] for f in viewer[viewport].values())
            == len(fields["selected"]),
            "Unexpected browser coverage at " + viewport,
        )


def record(root: Path) -> Record:
    info = preflight(root)
    index = _exports(root)
    info["audit"] = _reproduction(root, index)
    _presentation(root, index)
    files = {p for names in EVIDENCE.values() for p in names}
    files.update(
        {
            REQUIREMENTS,
            "README.md",
            "research/plan.toml",
            "docs/development/workflow.md",
        }
    )
    files.update(
        str(p.relative_to(root))
        for p in path(root, "tools/study").iterdir()
        if p.is_file()
    )
    info.update(
        scope="Private development. No formal G3 credit, client witness, transfer or acceptance.",
        files={name: file_hash(path(root, name)) for name in sorted(files)},
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Check G2, plan, frozen inputs and restricted roles only",
    )
    mode.add_argument(
        "--bind",
        action="store_true",
        help="Write the first private report index after all checks",
    )
    args = parser.parse_args()
    root = Path.cwd()
    evidence = preflight(root) if args.preflight else record(root)
    for name, row in evidence["requirements"].items():
        pending = ", ".join(row["formal_open"]) or "none"
        print(
            name,
            row["requirement"],
            "·",
            len(row["verified"]),
            "verified · open",
            pending,
        )
    if args.preflight:
        print(
            "Development inputs verified. Outcomes and reproduction NOT RUN by preflight."
        )
    else:
        dst = path(root, REGISTER)
        if args.bind:
            with dst.open("x", encoding="utf-8") as file:
                json.dump(evidence, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        require(
            read_json(dst) == evidence,
            "Development index differs from current artifacts",
        )
        print("Verified", file_hash(dst), evidence["audit"])
        print(evidence["scope"])
