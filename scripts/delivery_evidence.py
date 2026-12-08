"""Generate measured summaries/lifecycle scenarios, or exclusive backup/restore.

No installation, publication or environment reconstruction. Backup contains only
repository inputs and selected ignored experiment directories, never raw private
environment snapshots, credentials, Git objects or other repositories.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path

from scientific_solvers import dataset as ds


def summaries(output):
    output.mkdir(mode=0o700)
    report = ds.obj(
        ds.decode(Path(".local/t008-comparison-01/report.json").read_bytes())
    )
    rows = report["runs"]
    summary = []
    for method in sorted({r["method"] for r in rows}):
        runs = [r for r in rows if r["method"] == method]
        for role in sorted({r["role"] for r in runs}):
            group = [r for r in runs if r["role"] == role]
            errors = [
                r["offline_assessment"]["value"]
                for r in group
                if r["offline_assessment"]["value"] is not None
            ]
            summary.append(
                {
                    "method": method,
                    "role": role,
                    "independent_instances": len({r["id"] for r in group}),
                    "repeats": 3,
                    "mean_error": statistics.mean(errors),
                    "worst_error": max(errors),
                    "quality_failures_unique": len(
                        {
                            r["id"]
                            for r in group
                            if r["offline_assessment"]["status"] != "PASS"
                        }
                    ),
                    "median_online_seconds": statistics.median(
                        r["online_seconds"] for r in group
                    ),
                    "min_online_seconds": min(r["online_seconds"] for r in group),
                    "max_online_seconds": max(r["online_seconds"] for r in group),
                }
            )
    ds.write_json(output / "stratified-results.json", summary)
    with (output / "stratified-results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    medians = {
        method: statistics.median(
            r["online_seconds"] for r in rows if r["method"] == method
        )
        for method in {r["method"] for r in rows}
    }
    # Explicit scenario from measured process costs, not measured large-query performance.
    startup = (
        4.51
        + 6.41
        + 11.72
        + 8.31
        + 6.41
        + report["load_and_existing_data_verification_seconds"]
    )
    queries = [1, 10, 100, 1000, 10000, 100000]
    lifecycle = [
        {
            "queries": q,
            "classical_seconds": q * medians["classical"],
            "hybrid_seconds": startup + q * medians["hybrid"],
        }
        for q in queries
    ]
    ds.write_json(
        output / "lifecycle.json",
        {
            "scope": "illustrative linear scenario, not verified throughput",
            "startup_seconds": startup,
            "startup_components": "label generation4.51 + parent training/assessment6.41 + continuation11.72 + calibration8.31 + failed-publication recovery6.41 + load/verify",
            "excluded": "earlier discarded architecture/loss/cadence runs, extra failed preflights, review/QA and unmeasured setup; not total project cost",
            "classical_query_seconds": medians["classical"],
            "hybrid_query_seconds": medians["hybrid"],
            "finite_break_even": False,
            "rows": lifecycle,
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.loglog(
        queries, [r["classical_seconds"] for r in lifecycle], label="Classical scenario"
    )
    axis.loglog(
        queries,
        [r["hybrid_seconds"] for r in lifecycle],
        label="Hybrid + selected-lineage fixed costs",
    )
    axis.set(
        xlabel="Query count (scenario)",
        ylabel="Total wall time (seconds)",
        title="Bounded measurements imply no hybrid break-even",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "lifecycle.png", dpi=160)
    plt.close(figure)
    licenses = {}
    for name in [
        "torch",
        "numpy",
        "fenics-dolfinx",
        "petsc4py",
        "mpi4py",
        "matplotlib",
    ]:
        metadata = importlib.metadata.metadata(name)
        licenses[name] = {
            "version": importlib.metadata.version(name),
            "license_expression": metadata.get("License-Expression"),
            "license_first_line": str(
                metadata.get("License", "NOT DECLARED")
            ).splitlines()[0][:200],
        }
    ds.write_json(
        output / "provenance-audit.json",
        {
            "installed_distribution_metadata": licenses,
            "project_license_file_exists": Path("LICENSE").exists(),
            "publication_status": "NOT AUTHORIZED",
            "rights_verification": "Owner/IP/data/model distribution permission review pending; package metadata is not a rights determination",
        },
    )
    print(
        json.dumps(
            {
                "stratified_rows": len(summary),
                "startup_scenario_seconds": startup,
                "finite_break_even": False,
            }
        )
    )


def backup(output):
    output.mkdir(mode=0o700)
    files = {
        Path(p)
        for p in subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"], text=True
        ).splitlines()
    }
    for path in Path(".local").glob("t00[5-8]*"):
        if path.resolve() == output.resolve() or "backup" in path.name:
            continue
        if path.is_dir():
            files.update(p for p in path.rglob("*") if p.is_file())
        elif path.is_file():
            files.add(path)
    records = {
        str(p): {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in sorted(files)
        if p.is_file() and not p.is_symlink()
    }
    ds.write_json(
        output / "inventory.json",
        {
            "schema_version": 1,
            "source_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dirty": True,
            "scope": "private source/evidence snapshot; active environment and raw snapshots excluded",
            "files": records,
        },
    )
    archive = output / "source-model-data.tar.gz"

    def portable_header(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    with archive.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for name in records:
                tar.add(name, arcname=name, recursive=False, filter=portable_header)
    restored = output / "restored"
    restored.mkdir(mode=0o700)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(restored, filter="data")
    assert all(
        hashlib.sha256((restored / p).read_bytes()).hexdigest() == d["sha256"]
        for p, d in records.items()
    )
    ds.write_json(
        output / "restore-verification.json",
        {
            "status": "PASS",
            "files": len(records),
            "archive_bytes": archive.stat().st_size,
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "scope": "all restored bytes verified; existing scientific environment still required",
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "files": len(records),
                "archive_bytes": archive.stat().st_size,
            }
        )
    )


def replay(output):
    """Replay restored sources with existing dependencies, without ancestor Git."""
    restored = (output / "restored").resolve()
    if not restored.is_dir():
        raise ValueError("Backup must be restored first")
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = "src"
    environment["GIT_CEILING_DIRECTORIES"] = str(output.resolve())
    commands = [
        ("core", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]),
        (
            "native",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "-m",
                "integration and numerical",
                "-s",
            ],
        ),
        (
            "fresh-inference",
            [
                sys.executable,
                "scripts/t005_deeponet.py",
                "infer",
                "--checkpoint",
                ".local/t005-autonomous-01/selected.pt",
                "--query",
                ".local/t005-cpu-01/training-01/query-8.json",
                "--output",
                ".local/restored-fresh-8.json",
            ],
        ),
        (
            "hybrid",
            [
                sys.executable,
                "examples/hybrid_poisson.py",
                "--checkpoint",
                ".local/t005-autonomous-01/selected.pt",
                "--criterion",
                ".local/t006-autonomous-03/criterion.json",
                "--output",
                ".local/restored-hybrid-01",
            ],
        ),
        ("context", [sys.executable, "scripts/check_context.py"]),
        (
            "origin",
            [
                sys.executable,
                "-I",
                "-c",
                "import sys;sys.path.insert(0,'src');from pathlib import Path;import scientific_solvers as s;assert Path(s.__file__).resolve().is_relative_to(Path.cwd());from scientific_solvers.dataset import local_provenance;assert local_provenance()['revision']=='UNVERSIONED_SOURCE_ARCHIVE';print('PASS restored source origin and no ancestor Git reliance')",
            ],
        ),
    ]
    outcomes = []
    for name, command in commands:
        with (output / f"replay-{name}.txt").open("x") as stream:
            try:
                result = subprocess.run(
                    command,
                    cwd=restored,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                code = 124
            else:
                code = result.returncode
        outcomes.append(
            {"name": name, "command": ["python", *command[1:]], "exit_status": code}
        )
        print(name, code, flush=True)
    error = None
    field = restored / ".local/restored-fresh-8.json"
    if field.exists():
        original = ds.obj(
            ds.decode(
                (restored / ".local/t005-autonomous-01/prediction-8.json").read_bytes()
            )
        )
        fresh = ds.obj(ds.decode(field.read_bytes()))["solution"]
        error = max(abs(a - b) for a, b in zip(original["values"], fresh["values"]))
    passed = all(row["exit_status"] == 0 for row in outcomes) and error == 0.0
    ds.write_json(
        output / "replay-verification.json",
        {
            "status": "PASS" if passed else "FAIL",
            "commands": outcomes,
            "fresh_prediction_max_difference": error,
            "scope": "restored source/models/data; current installed scientific dependencies, not clean-environment reconstruction",
        },
    )
    if not passed:
        raise RuntimeError("Restored-source replay failed; see retained logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["summaries", "backup", "replay"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"summaries": summaries, "backup": backup, "replay": replay}[args.stage](
        args.output
    )
