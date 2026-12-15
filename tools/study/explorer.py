"""Generate a self-contained offline explorer for one audited development run."""

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.strategy import METHODS
from study.export import select
from study.protocol import private_root, sha, verify
from study.sandbox import read


def page(summary: Path, export: Path, digest: str) -> str:
    index = read(export / "index.json")
    report = read(summary)
    if (
        sha(summary) != index["summary_sha256"]
        or report["freeze_sha256"] != digest
        or index["freeze_sha256"] != digest
        or report["scope"] != index["scope"]
        or any(
            Path(name).name != name or sha(export / name) != value
            for name, value in ds.obj(index["files"]).items()
        )
    ):
        raise ValueError("Mismatched or damaged study tables")
    cells = [
        select(
            r,
            "family",
            "profile",
            "method",
            "n",
            "pass",
            "worst",
            "error_mean",
            "error_median",
            "cold_median_ms",
            "warm_median_ms",
            "warm_p95_ms",
            "first_use_median_ms",
            "peak_bytes",
            "direct",
            "accepted",
            "accepted_missing",
            "false_per_accepted",
            "false_per_direct",
            "corrections",
            "fallbacks",
            "unverified",
            "stage_mean_seconds",
            "lifecycle",
        )
        for r in ds.rows(report["cells"])
        if r["method"] in METHODS
    ]
    data = {
        **select(report, "freeze_sha256", "scope", "contrasts", "interventions"),
        "cells": cells,
        "summary_sha256": index["summary_sha256"],
    }
    encoded = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    if re.search(r"[<>&]", encoded):
        raise ValueError("Unexpected markup in the numeric study data")
    js = Path(__file__).with_name("explorer.js").read_text(encoding="utf-8")
    script_hash = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    return (
        template.replace("{{SCRIPT_HASH}}", script_hash)
        .replace("{{SCRIPT}}", js)
        .replace("{{DATA}}", encoded)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--preview")
    args = parser.parse_args()
    root = private_root(args.name)
    header, _, _ = verify(root, args.digest, host_required=False)
    if args.preview:
        if (
            not args.preview.startswith("preview-")
            or args.preview != Path(args.preview).name
        ):
            parser.error("Use a preview directory")
        input_dir = root / ("assessed" if header["scope"] == "pilot" else "assessment")
        destination = root / (args.preview + ".html")
        tables = root / args.preview
    else:
        if header["scope"] != "development":
            parser.error("Pilot runs only support --preview")
        input_dir = root / "assessment"
        destination = Path("docs/reports/study-explorer.html")
        tables = Path("research/rehearsal/results")
    content = page(input_dir / "summary.json", tables, args.digest)
    with destination.open("xb") as stream:
        stream.write(content.encode())
    print(destination, destination.stat().st_size, sha(destination))
