"""Read the displaced software of the 145-event study from its original commit."""

import hashlib
import io
import subprocess
import tarfile
from functools import lru_cache
from pathlib import Path

REVISION = "6714fa890f4155ee7f06198ca721a00a4b18d903"
LAST_EVENT = 145
JOURNAL = "8940c1855f9e35fdd69c82c845e4ba8475b96cc78fc25646d7e4da284e19fc6e"
DISPLACED = (
    "src",
    "tests",
    "scripts",
    "examples",
    "pyproject.toml",
    "docs/COMMANDS.md",
    "docs/architecture/overview.md",
    "docs/architecture/solver-boundaries.md",
    "docs/development/heat-routes.md",
    "docs/development/hybrid-routes.md",
    "docs/development/paired-comparisons.md",
    "docs/development/poisson-recovery.md",
    "docs/development/research-matrix.md",
    "docs/development/runtime-checklist.md",
    "docs/development/stage1-datasets.md",
    "docs/development/stage1-demo.md",
    "docs/development/stage1-models.md",
    "docs/development/stage2-demo.md",
    "docs/development/toolbox.md",
    "docs/development/transport-routes.md",
    "docs/project/benchmark-cards.md",
    "docs/project/sampling-plan.md",
    "docs/project/test-schedule-v2.md",
    "docs/reports/2026-12-08-acceptance.md",
    "docs/reports/interim-1.md",
    "docs/reports/interim-2.md",
    "docs/reports/poisson-diagnostics.md",
    "docs/reports/poisson-strips.md",
    "docs/reports/stage1-comparison.md",
    "docs/reports/stage1-review.md",
    "docs/reports/stage2-review.md",
)


@lru_cache(maxsize=1)
def source_hashes(root: Path) -> dict[str, str]:
    """Hash original regular files without extracting or importing study code."""
    process = subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "archive",
            "--format=tar",
            REVISION,
            "--",
            *DISPLACED,
        ],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if process.returncode:
        raise ValueError(
            f"Original study commit {REVISION} required. Use a full checkout."
        )
    with tarfile.open(fileobj=io.BytesIO(process.stdout)) as archive:
        records = {}
        for entry in archive:
            if entry.isfile():
                stream = archive.extractfile(entry)
                if stream is None:
                    raise ValueError(f"Unreadable archived file {entry.name}")
                records[entry.name] = hashlib.sha256(stream.read()).hexdigest()
    return records
