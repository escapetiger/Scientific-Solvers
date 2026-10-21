"""Small real-solver generation/readback/retry/reproducibility integration."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds

pytestmark = [pytest.mark.integration, pytest.mark.numerical]


def test_three_pde_pipeline_reproducibility_and_retry(tmp_path: Path) -> None:
    catalogs = []
    for name in ("first", "replay"):
        root = tmp_path / name
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/t004_generate_dataset.py",
                "--output",
                str(root),
                "--train-only",
                "--exercise-failure",
            ],
            env={**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        summary = ds.obj(ds.decode(completed.stdout.encode()))
        assert summary["instance_count"] == 3
        assert summary["qualified_labels"] == 3
        assert summary["execution_failures"] == 1
        assert ds.integer(summary["accuracy_failures"]) >= 1
        assert ds.integer(summary["retries"]) == 3
        reader = ds.DatasetReader(root, "train")
        catalog = ds.validate_catalog(ds.decode((root / "catalog.json").read_bytes()))
        catalogs.append(catalog)
        for instance in ds.rows(catalog["instances"]):
            field = reader.label(ds.text(instance["sample_id"]))
            assert field["dtype"] == "float64"
            costs = ds.obj(instance["cost"])
            assert ds.number(costs["wall_seconds"]) > 0
            assert ds.integer(costs["bytes_written"]) > 0
        failed = next(
            a
            for a in ds.rows(catalog["attempts"])
            if a["label_status"] == "EXECUTION_FAILED"
        )
        report = ds.obj(ds.load_artifact(root, ds.obj(failed["report"])))
        assert report["failed_step"] == 65 and report["ksp_reason"] == -3
        assert failed["field"] is None
        print(name, completed.stdout)
    assert ds.reproducibility_digest(catalogs[0]) == ds.reproducibility_digest(
        catalogs[1]
    )
