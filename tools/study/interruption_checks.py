"""Cross-stage checks of missing attempts, withheld costs and ordering."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.development import groups
from study.dispatch_audit import balance
from study.driver import receipt
from study.evaluate import assess_unit
from study.export import flatten, tables
from study.protocol import design
from study.replay import _unavailable
from study.sandbox import request
from study.statistics import COUNTS, cell, lifecycle, paired, resample


class Order(unittest.TestCase):
    def test_equal_counts_and_confounded_order(self) -> None:
        roster, plan = design(False)
        structure = balance(roster, plan, False)
        self.assertEqual(structure["nominal_units"], 6144)
        self.assertEqual(structure["interventions"], 36)
        counts = ds.obj(structure["scheduled_per_position"])
        self.assertEqual(counts["transport/id/negative"], [4])
        self.assertEqual(counts["poisson/ood_parameter/low"], [4])
        self.assertEqual(counts["heat/ood_geometry/all"], [8])
        plan[0]["method"], plan[1]["method"] = plan[1]["method"], plan[0]["method"]
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            balance(roster, plan, False)
        plan[0]["method"] = plan[1]["method"]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            balance(roster, plan, False)


def _missing(root: Path, partial: bool) -> ds.Record:
    directory = root / "units/000004"
    destination = directory / "worker"
    destination.mkdir(parents=True)
    family = "heat" if partial else "poisson"
    chosen = next(
        g
        for g in groups("integration")
        if g["benchmark"] == family and g["profile"] == "id"
    )
    method = "cold_correction" if partial else "no_gate"
    entry: ds.Record = {
        "unit": 4,
        "group": chosen["group_id"],
        "method": method,
        "intervention": None,
    }
    case = request(chosen, method, None)
    if partial:
        ds.write_json(
            destination / "provider.json",
            {
                "request_sha256": ds.digest(ds.encode(case)),
                "policy_sha256": "a" * 64,
                "affinity": [6],
                "offline_modules_visible": False,
                "ready": 1.0,
                "loading": 1.1,
                "loaded": 1.2,
                "model_seconds": 0.1,
                "provider_peak": 128,
            },
        )
        ds.write_json(destination / "cold.start", {"at": 1.21})
    attempted = receipt(
        directory,
        case,
        entry,
        {"exit_code": None, "interrupted": True, "seconds": 0.0},
        "b" * 64,
        "a" * 64,
        6,
    )
    ds.write_json(directory / "receipt.json", attempted)
    row = assess_unit(directory, chosen, entry, attempted, "c" * 64, "a" * 64, 6)
    skip = ds.obj(_unavailable(root, row, entry))
    if skip["comparison"] != "SKIPPED":
        raise RuntimeError("Unexpected replay eligibility")
    return row


class MissingQueries(unittest.TestCase):
    def test_partial_and_absent_provider(self) -> None:
        for partial in (True, False):
            with self.subTest(partial=partial), tempfile.TemporaryDirectory() as tmp:
                row = _missing(Path(tmp), partial)
                self.assertEqual(row["validation"], "UNVERIFIED")
                self.assertEqual(row["execution"], "FAILED")
                self.assertIsNone(row["warm_median"])
                self.assertIsNone(row["error"])
                repeats = ds.obj(row["repeats"])
                self.assertEqual(len(repeats), 4)
                self.assertTrue(
                    all(not ds.obj(r)["returned"] for r in repeats.values())
                )
                self.assertEqual(
                    ds.obj(repeats["cold"])["cause"],
                    "interrupted during attempt"
                    if partial
                    else "not reached after interruption",
                )
                self.assertFalse(row["accepted"])

    def test_failed_must_stay_in_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            row = _missing(Path(tmp), False)
        sample = deepcopy(row)
        sample.update(
            group="other",
            error=0.01,
            seconds=0.1,
            warm_median=0.1,
            warm_mean=0.1,
            flags=[],
            execution="SUCCESS",
            validation="PASS",
            startup_seconds=0.3,
            binding_seconds=0.2,
            load_seconds=0.1,
            corrected=True,
            subsolves=4,
            metrics={
                "relative": [0.01],
                "absolute": [0.02],
                "norm": [2.0],
                "fluctuation_relative": [0.015],
                "weighted_ratio": 0.01,
                "times": [],
            },
        )
        for v in ds.obj(sample["repeats"]).values():
            ds.obj(v).update(
                returned=True,
                execution="SUCCESS",
                validation="PASS",
                seconds=0.1,
                stages={"assembly": 0.08},
                adapter_seconds=0.01,
                other_seconds=0.01,
                serialization_seconds=0.02,
            )
        baseline = [sample, {**sample, "group": row["group"]}]
        mixed = [sample, row]
        draws = resample(["all", "all"], seed=14, draws=100)
        table = cell(mixed, draws)
        self.assertEqual(ds.obj(table["pass"])["fraction"], 0.5)
        self.assertEqual(table["unverified"], 1)
        self.assertEqual(table["failed"], 1)
        self.assertEqual(table["misses"], 0)
        self.assertEqual(table["repeated_execution"], {"SUCCESS": 4, "FAILED": 4})
        self.assertEqual(ds.obj(table["error_mean"])["n"], 1)
        self.assertIsNone(ds.obj(table["error_mean"])["interval"])
        self.assertEqual(ds.obj(table["warm_mean_seconds"])["value"], 0.1)
        self.assertEqual(ds.obj(table["warm_mean_seconds"])["n"], 1)
        self.assertEqual(ds.obj(table["stage_mean_seconds"])["assembly"], 0.08)
        charges: ds.Record = {
            "dataset_seconds": 2.0,
            "training_seconds": 1.0,
            "calibration_seconds": 0.25,
        }
        cost = lifecycle(charges, "no_gate", table, cell(baseline, draws))
        self.assertIsNone(cost["costs"])
        self.assertIsNone(cost["crossing"])
        self.assertIn("Incomplete", ds.text(cost["reason"]))
        comparison = paired(mixed, baseline, draws)
        self.assertEqual(ds.obj(comparison["pass"])["n"], 2)
        self.assertEqual(ds.obj(comparison["error"])["n"], 1)
        self.assertEqual(ds.obj(comparison["subsolves"])["n"], 1)
        output = tables(
            {
                "cells": [
                    {
                        "family": "poisson",
                        "profile": "id",
                        "method": "no_gate",
                        **table,
                        "lifecycle": cost,
                    }
                ],
                "query_counts": list(COUNTS),
                "contrasts": [],
                "subgroups": [],
                "interventions": [],
            },
            mixed,
        )
        quality = flatten(output["quality"][0])
        self.assertEqual(quality["measured"], 1)
        self.assertEqual(quality["pass_denominator"], 2)
        self.assertEqual(quality["all_repeats_FAILED"], 4)
        self.assertTrue(
            all(output["cost"][0]["total_seconds_q" + str(n)] is None for n in COUNTS)
        )


if __name__ == "__main__":
    unittest.main()
