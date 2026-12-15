"""Run with the research environment and PYTHONPATH=src:tools."""

import tempfile
import unittest
from collections import Counter
from compression import zstd
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import verify_binding
from scientific_solvers.development import REPEATS
from scientific_solvers.physical_metrics import grade
from study import driver, protocol
from study.evaluate import compare_fields, unpack
from study.sandbox import CONTRACTS, read, request
from study.statistics import cell, crossing, estimate, lifecycle, paired, resample


class Allocation(unittest.TestCase):
    def test_denial_and_disjoint_order(self) -> None:
        probe = protocol.access_probe()
        self.assertEqual(len(ds.items(probe["requests"])), 12)
        self.assertEqual(probe["opened_test_labels"], 0)
        self.assertIs(probe["release"], False)
        pool, plan = protocol.design(False)
        self.assertEqual(len({g["group_id"] for g in pool}), 768)
        self.assertEqual([x["unit"] for x in plan], list(range(6180)))
        self.assertEqual(Counter(x["intervention"] for x in plan)[None], 6144)
        counts = Counter((x["group"], x["method"]) for x in plan[:6144])
        self.assertEqual(set(counts.values()), {1})
        for i, g in enumerate(pool):
            entries = plan[8 * i : 8 * (i + 1)]
            self.assertEqual({e["group"] for e in entries}, {g["group_id"]})
            self.assertEqual(len({e["method"] for e in entries}), 8)
        bad = {**pool[0], "purpose": "final_id"}
        with self.assertRaises(PermissionError):
            request(bad, "classical", None)
        with self.assertRaises(PermissionError):
            request({**pool[0], "index": 1}, "classical", None)

    def test_seal_and_order_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups, plan = protocol.design(True)
            for k, v in (("groups", groups), ("plan", plan)):
                ds.write_json(root / (k + ".json"), v)
            policy = verify_binding(CONTRACTS)
            hdr = {
                "version": protocol.VERSION,
                "scope": "pilot",
                "final_access": False,
                "access": protocol.access_probe(),
                "policy_sha256": policy,
                "software": protocol.sources(pilot=True),
                "environment": {},
                "plan_sha256": protocol.sha(root / "plan.json"),
                "groups_sha256": protocol.sha(root / "groups.json"),
            }
            digest = driver._publish(root / "freeze.json", hdr)
            self.assertEqual(
                protocol.verify(root, digest, host_required=False)[2], plan
            )
            wrong = ("0" if digest[0] != "0" else "1") + digest[1:]
            with self.assertRaisesRegex(ValueError, "Untrusted"):
                protocol.verify(root, wrong, host_required=False)
            (root / "plan.json").write_bytes(ds.encode(plan[::-1]))
            with self.assertRaisesRegex(ValueError, "assignment order"):
                protocol.verify(root, digest, host_required=False)

    def test_foreign_paths(self) -> None:
        for path in ("..", "name", "study-../x", "/tmp/study-q"):
            with self.assertRaises(ValueError):
                protocol.private_root(path)

    def test_interruption_is_never_retried(self) -> None:
        g, plan = protocol.design(True)
        digest = "d" * 64
        header: ds.Record = {
            "environment": {"pinned_cpu": 0},
            "limits": {"wall_seconds": 120, "bytes": 4096},
            "scope": "pilot",
            "policy_sha256": "a" * 64,
            "attempts": 4,
            "software": {},
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(driver, "verify", return_value=(header, g[:1], plan[:1])),
            patch.object(driver, "sources", return_value={}),
            patch.object(driver, "run_worker") as worker,
        ):
            root = Path(tmp)
            folder = root / "units/000000"
            (folder / "worker").mkdir(parents=True)
            ds.write_json(folder / "worker/cold.start", {"at": 1.0})
            with self.assertRaises(FileExistsError):
                driver.dispatch(root, digest)
            result = driver.dispatch(root, digest, resume=True)
            worker.assert_not_called()
            self.assertEqual(result["statuses"], {"FAILED": 4})
            self.assertEqual(result["interruptions"], 1)
            case = request(g[0], ds.text(plan[0]["method"]), None)
            _, receipt = driver.verify_unit(folder, plan[0], case, digest)
            self.assertEqual(
                [r["repeat"] for r in ds.rows(receipt["rows"])], list(REPEATS)
            )
            with self.assertRaises(FileExistsError):
                driver.dispatch(root, digest, resume=True)
            with self.assertRaisesRegex(ValueError, "Damaged"):
                driver.verify_unit(folder, plan[0], case, "0" * 64)
            (folder / "worker/cold.start").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                driver.verify_unit(folder, plan[0], case, digest)

    def test_corrupt_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = ds.encode({"execution": {"status": "FAILED"}, "wall_seconds": 0.5})
            buf = zstd.compress(raw)
            path = root / "sample.json.zst"
            path.write_bytes(buf)
            end = root / "sample.end"
            ds.write_json(
                end,
                {
                    "execution": "FAILED",
                    "query_seconds": 0.5,
                    "bytes": len(buf),
                    "sha256": ds.digest(buf),
                    "raw_sha256": ds.digest(raw),
                },
            )
            self.assertEqual(ds.encode(unpack(root, "sample")), raw)
            path.write_bytes(buf[:-1])
            with self.assertRaisesRegex(ValueError, "Compressed"):
                unpack(root, "sample")
            path.write_bytes(buf)
            end.write_bytes(ds.encode({**read(end), "raw_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "Decompressed"):
                unpack(root, "sample")


class Statistics(unittest.TestCase):
    def test_strata(self) -> None:
        tags = ["b", "a", "b", "a", "b"]
        draws = resample(tags, 11, 101)
        np.testing.assert_array_equal(draws, resample(tags, 11, 101))
        self.assertTrue(np.all((draws % 2).sum(axis=1) == 2))
        self.assertGreater(len(np.unique(draws, axis=0)), 1)
        self.assertEqual(estimate([None] * 5, draws)["valid_draws"], 0)
        few = estimate([None, 1.0, None, None, None], draws)
        self.assertIsNone(few["interval"])
        self.assertEqual(few["value"], 1.0)
        self.assertLess(ds.integer(few["valid_draws"]), 101)
        with self.assertRaises(ValueError):
            estimate([float("inf")] * 5, draws)

    def test_pairing(self) -> None:
        a: list[ds.Record] = [
            {"group": str(i), "error": float(i), "validation": "PASS"}
            for i in range(10)
        ]
        b: list[ds.Record] = [{**x, "error": float(i + 1)} for i, x in enumerate(a)]
        b[0].update(error=None, validation="UNVERIFIED")
        indices = resample(["a"] * 10, 8)
        result = paired(a, b, indices)
        self.assertEqual(ds.obj(result["pass"])["value"], 0.1)
        self.assertEqual(ds.obj(result["error"])["interval"], [-1.0, -1.0])
        self.assertEqual(ds.obj(result["error"])["n"], 9)
        self.assertEqual(ds.obj(result["directions"])["error"], "lower")
        self.assertEqual(ds.obj(result["directions"])["pass"], "inconclusive")
        with self.assertRaises(ValueError):
            paired(a, b[::-1], indices)
        with self.assertRaises(ValueError):
            cell([a[0], a[0]], indices)

    def test_charges(self) -> None:
        self.assertIsNone(crossing(3.0, 0.0))
        self.assertIsNone(crossing(-3.0, 1.0))
        self.assertEqual(crossing(1.0, -0.125), 9)
        self.assertEqual(crossing(1.01, -0.125), 10)
        self.assertEqual(crossing(-1.0, -0.125), 1)
        data: ds.Record = {
            "dataset_seconds": 2.0,
            "training_seconds": 3.0,
            "calibration_seconds": 1.0,
        }
        base: ds.Record = {
            "n": 2,
            "warm_mean_seconds": {"n": 2, "value": 2.0},
            "pass": {"fraction": 1.0},
            "first_use_seconds_mean": 3.0,
            "discrepancies": 0,
        }
        cheaper: ds.Record = {
            **base,
            "warm_mean_seconds": {"n": 2, "value": 1.0},
            "pass": {"fraction": 0.5},
        }
        hybrid = lifecycle(data, "hybrid", cheaper, base)
        self.assertEqual(hybrid["crossing"], 7)
        self.assertIs(hybrid["both_meet_all"], False)
        self.assertEqual(hybrid["reason"], "arithmetic cost only")
        self.assertEqual(lifecycle(data, "neural", cheaper, base)["crossing"], 6)
        cheaper["discrepancies"] = 1
        self.assertIsNone(lifecycle(data, "hybrid", cheaper, base)["costs"])

    def test_field_and_status(self) -> None:
        a = {"values": [[1.0, 0.0]], "times": []}
        self.assertTrue(compare_fields(a, {**a, "values": [[1 + 1e-8, 1e-10]]})[0])
        self.assertFalse(compare_fields(a, {**a, "values": [[1.0, 1.01e-10]]})[0])
        self.assertFalse(compare_fields(a, {**a, "times": [0.0]})[0])
        self.assertEqual(grade("poisson", {"relative": [None]}, 0.05), "UNVERIFIED")
        self.assertEqual(
            grade("heat", {"relative": [0.2, 0.05, 0.05, 0.05]}, 0.05), "PASS"
        )
        self.assertEqual(
            grade("heat", {"relative": [0.0, None, 0.051, 0.03]}, 0.05), "FAIL"
        )


if __name__ == "__main__":
    unittest.main()
