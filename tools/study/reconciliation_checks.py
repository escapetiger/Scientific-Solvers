"""Cross-check replay quantities and the treatment of incomplete results."""

import unittest
from copy import deepcopy

from scientific_solvers import dataset as ds
from study.reconcile import _outcome, verify_cell


class ReportedCells(unittest.TestCase):
    def setUp(self) -> None:
        self.rows: list[ds.Record] = [
            {"execution": "SUCCESS", "validation": "PASS", "error": 0.01},
            {"execution": "SUCCESS", "validation": "FAIL", "error": 0.2},
            {"execution": "FAILED", "validation": "UNVERIFIED", "error": None},
        ]
        self.table: ds.Record = {
            "n": 3,
            "pass": {"count": 1, "denominator": 3, "fraction": 1 / 3},
            "misses": 1,
            "unverified": 1,
            "execution": {"SUCCESS": 2, "FAILED": 1},
            "failed": 1,
            "error_mean": {"n": 2, "value": 0.105},
            "error_median": {"n": 2, "value": 0.105},
            "error_p95": {"n": 2, "value": 0.1905},
            "worst": 0.2,
        }

    def test_partial_original_has_unchanged_denominator(self) -> None:
        outcome = verify_cell(self.table, self.rows, 1)
        self.assertEqual(outcome["measured"], 2)
        self.assertEqual(outcome["scheduled"], 3)
        self.assertEqual(outcome["replayed"], 2)
        self.assertEqual(outcome["passed"], 1)
        self.assertEqual(outcome["missed"], 1)
        self.assertEqual(outcome["unverified"], 1)
        with self.assertRaisesRegex(ValueError, "totals"):
            verify_cell(self.table, self.rows[:-1], 0)
        with self.assertRaisesRegex(ValueError, "totals"):
            verify_cell(self.table, self.rows, 2)

    def test_error_limits_and_missing_values(self) -> None:
        rows = deepcopy(self.rows)
        rows[0]["error"] = 0.0100000005
        verify_cell(self.table, rows, 1)
        rows[1]["error"] = 0.21000001
        with self.assertRaisesRegex(ValueError, "tolerance"):
            verify_cell(self.table, rows, 1)
        rows[1]["error"] = None
        with self.assertRaisesRegex(ValueError, "denominator"):
            verify_cell(self.table, rows, 1)
        changed = deepcopy(self.table)
        ds.obj(changed["error_p95"])["value"] = 0.19
        with self.assertRaisesRegex(ValueError, "tolerance"):
            verify_cell(changed, self.rows, 1)

    def test_missing_original_can_only_remain_missing(self) -> None:
        gap: ds.Record = {"comparison": "SKIPPED", "receipt_sha256": "a" * 64}
        self.assertEqual(_outcome(self.rows[-1], gap, gap), self.rows[-1])
        with self.assertRaisesRegex(ValueError, "replaced"):
            _outcome(self.rows[-1], self.rows[0], gap)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _outcome(self.rows[0], gap, None)

    def test_assignment_and_decision_drift(self) -> None:
        prior: ds.Record = {
            **self.rows[0],
            "unit": 211,
            "group": "group",
            "method": "hybrid",
            "family": "heat",
            "profile": "id",
            "intervention": None,
            "actions": ["CORRECT", "ACCEPT"],
            "field_sha256": "b" * 64,
        }
        result: ds.Record = {
            **prior,
            "issues": [],
            "field_max_abs": 0.0,
            "identical": True,
            "scalar_max_abs": 0.0,
        }
        self.assertEqual(_outcome(prior, result, None), result)
        for key, value in (
            ("unit", 212),
            ("actions", ["ACCEPT"]),
            ("validation", "FAIL"),
            ("execution", "FAILED"),
        ):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                _outcome(prior, {**result, key: value}, None)
        with self.assertRaisesRegex(ValueError, "discrepancy"):
            _outcome(prior, {**result, "field_sha256": "c" * 64}, None)
        with self.assertRaisesRegex(ValueError, "coverage"):
            _outcome(prior, {**result, "error": None}, None)


if __name__ == "__main__":
    unittest.main()
