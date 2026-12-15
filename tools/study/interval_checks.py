"""Exercise full-size stratification and audit the meaning of reported costs."""

import unittest
from copy import deepcopy

import numpy as np

from scientific_solvers import dataset as ds
from study.crosscheck import Q, Values, Vectors, _cost, _paired, check_interval, indices
from study.export import flatten
from study.statistics import estimate, resample


def _csv(record: ds.Record) -> dict[str, str]:
    return {k: "" if v is None else str(v) for k, v in flatten(record).items()}


class Intervals(unittest.TestCase):
    def test_stratified_reduction_with_missing_values(self) -> None:
        labels = ["positive", "negative"] * 32
        raw = resample(labels, 20261222)
        alternate = indices(labels, 20261222)
        self.assertEqual(alternate.shape, (2000, 64))
        self.assertTrue(np.all(alternate[:, :32] % 2 == 1))
        self.assertTrue(np.all(alternate[:, 32:] % 2 == 0))
        self.assertTrue(np.array_equal(raw, alternate))
        observed: Values = [None if i == 16 else (i - 17) ** 3 / 13 for i in range(64)]
        for probability in (None, 0.5, 0.95):
            with self.subTest(q=probability):
                row = _csv(
                    {"metric": "quantity", **estimate(observed, raw, probability)}
                )
                self.assertEqual(row["n"], "63")
                self.assertLess(
                    check_interval(row, observed, alternate, probability), 1e-10
                )
                row["interval_low"] = str(float(row["interval_low"]) + 0.01)
                with self.assertRaisesRegex(ValueError, "Mismatch"):
                    check_interval(row, observed, alternate, probability)

    def test_empty_draws_and_missing_pairs(self) -> None:
        groups = ["all"] * 64
        raw = resample(groups, 99)
        chosen = indices(groups, 99)
        left: Values = [None] * 62 + [2.0, 3.0]
        right: Values = [1.0] * 63 + [None]
        empty: Values = [None] * 64
        for values in (left, _paired(left, right), empty):
            row = _csv({"metric": "difference", **estimate(values, raw)})
            self.assertLess(int(row["valid_draws"]), 2000)
            self.assertAlmostEqual(check_interval(row, values, chosen, None), 0.0)
            row["valid_draws"] = "2000"
            with self.assertRaisesRegex(ValueError, "coverage"):
                check_interval(row, values, chosen, None)
        self.assertEqual(_paired(left, right), [None] * 62 + [1.0, None])

    def test_sign_and_pair_count(self) -> None:
        groups = ["all"] * 64
        raw = resample(groups, 83)
        values: Values = [0.0] * 64
        values[-1] = -1.0
        row = _csv(
            {"metric": "pass", "direction": "inconclusive", **estimate(values, raw)}
        )
        self.assertEqual(float(row["value"]), -1 / 64)
        self.assertEqual(float(row["interval_high"]), 0.0)
        check_interval(row, values, indices(groups, 83), None)
        with self.assertRaisesRegex(ValueError, "conclusion"):
            check_interval({**row, "direction": "lower"}, values, raw, None)
        with self.assertRaisesRegex(ValueError, "count"):
            check_interval({**row, "n": "63"}, values, raw, None)


FEES: ds.Record = {
    "dataset_seconds": 2.0,
    "training_seconds": 1.0,
    "calibration_seconds": 1.0,
}


def _cost_inputs() -> tuple[dict[str, str], Vectors, Vectors]:
    # The first use costs 5 s vs 1 s. Each later query saves exactly 0.5 s.
    row = {
        "charges_data": "2",
        "charges_training": "1",
        "charges_calibration": "1",
        "first_total_seconds": "5",
        "warm_seconds": "0.25",
        "savings_per_query": "0.5",
        "crossing": "9",
        "both_meet_all": "True",
        "reason": "estimated crossover",
        **{"total_seconds_q" + str(n): str(5 + (n - 1) * 0.25) for n in Q},
    }
    method: Vectors = {
        "first": [900.0, 1100.0],
        "pass": [1.0, 1.0],
        "warm_mean_seconds": [0.25, 0.25],
    }
    ref = deepcopy(method)
    ref["warm_mean_seconds"] = [0.75, 0.75]
    return row, method, ref


class Lifecycle(unittest.TestCase):
    def test_first_integer_and_quality(self) -> None:
        row, method, ref = _cost_inputs()
        self.assertEqual(_cost("hybrid", row, method, ref, FEES, False), "qualified")
        for changed in ("8", "10"):
            with self.assertRaisesRegex(ValueError, "first integer"):
                _cost("hybrid", {**row, "crossing": changed}, method, ref, FEES, False)
        method["pass"][0] = 0.0
        with self.assertRaisesRegex(ValueError, "quality"):
            _cost("hybrid", row, method, ref, FEES, False)
        row["both_meet_all"] = "False"
        with self.assertRaisesRegex(ValueError, "interpretation"):
            _cost("hybrid", row, method, ref, FEES, False)
        row["reason"] = "arithmetic cost only"
        self.assertEqual(_cost("hybrid", row, method, ref, FEES, False), "arithmetic")

    def test_zero_savings_and_missing_projection(self) -> None:
        row, method, ref = _cost_inputs()
        ref["warm_mean_seconds"] = [0.25, 0.25]
        row.update(
            crossing="", reason="no sustained online saving", savings_per_query="0"
        )
        self.assertEqual(_cost("hybrid", row, method, ref, FEES, False), "no saving")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            _cost("hybrid", {**row, "crossing": "1"}, method, ref, FEES, False)
        for key in ("first", "warm_mean_seconds"):
            missing = deepcopy(ref)
            missing[key][0] = None
            with self.assertRaisesRegex(ValueError, "reintroduced"):
                _cost("hybrid", row, method, missing, FEES, False)
        suppressed = {k: v if k.startswith("charges_") else "" for k, v in row.items()}
        suppressed["reason"] = "Incomplete or discrepant worker data"
        self.assertEqual(
            _cost("hybrid", suppressed, method, ref, FEES, True), "suppressed"
        )


if __name__ == "__main__":
    unittest.main()
