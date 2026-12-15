"""Regression checks for analytic remeasurement, reporting and the offline kit."""

import json
import math
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scientific_solvers import dataset as ds
from scientific_solvers.development import groups
from scientific_solvers.physical_metrics import measure_physical
from scientific_solvers.transport_reference import projected_transport
from study.audit import _wave, delta, independent_error
from study.bundle import Entry, scan, write
from study.export import flatten
from study.replay import _difference, _unavailable
from study.resources import _role
from study.review import BASE, FREEZE, _comparison_tables, _files, coverage, preflight
from study.supplement import describe, positions, sensitivity
from study.unpack_kit import INDEX, PARTS, allowed, fingerprint, restore


def _fixture(root: Path, extra: tuple[Entry, ...] = ()) -> Path:
    entries: list[Entry] = list(extra)
    for key in PARTS:
        path = root / (key + ".md")
        path.write_text("Test payload " + key)
        entries.append(("docs/" + path.name, path, key, "fixture", fingerprint(path)))
    write(root / "pack", iter(entries), {"scope": "test"})
    return root / "pack/scientific-solvers-private.zip"


class KitChecks(unittest.TestCase):
    def test_interrupted_worker_directory_and_no_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "receipt.json"
            prefix = ".local/study-main-01"
            folder = prefix + "/units/000012"
            entry: ds.Record = {
                "unit": 12,
                "group": "g",
                "method": "no_gate",
                "intervention": None,
            }
            receipt: ds.Record = {
                "entry": entry,
                "worker_completed": False,
                "artifacts": {},
                "process": {"interrupted": True},
                "rows": [
                    {"repeat": k, "returned": False, "execution": "FAILED"}
                    for k in ("cold", "warm-1", "warm-2", "warm-3")
                ],
            }
            ds.write_json(source, receipt)
            archive = _fixture(
                root,
                (
                    (
                        folder + "/receipt.json",
                        source,
                        "F",
                        "fixture",
                        fingerprint(source),
                    ),
                ),
            )
            output = root / "restored"
            record = restore(archive, fingerprint(archive), output)
            self.assertEqual(record["empty_workers"], [folder + "/worker"])
            worker = output / folder / "worker"
            self.assertEqual(list(worker.iterdir()), [])
            item: ds.Record = {
                **entry,
                "profile": "id",
                "family": "heat",
                "execution": "FAILED",
                "validation": "UNVERIFIED",
                "flags": ["worker interrupted"],
                "error": None,
                "field_sha256": None,
                "repeats": {"warm-1": {"returned": False, "execution": "FAILED"}},
            }
            skipped = ds.obj(_unavailable(output / prefix, item, entry))
            self.assertEqual(skipped["comparison"], "SKIPPED")
            self.assertEqual(skipped["receipt_sha256"], fingerprint(source))
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                _unavailable(output / prefix, {**item, "error": 0.0}, entry)
            returned = {**item, "repeats": {"warm-1": {"returned": True}}}
            self.assertIsNone(_unavailable(output / prefix, returned, entry))
            worker.rmdir()
            with self.assertRaisesRegex(ValueError, "directory"):
                restore(archive, fingerprint(archive), output, check_tree=True)

    def test_reject_excess_directory_and_unexpected_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = _fixture(root)
            output = root / "copy"
            restore(archive, fingerprint(archive), output)
            target = output / "docs/A.md"
            target.chmod(0o700)
            with self.assertRaisesRegex(ValueError, "permissions"):
                restore(archive, fingerprint(archive), output, check_tree=True)
            target.chmod(0o600)
            (output / "extra").mkdir(mode=0o700)
            with self.assertRaisesRegex(ValueError, "directory"):
                restore(archive, fingerprint(archive), output, check_tree=True)

    def test_roundtrip_permissions_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            archive = _fixture(directory)
            digest = fingerprint(archive)
            output = directory / "restored"
            with self.assertRaisesRegex(ValueError, "Untrusted"):
                restore(archive, "0" * 64, output)
            self.assertFalse(output.exists())
            self.assertIs(restore(archive, digest)["copy_verified"], False)
            self.assertIs(restore(archive, digest, output)["copy_verified"], True)
            self.assertEqual(
                restore(archive, digest, output, check_tree=True)["files"], 6
            )
            with self.assertRaises(FileExistsError):
                restore(archive, digest, output)
            changed = output / "docs/A.md"
            self.assertEqual(stat.S_IMODE(changed.stat().st_mode), 0o600)
            changed.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "permissions"):
                restore(archive, digest, output, check_tree=True)
            changed.chmod(0o600)
            changed.write_text("Untrusted")
            with self.assertRaisesRegex(ValueError, "changed"):
                restore(archive, digest, output, check_tree=True)

    def test_unsafe_and_unrelated_paths(self) -> None:
        for bad in (
            "/tmp/x",
            "../other",
            "docs/./x",
            "docs//x",
            "docs/a/../x",
            "docs/\\host",
            "docs/.git/config",
            "docs/.env",
            "docs/test.docx",
            ".local/env/bin/python",
            ".local/s10-01/heat/final_id/index.json",
            ".local/s10-01/poisson/final_ood_geometry/value.json",
            ".local/s10-01/heat/unknown/index.json",
            ".local/s10-01/heat/train/arbitrary.json",
            ".local/s10-01/poisson/validation/normalization.json",
            ".local/s11-transport-01/unselected.pt",
            "C:/bad",
            "docs/a\r\n",
        ):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                allowed(bad)
        for good in (
            ".local/s10-01/complete.json",
            ".local/s10-01/poisson/train/normalization.json",
            ".local/s10-01/heat/validation/" + "f" * 64 + "-attempt-1.json",
            ".local/s10-01/transport/calibration/" + "4" * 64 + ".json",
            ".local/s11-transport-01/selected.pt",
        ):
            allowed(good)
        with self.assertRaises(PermissionError):
            _role("poisson", "final_id", {}, "0" * 64, "mock")

    def test_sensitive_plaintext(self) -> None:
        candidates = (b"BEGIN", b"PRIVATE KEY-----")
        for value in (
            b"-----" + b" ".join(candidates),
            b"ghp_" + b"X" * 40,
            b"/ho" + b"me/name/trace",
            b"api_key = " + b"x" * 16,
            b"not\x00text",
        ):
            with self.assertRaises(ValueError):
                scan("docs/fixture.md", value)
        scan("docs/fixture.md", b"Run on the registered CPU.")

    def test_modified_index_and_nonregular_member(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = _fixture(root)
            for problem in (
                "link",
                "size",
                "data",
                "role",
                "scope",
                "totals",
                "receipt",
                "duplicate",
            ):
                malicious = root / (problem + ".zip")
                with ZipFile(archive) as source, ZipFile(malicious, "x") as target:
                    for member in source.infolist():
                        body = source.read(member)
                        if member.filename == "docs/A.md":
                            if problem == "link":
                                member.external_attr = (stat.S_IFLNK | 0o600) << 16
                            if problem == "data":
                                body = body.replace(b"A", b"Z")
                        if member.filename == INDEX:
                            record = json.loads(body)
                            if problem == "size":
                                record["files"]["docs/A.md"]["bytes"] += 1
                            if problem == "scope":
                                record["official_labels"] = True
                            if problem == "role":
                                record["files"]["docs/A.md"]["part"] = "B"
                            if problem == "totals":
                                record["group_bytes"]["D"] += 1
                            if problem == "receipt":
                                record["official_receipt"] = "received"
                            body = ds.encode(record)
                            if problem == "duplicate":
                                body = b'{"official_labels":true,' + body[1:]
                        target.writestr(member, body)
                with self.subTest(problem=problem), self.assertRaises(ValueError):
                    restore(malicious, fingerprint(malicious))

    def test_missing_group_and_symbolic_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "a.txt"
            file.write_text("sample")
            link = root / "alias"
            link.symlink_to(file)
            with self.assertRaisesRegex(ValueError, "Missing deliverable"):
                write(
                    root / "bad", iter([("docs/a.txt", file, "A", "fixture", None)]), {}
                )
            with self.assertRaisesRegex(ValueError, "source type"):
                write(
                    root / "linked",
                    iter([("docs/a.txt", link, "A", "fixture", None)]),
                    {},
                )


class AnalyticChecks(unittest.TestCase):
    def test_frequency_load(self) -> None:
        vertices = np.array(
            [
                [[0.0, 0.0], [1 / 32, 0], [1 / 32, 1 / 32]],
                [[0.25, 0.5], [0.25, 0.5 + 1 / 32], [0.25 + 1 / 32, 0.5]],
            ]
        )
        x, w = np.polynomial.legendre.leggauss(10)
        s: Any
        u: Any
        s, u = np.meshgrid((x + 1) / 2, (x + 1) / 2)
        bary = np.stack([(1 - s) * (1 - u), s, (1 - s) * u], axis=-1).reshape(-1, 3)
        samples = vertices.transpose(0, 2, 1) @ bary.T
        for sign in (-1, 1):
            values = np.cos(math.pi * (2 * samples[:, 0] + sign * samples[:, 1]))
            weights = (np.outer(w, w) * (1 - s) / 4).ravel()
            target = (values * weights) @ bary
            np.testing.assert_allclose(
                _wave(vertices, 2, sign), target, rtol=0.0, atol=1e-14
            )
        with self.assertRaises(ValueError):
            _wave(vertices * 2, 2, 1)

    def test_triangle_mass_and_load_checkpoints(self) -> None:
        roster = groups("integration")
        coordinates = [[j / 32, i / 32] for i in range(33) for j in range(33)]
        triangles = []
        for i in range(32):
            for j in range(32):
                k = 33 * i + j
                triangles.extend([[k, k + 1, k + 34], [k, k + 34, k + 33]])
        values = [math.sin(3 * x) * math.cos(4 * y) + 0.1 for x, y in coordinates]
        for g in roster[:12]:
            if g["benchmark"] not in ("heat", "poisson"):
                continue
            times = ds.TIMES if g["benchmark"] == "heat" else []
            field: ds.Record = {
                "times": times,
                "values": [values] * (len(times) or 1),
                "coordinates": coordinates,
                "triangles": triangles,
            }
            self._compare(g, field)

    def _compare(self, g: ds.Record, field: ds.Record) -> None:
        measured = measure_physical(ds.text(g["benchmark"]), ds.parameters(g), field)
        new = independent_error(g, field)
        for k, v in new.items():
            self.assertLess(delta(v, measured[k], k), 1e-10)

    def test_sine_projection_both_directions(self) -> None:
        for g in groups("integration"):
            if g["benchmark"] != "transport":
                continue
            _, field = projected_transport(ds.parameters(g))
            self._compare(g, {k: field[k] for k in ("edges", "times", "values")})
        with self.assertRaises(ValueError):
            delta([1.0], [1.0 + 1e-7], "scalar")


class CoverageChecks(unittest.TestCase):
    def test_requirements_have_separate_evidence(self) -> None:
        info = preflight(Path.cwd())
        self.assertEqual(info["freeze_sha256"], FREEZE)
        self.assertEqual(len(info["review_subjects"]), 24)
        self.assertEqual(len(info["requirements"]), 12)
        self.assertEqual(list(info["private_evidence"]), info["formal_open"])
        self.assertEqual(info["requirements"]["R05"]["formal_open"], ["S25", "S26"])
        self.assertEqual(info["requirements"]["R07"]["formal_open"], [])

    def test_table_drift_causes_a_failure(self) -> None:
        original = Path.read_text

        def altered(p: Path, *args: Any, **kwargs: Any) -> str:
            data = original(p, *args, **kwargs)
            if p.name == "requirements.md":
                return data.replace(
                    "S03, S04, S15, S18, S23, S29", "S03, S04, S15, S18, S23"
                )
            return data

        with (
            patch.object(Path, "read_text", altered),
            self.assertRaisesRegex(ValueError, "R01"),
        ):
            coverage(Path.cwd())

    def test_evidence_paths_are_scoped_and_hashed(self) -> None:
        _files(Path.cwd(), BASE, {"freeze.json": FREEZE})
        with self.assertRaisesRegex(ValueError, "Stale"):
            _files(Path.cwd(), BASE, {"freeze.json": "0" * 64})
        with self.assertRaisesRegex(ValueError, "unsafe"):
            _files(Path.cwd(), BASE, {"../freeze.json": FREEZE})


class SupplementChecks(unittest.TestCase):
    def test_positions_ignore_missing_returns(self) -> None:
        def entry(valid: bool, value: float) -> ds.Record:
            return {
                "repeats": {
                    "warm-1": {"returned": valid, "seconds": value if valid else None},
                    "warm-2": {"returned": False, "seconds": None},
                    "warm-3": {"returned": True, "seconds": value},
                }
            }

        self.assertEqual(
            positions([entry(True, 0.125), entry(False, 0.25)]),
            [
                {"repeat": "warm-1", "n": 1, "median_ms": 125.0},
                {"repeat": "warm-2", "n": 0, "median_ms": None},
                {"repeat": "warm-3", "n": 2, "median_ms": 187.5},
            ],
        )

    def test_same_query_and_different_field(self) -> None:
        base: ds.Record = {
            "group": "g1",
            "error": 0.125,
            "field_sha256": "a" * 64,
            "validation": "FAIL",
            "direct": False,
            "corrected": False,
            "fallback": False,
            "repeats": {
                f"warm-{i}": {"returned": True, "seconds": 0.25} for i in range(1, 4)
            },
        }
        passed: ds.Record = {
            **base,
            "error": 0.0,
            "validation": "PASS",
            "field_sha256": "b" * 64,
        }
        block: dict[str, list[ds.Record]] = {
            "classical": [passed],
            "corrected": [passed],
            "neural": [base],
            "hybrid": [{**passed, "direct": True}],
        }
        self.assertEqual(
            describe(block)["on_neural_misses"],
            {
                "hybrid_passes": 1,
                "direct": 1,
                "direct_with_changed_fields": 1,
                "corrected": 0,
                "fallback": 0,
            },
        )
        block["hybrid"][0]["field_sha256"] = base["field_sha256"]
        self.assertEqual(
            ds.obj(describe(block)["on_neural_misses"])["direct_with_changed_fields"], 0
        )
        block["hybrid"][0]["group"] = "g2"
        with self.assertRaisesRegex(ValueError, "pairing"):
            describe(block)
        with self.assertRaisesRegex(ValueError, "pairing"):
            describe({name: [passed, passed] for name in block})

    def test_crossing_at_fixed_premium(self) -> None:
        initial: ds.Record = {"first_total_seconds": 1.0}
        cost: ds.Record = {
            "first_total_seconds": 10.0,
            "both_meet_all": True,
            "savings_per_query": 0.25,
            "crossing": 37,
        }
        effect: ds.Record = {"value": -0.25, "interval": [-0.5, 0.125]}
        record = ds.obj(sensitivity(initial, cost, effect))
        self.assertEqual(record["crossing"], 37)
        self.assertEqual(
            record["scenarios"],
            [
                {"saving_seconds": 0.5, "crossing": 19},
                {"saving_seconds": -0.125, "crossing": None},
            ],
        )
        self.assertIsNone(
            sensitivity(initial, {**cost, "both_meet_all": False}, effect)
        )
        self.assertIsNone(sensitivity(initial, {**cost, "crossing": None}, effect))
        with self.assertRaisesRegex(ValueError, "timing contrast"):
            sensitivity(initial, cost, {**effect, "value": 0.25})
        with self.assertRaisesRegex(ValueError, "projected crossover"):
            sensitivity(initial, {**cost, "crossing": 36}, effect)


class ReportingChecks(unittest.TestCase):
    def test_population_and_publication_agreement(self) -> None:
        root = Path.cwd()
        checked = json.loads((root / BASE / "reconciliation.json").read_bytes())[
            "cells"
        ]
        outcomes = _comparison_tables(root, checked)
        self.assertEqual(len(outcomes["by_method"]), 4)
        self.assertEqual(outcomes["by_method"]["hybrid"]["scheduled"], 768)
        old = Path.read_text

        def transcribed(p: Path, *args: Any, **kwargs: Any) -> str:
            body = old(p, *args, **kwargs)
            if p.name == "final-research.md":
                return body.replace(
                    "| ID | Classical | 64/64 |", "| ID | Classical | 63/64 |", 1
                )
            return body

        with (
            patch.object(Path, "read_text", transcribed),
            self.assertRaisesRegex(ValueError, "report row"),
        ):
            _comparison_tables(root, checked)
        checked["heat/id/cold_correction"]["skipped"] = 0
        with self.assertRaisesRegex(ValueError, "Reconciliation"):
            _comparison_tables(root, checked)

    def test_column_names_and_empty_rates(self) -> None:
        self.assertEqual(
            flatten(
                {
                    "miss": {"wilson": None},
                    "score": {"interval": [1, 2]},
                    "actions": ["CORRECT", "ACCEPT"],
                }
            ),
            {
                "miss_wilson_low": None,
                "miss_wilson_high": None,
                "score_interval_low": 1,
                "score_interval_high": 2,
                "actions": "CORRECT | ACCEPT",
            },
        )
        with self.assertRaises(ValueError):
            flatten({"a_b": 1, "a": {"b": 2}})

    def test_tolerance_cannot_change_a_decision(self) -> None:
        base: ds.Record = {
            "execution": "SUCCESS",
            "actions": ["ACCEPT"],
            "runtime": "PASS",
            "validation": "PASS",
            "intervention": None,
            "accepted": True,
            "direct": True,
            "corrected": False,
            "fallback": False,
            "field_sha256": "a" * 64,
            "unit": 0,
            "family": "heat",
            "method": "hybrid",
            "profile": "id",
            "group": "x",
            "error": 0.05,
            "seconds": 0.1,
        }
        new = {**base, "error": 0.05000000000001, "validation": "FAIL"}
        result = _difference(base, new, Path("unused"), {"field": {}})
        self.assertEqual(result["issues"], ["validation"])


if __name__ == "__main__":
    unittest.main()
