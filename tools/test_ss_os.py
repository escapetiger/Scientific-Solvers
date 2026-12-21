"""All state transitions use disposable workspaces and synthetic evidence."""

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ss_os import study
from ss_os.cli import execute, parser
from ss_os.ledger import Ledger
from ss_os.plan import CARDS, PLAN, STATUS, Plan, file_hash
from ss_os.views import brief, cover, reports, status

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        plan = Plan(ROOT)
        for f in {PLAN, *(f for t in plan.tasks.values() for f in t["reads"])}:
            dest = self.root / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, dest)
        (self.root / "docs/tasks").mkdir(exist_ok=True)
        self.db = Ledger(Plan(self.root))
        self.sequence = 0

    def put(self, relative: str, data: str) -> str:
        p = self.root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        return relative

    def proof(self, n: str, data: str = "synthetic") -> str:
        self.sequence += 1
        return self.put(f"research/evidence/{n}/{self.sequence}.txt", data)

    def start(self, n: str, auth: str | None = "fixture only") -> None:
        keys = self.db.plan.links(n)
        manifests = {key: f"manifests/{n}-{key}.txt" for key in keys}
        self.db.record(
            n,
            "start",
            by="solo",
            budget="1 min",
            outputs=[f"{n}.txt", *(manifests[k] for k, g in keys.items() if g[0] == n)],
            inputs=[manifests[k] for k, g in keys.items() if g[0] != n],
            authority=auth,
        )
        self.put(f"{n}.txt", "result")
        if keys:
            for k, f in manifests.items():
                self.put(f, k)
            self.put(
                f"research/interfaces/{n}.json",
                json.dumps(manifests),
            )

    def result(
        self,
        n: str,
        outcome: str = "PASS",
        token: str | None = None,
        command: str = "check",
        checks: list[str] | None = None,
        code: int | None = 0,
    ) -> str:
        file = self.proof(n)
        self.db.record(
            n,
            "evidence",
            begin=token or self.db.snapshot(n),
            checks=checks or list(self.db.checks(n)),
            result=outcome,
            exit_code=code,
            command=command,
            file=file,
            claim="synthetic observation",
        )
        return file

    def accept(
        self, n: str, subject: str | None = None, approval: str = "fixture only"
    ) -> None:
        subject = subject or self.db.work[n].subject
        f = self.proof(
            n, f"Subject: {subject}\nChecked test fixtures.\nVerdict: accept\n"
        )
        self.db.record(
            n, "accept", subject=subject, by="solo", approval=approval, file=f
        )

    def complete(self, n: str) -> None:
        self.start(n)
        self.result(n)
        self.db.record(n, "submit")
        self.accept(n)

    def cli(self, *argv: str) -> tuple[int, str]:
        result = io.StringIO()
        with redirect_stdout(result):
            code = execute(self.root, parser().parse_args(argv))
        return code, result.getvalue()

    def test_solo_queue_and_resume(self) -> None:
        self.assertEqual(self.db.queue(), ["S01"])
        self.assertIn("0/96", status(self.db))
        self.assertIn("C3", brief(self.db, "S01"))
        with self.assertRaisesRegex(ValueError, "waiting"):
            self.start("S02")
        self.complete("S01")
        self.assertEqual(self.db.queue(), ["S02", "S04"])
        self.start("S02")
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.start("S04")
        self.db.record("S02", "note", reason="resume later")
        self.db = Ledger(self.db.plan)
        self.assertIn("resume later", brief(self.db, "S02"))
        self.db.record("S02", "block", reason="missing reference")
        self.assertEqual(self.db.queue(), ["S04"])
        self.start("S02")
        self.assertEqual(self.db.busy, "S02")

    def test_all_stages_then_transitive_staleness(self) -> None:
        for gate, info in self.db.plan.gates.items():
            self.assertFalse(cover(self.db, gate)[1])
            for name in info["tasks"]:
                self.complete(name)
            self.assertTrue(cover(self.db, gate)[1])
        self.db = Ledger(self.db.plan)
        self.assertEqual(len(self.db.good), 32)
        self.assertTrue(
            all(self.db.overlap(k) == "PASS" for k in self.db.plan.interfaces)
        )
        reports(self.db, True)
        self.assertEqual(self.cli("validate")[0], 0)
        self.put("S05.txt", "changed")
        self.db = Ledger(self.db.plan)
        self.assertEqual(self.db.queue()[0], "S05")
        self.assertIn("S32", self.db.stale)
        self.assertIn("S06", self.db.good)
        self.assertEqual(self.cli("cover", "G3")[0], 1)
        self.db.record("S05", "reopen", reason="changed output")
        self.complete("S05")
        self.assertIn("S08", self.db.stale)
        self.assertEqual(self.db.queue()[0], "S08")

    def test_reject_stale_begin_and_partial_coverage(self) -> None:
        self.start("S01")
        token = self.db.snapshot("S01")
        self.put("S01.txt", "amended")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.result("S01", token=token)
        with self.assertRaisesRegex(ValueError, "unknown check"):
            self.result("S01", checks=["C7"])
        self.result("S01", checks=["C1"])
        with self.assertRaisesRegex(ValueError, "missing evidence"):
            self.db.record("S01", "submit")
        self.put("S01.txt", "another revision")
        self.result("S01", checks=["C2", "C3"])
        with self.assertRaisesRegex(ValueError, "stale"):
            self.db.record("S01", "submit")

    def test_skipped_and_failed_checks_cannot_be_hidden(self) -> None:
        self.start("S01")
        with self.assertRaisesRegex(ValueError, "exit code zero"):
            self.result("S01", code=1)
        for verdict in ("SKIPPED", "FAIL", "NOT RUN"):
            self.result("S01", verdict, code=None if verdict == "NOT RUN" else 1)
            self.result("S01", command="unrelated")
            with self.assertRaisesRegex(ValueError, "unresolved"):
                self.db.record("S01", "submit")
        self.result("S01")
        self.db.record("S01", "submit")
        with self.assertRaisesRegex(ValueError, "wrong review"):
            self.accept("S01", "b" * 64)
        with self.assertRaisesRegex(ValueError, "approval"):
            self.accept("S01", approval=" ")
        self.db.record("S01", "return", reason="missing check detail")
        with self.assertRaisesRegex(ValueError, "missing evidence"):
            self.db.record("S01", "submit")

    def test_binding_of_evidence_approval_and_references(self) -> None:
        self.start("S01")
        evidence = self.result("S01")
        self.db.record("S01", "submit")
        self.put(evidence, "changed")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.accept("S01")
        self.put(evidence, "synthetic")
        with self.assertRaisesRegex(ValueError, "Verdict"):
            self.db.record(
                "S01",
                "accept",
                subject=self.db.work["S01"].subject,
                by="solo",
                approval="fixture",
                file=self.proof("S01", "wrong report"),
            )
        self.accept("S01")
        seal = self.db.work["S01"].accepted
        self.assertEqual(seal["review_mode"], "self")
        self.put(seal["file"], "changed")
        self.assertIn("S01", Ledger(self.db.plan).stale)
        with self.assertRaisesRegex(ValueError, "historical"):
            self.db.validate_history()

    def test_changed_task_and_reference_invalidate_acceptance(self) -> None:
        self.complete("S01")
        original = (self.root / PLAN).read_text()
        self.put(PLAN, original.replace("Project terms", "Revised terms"))
        self.assertIn("S01", Ledger(Plan(self.root)).stale)
        self.put(PLAN, original)
        self.put("docs/references/sources.md", "changed")
        self.assertIn("S01", Ledger(Plan(self.root)).stale)

    def test_archived_snapshots_only_apply_to_the_reviewed_journal(self) -> None:
        self.complete("S01")
        original = self.root / "S01.txt"
        archived = {"S01.txt": file_hash(original)}
        original.write_text("changed", encoding="utf-8")
        self.assertIn("S01", Ledger(self.db.plan).stale)
        # Simulate the recorded prefix only inside this disposable fixture.
        from unittest.mock import patch

        with (
            patch.object(study, "LAST_EVENT", len(self.db.events)),
            patch.object(study, "JOURNAL", self.db.head),
            patch.object(study, "source_hashes", return_value=archived),
        ):
            db = Ledger(self.db.plan)
            self.assertNotIn("S01", db.stale)
            db.record("S01", "reopen", reason="Reproduce under current inputs")
            self.db = Ledger(self.db.plan)
            self.start("S01")
            before = self.db.snapshot("S01")
            original.write_text("latest", encoding="utf-8")
            self.assertNotEqual(before, self.db.snapshot("S01"))

    def test_interface_agreement_and_authority(self) -> None:
        for i in range(1, 10):
            self.complete(f"S{i:02}")
        with self.assertRaisesRegex(ValueError, "authority"):
            self.start("S10", auth=None)
        self.start("S10")
        values = self.db.plan.interface("S10")
        self.put(values["heat_reference"], "wrong manifest")
        self.assertEqual(self.db.overlap("heat_reference"), "MISMATCH")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.db.snapshot("S10")
        self.put("research/interfaces/S10.json", '{"x":"1","x":"2"}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.db.snapshot("S10")

    def test_active_work_pauses_when_parent_is_stale(self) -> None:
        self.complete("S01")
        self.start("S02")
        self.put("S01.txt", "revised")
        self.assertIn("block S02", self.cli("next")[1])
        self.cli("block", "S02", "--reason", "parent needs repair")
        self.assertIn("reopen S01", self.cli("next")[1])

    def test_malformed_plan(self) -> None:
        source = (self.root / PLAN).read_text()
        for old, new in (
            ('needs = ["S01"]', 'needs = ["S02"]'),
            ("days = 2", "days = 1"),
            ('"S31","S32"', '"S31"'),
            ('["S05", "S08"', '["S11", "S08"'),
        ):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.put(PLAN, source.replace(old, new, 1))
                Plan(self.root)

    def test_paths_and_event_integrity(self) -> None:
        (self.root / "link").symlink_to(self.root / "docs", target_is_directory=True)
        for f in (
            "../escape",
            "/tmp/x",
            ".local/model",
            "link/STATUS.md",
            STATUS,
            CARDS,
        ):
            with self.subTest(f=f), self.assertRaises(ValueError):
                self.db.record(
                    "S01", "start", by="solo", budget="1h", outputs=[f], inputs=[]
                )
        self.start("S01")
        first = self.root / "research/runs/000001.json"
        first.write_text(first.read_text().replace("solo", "other"))
        with self.assertRaisesRegex(ValueError, "broken event"):
            Ledger(self.db.plan)

    def test_concurrent_writer_cannot_overwrite(self) -> None:
        other = Ledger(self.db.plan)
        self.start("S01")
        with self.assertRaises(FileExistsError):
            other.record("S01", "block", reason="late")
        self.assertEqual(Ledger(self.db.plan).busy, "S01")

    def test_context_checker_tracks_s_cards(self) -> None:
        reports(self.db, True)
        checker = ROOT / "scripts/check_context.py"

        def inspect() -> tuple[int, list[str]]:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(checker),
                    "--root",
                    str(self.root),
                    "--json",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            response = json.loads(result.stdout)
            return response["task_cards"], response["errors"]

        original = (self.root / CARDS).read_text()
        # This small workspace omits unrelated site pages. Check card diagnostics separately.
        count, errors = inspect()
        self.assertEqual(count, 32)
        self.put("docs/tasks/T099-obsolete.md", "outdated")
        self.assertIn(
            "Retired task card in active queue: T099-obsolete.md", inspect()[1]
        )
        self.assertFalse(
            any("Generated task" in e or e.startswith("S01:") for e in errors)
        )
        self.put(
            CARDS,
            original.replace("## S02", "## S01")
            .replace("Progress: Not started", "Progress: unknown", 1)
            .replace("Handoff — Pending.", "", 1),
        )
        count, errors = inspect()
        self.assertIn(
            "Generated task IDs or order differ from research/plan.toml.", errors
        )
        self.assertIn("S01: missing or invalid task progress.", errors)
        self.assertIn("S01: missing handoff.", errors)
        self.put(CARDS, original.partition("## S01")[0])
        self.assertEqual(inspect()[0], 0)
        self.assertIn(
            "Generated task IDs or order differ from research/plan.toml.", inspect()[1]
        )

    def test_delegated_review_preserves_evidence_and_routes_next_work(self) -> None:
        self.cli(
            "start", "S01", "--by", "codex", "--budget", "1h", "--output", "S01.txt"
        )
        self.put("S01.txt", "fixture")
        self.db = Ledger(self.db.plan)
        self.result("S01")
        subject = self.cli("submit", "S01")[1].split("Subject: ")[1].strip()
        self.assertIn("internal review", self.cli("context", "blockers", "S01")[1])
        review = self.proof("S01", f"Subject: {subject}\nVerdict: accept")
        options = ("--subject", subject, "--review", review, "--delegated", "--by")
        with self.assertRaisesRegex(ValueError, "must be codex"):
            self.cli("accept", "S01", *options, "owner")
        self.put(review, f"Subject: {subject}\nVerdict: return")
        with self.assertRaisesRegex(ValueError, "Verdict"):
            self.cli("accept", "S01", *options, "codex")
        self.put(review, f"Subject: {subject}\nVerdict: accept")
        self.put("S01.txt", "changed after review")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.cli("accept", "S01", *options, "codex")
        self.put("S01.txt", "fixture")
        self.assertIn("start S02", self.cli("accept", "S01", *options, "codex")[1])
        db = Ledger(self.db.plan)
        self.assertEqual(db.good, {"S01"})
        self.assertEqual(db.work["S01"].accepted["review_mode"], "self")
        self.assertIn("delegation", db.work["S01"].accepted["approval"])
        self.assertEqual(self.cli("validate")[0], 0)

    def test_cli_and_generated_views(self) -> None:
        self.assertIn("start S01", self.cli("next")[1])
        self.assertIn("C1", self.cli("context", "build", "S01")[1])
        self.assertEqual(self.cli("overlap")[0], 1)
        self.assertEqual(self.cli("status", "--write")[0], 0)
        self.assertEqual(self.cli("validate")[0], 0)
        self.assertEqual(
            self.cli(
                "start", "S01", "--by", "solo", "--budget", "1h", "--output", "demo.txt"
            )[0],
            0,
        )
        self.put("demo.txt", "fixture")
        token = self.cli("begin", "S01")[1].strip()
        self.cli(
            "evidence",
            "S01",
            "--check",
            "C1",
            "--check",
            "C2",
            "--check",
            "C3",
            "--result",
            "PASS",
            "--exit-code",
            "0",
            "--file",
            self.proof("S01"),
            "--begin",
            token,
            "--command",
            "manual fixture",
            "--claim",
            "synthetic",
        )
        subject = self.cli("submit", "S01")[1].split("Subject: ")[1].strip()
        report = self.proof("S01", f"Subject: {subject}\nVerdict: accept")
        self.cli(
            "accept",
            "S01",
            "--subject",
            subject,
            "--review",
            report,
            "--by",
            "solo",
            "--approval",
            "fixture",
        )
        self.assertIn("1/32", self.cli("status")[1])
        self.assertIn("S02", self.cli("next")[1])
        self.assertEqual(self.cli("validate")[0], 0)
        self.put(STATUS, "manual edits")
        with self.assertRaisesRegex(ValueError, "unmanaged"):
            self.cli("status", "--write")
