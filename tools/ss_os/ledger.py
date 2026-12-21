"""One-writer event history, evidence bindings and downstream invalidation."""

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import study
from .plan import (
    Plan,
    Record,
    content_path,
    digest,
    file_hash,
    path,
    read_json,
    require,
    strings,
    text,
)

PLANNED = "Not started"
ACTIVE = "In progress"
BLOCKED = "Blocked"
REVIEW = "Ready for review"
DONE = "Done"
DELEGATION = (
    "Codex internal acceptance under the 2026-12-14 owner delegation "
    "(docs/development/workflow.md#codex-delegation)"
)
ACTIONS = {
    "start": ({PLANNED, BLOCKED}, ACTIVE),
    "note": ({ACTIVE, BLOCKED, REVIEW}, None),
    "block": ({PLANNED, ACTIVE, REVIEW}, BLOCKED),
    "evidence": ({ACTIVE}, ACTIVE),
    "submit": ({ACTIVE}, REVIEW),
    "return": ({REVIEW}, ACTIVE),
    "accept": ({REVIEW}, DONE),
    "reopen": ({DONE}, PLANNED),
}


@dataclass
class Work:
    status: str = PLANNED
    start: Record = field(default_factory=dict)
    results: dict[str, Record] = field(default_factory=dict)
    failures: set[tuple[str, str]] = field(default_factory=set)
    subject: str = ""
    accepted: Record = field(default_factory=dict)
    note: str = ""


def receipt(root: Path, name: str, file: str) -> str:
    location = path(root, file)
    require(
        file.startswith(f"research/evidence/{name}/"),
        f"put sanitized evidence under research/evidence/{name}/",
    )
    require(
        location.is_file() and location.stat().st_size > 0,
        f"missing or empty evidence: {file}",
    )
    return file_hash(location)


class Ledger:
    def __init__(self, plan: Plan):
        self.plan = plan
        self.work = {name: Work() for name in plan.tasks}
        self.events: list[Record] = []
        self.used: set[str] = set()
        self.runs = path(plan.root, "research/runs")
        if self.runs.exists():
            require(self.runs.is_dir(), "research/runs must be a directory")
            for i, entry in enumerate(sorted(self.runs.glob("*.json")), 1):
                require(
                    entry.name == f"{i:06}.json" and not entry.is_symlink(),
                    f"unexpected event or gap at {i}",
                )
                event = read_json(entry)
                checksum = event.pop("sha256", None)
                require(
                    checksum == digest(event) and event.get("previous") == self.head,
                    f"broken event chain at {i}",
                )
                self.apply(event)
        self.archived = (
            study.source_hashes(plan.root)
            if len(self.events) >= study.LAST_EVENT
            and digest(self.events[study.LAST_EVENT - 1]) == study.JOURNAL
            else {}
        )
        self.refresh()

    @property
    def head(self) -> str:
        return digest(self.events[-1]) if self.events else "0" * 64

    @property
    def busy(self) -> str | None:
        return next(
            (n for n, w in self.work.items() if w.status in (ACTIVE, REVIEW)), None
        )

    def apply(self, e: Record) -> None:
        """Replay the recorded lifecycle without requiring historical source versions."""
        name, action = e["task"], e["action"]
        w = self.work[name]
        allowed, target = ACTIONS[action]
        require(w.status in allowed, f"{name}: cannot {action} from {w.status}")
        if target in (ACTIVE, REVIEW):
            require(
                self.busy in (None, name), f"writer already reserved by {self.busy}"
            )
        if action == "start":
            require(
                text(e["by"])
                and text(e["budget"])
                and strings(e["outputs"])
                and strings(e["inputs"], empty=True),
                "declare writer, budget and output files",
            )
            require(
                not set(e["inputs"]).intersection(e["outputs"]),
                "duplicate input/output",
            )
            for f in e["outputs"] + e["inputs"]:
                content_path(self.plan.root, f)
            w.start = e
            w.results.clear()
            w.note = ""
        if action in ("reopen", "block", "return", "note"):
            require(text(e["reason"]), "give a reason or handoff")
            w.note = e["reason"]
        if action in ("reopen", "return", "block"):
            w.subject = ""
            w.accepted = {}
            w.results.clear()
        if action in ("accept", "evidence"):
            require(
                e["file"] not in self.used, "use a new evidence file for each record"
            )
            self.used.add(e["file"])
        if action == "evidence":
            require(
                e["result"] in ("PASS", "FAIL", "SKIPPED", "NOT RUN")
                and text(e["command"])
                and text(e["claim"])
                and strings(e["checks"]),
                "invalid evidence",
            )
            code = e["exit_code"]
            if e["result"] == "PASS":
                require(type(code) is int and code == 0, "PASS requires exit code zero")
            if e["result"] == "NOT RUN":
                require(code is None, "NOT RUN has no exit code")
            for key in e["checks"]:
                w.results[key] = e
                failure = (key, e["command"])
                if e["result"] == "PASS":
                    w.failures.discard(failure)
                else:
                    w.failures.add(failure)
        if action == "submit":
            require(w.results and not w.failures, "unresolved or missing evidence")
            w.subject = e["subject"]
        if action == "accept":
            require(
                text(e["approval"]) and text(e["by"]) and e["subject"] == w.subject,
                "review subject, reviewer and approval reference required",
            )
            if e["approval"] == DELEGATION:
                require(e["by"] == "codex", "delegated reviewer must be codex")
            w.accepted = e
        if target:
            w.status = target
        self.events.append(e)

    def snapshot(self, name: str) -> str:
        """Bind the plan, current files and accepted prerequisite events."""
        w = self.work[name]
        require(w.start, "start the card first")
        task = self.plan.tasks[name]
        require(
            not self.missing(name),
            f"{name}: unverified prerequisites: {self.missing(name)}",
        )
        manifests = self.plan.interface(name)
        checks = self.plan.identities(name)
        for key, group in self.plan.links(name).items():
            scope = "outputs" if name == group[0] else "inputs"
            require(
                manifests[key] in w.start[scope],
                f"{name}: {key} must be declared in {scope}",
            )
            if name != group[0]:
                require(
                    checks[key] == self.plan.identities(group[0])[key],
                    f"{name}: {key} mismatch with {group[0]}",
                )
        files = task["reads"] + w.start["inputs"] + w.start["outputs"]
        # Reopened submissions and new tasks always bind current files.
        archived = (
            self.archived if w.accepted in self.events[: study.LAST_EVENT] else {}
        )
        hashes = {}
        for f in files:
            source = content_path(self.plan.root, f)
            hashes[f] = archived[f] if f in archived else file_hash(source)
        return digest(
            {
                "task": task,
                "scope": w.start,
                "links": self.plan.links(name),
                "interfaces": checks,
                "manifests": manifests,
                "files": hashes,
                "parents": {p: digest(self.work[p].accepted) for p in task["needs"]},
            }
        )

    def checks(self, name: str) -> dict[str, str]:
        return {f"C{i}": s for i, s in enumerate(self.plan.tasks[name]["checks"], 1)}

    def subject(self, name: str) -> str:
        w = self.work[name]
        require(not w.failures, f"unresolved commands: {sorted(w.failures)}")
        missing = self.checks(name).keys() - w.results.keys()
        require(not missing, f"{name}: missing evidence for {sorted(missing)}")
        snapshot = self.snapshot(name)
        for check, item in w.results.items():
            require(
                item["result"] == "PASS" and item["begin"] == snapshot,
                f"{name} {check}: stale or unsuccessful test",
            )
            require(
                receipt(self.plan.root, name, item["file"]) == item["hash"],
                f"{name} {check}: changed evidence",
            )
        return digest({"inputs": snapshot, "evidence": w.results})

    def missing(self, name: str) -> list[str]:
        return [p for p in self.plan.tasks[name]["needs"] if p not in self.good]

    def refresh(self) -> None:
        self.good: set[str] = set()
        self.stale: dict[str, str] = {}
        for name, w in self.work.items():
            if w.status not in (REVIEW, DONE):
                continue
            try:
                require(w.subject == self.subject(name), "review subject changed")
                if w.status == DONE:
                    e = w.accepted
                    require(
                        receipt(self.plan.root, name, e["file"]) == e["hash"],
                        "review report changed",
                    )
                    self.good.add(name)
            except (ValueError, OSError) as exc:
                self.stale[name] = str(exc)

    def record(self, name: str, action: str, **values: object) -> None:
        w = self.work[name]
        task = self.plan.tasks[name]
        e: Record = {
            "previous": self.head,
            "time": datetime.now(timezone.utc).isoformat(),
            "task": name,
            "action": action,
            **values,
        }
        if action == "start":
            require(not self.missing(name), f"{name}: waiting for {self.missing(name)}")
            if "authority" in task:
                require(
                    text(e["authority"]), f"record authority for {task['authority']}"
                )
        if action == "evidence":
            require(set(e["checks"]) <= self.checks(name).keys(), "unknown check")
            require(e["begin"] == self.snapshot(name), "inputs changed since begin")
            e["hash"] = receipt(self.plan.root, name, e["file"])
        if action == "submit":
            e["subject"] = self.subject(name)
        if action == "accept":
            require(
                e["subject"] == w.subject == self.subject(name),
                "stale or wrong review subject",
            )
            e["hash"] = receipt(self.plan.root, name, e["file"])
            report = (
                path(self.plan.root, e["file"]).read_text(encoding="utf-8").splitlines()
            )
            require(
                f"Subject: {w.subject}" in report
                and report[-1:] == ["Verdict: accept"],
                "review must name the subject and end with Verdict: accept",
            )
            e["review_mode"] = "self" if e["by"] == w.start["by"] else "separate"
        self.apply(e)
        # Exclusive publication also rejects two writers that read the same head.
        self.runs.mkdir(exist_ok=True)
        dest = self.runs / f"{len(self.events):06}.json"
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.runs, delete=False
        ) as tmp:
            try:
                json.dump({**e, "sha256": digest(e)}, tmp, indent=2, sort_keys=True)
                tmp.write("\n")
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(tmp.name, dest)
            finally:
                Path(tmp.name).unlink()
        self.refresh()

    def validate_history(self) -> None:
        for event in self.events:
            if event["action"] in ("evidence", "accept"):
                require(
                    receipt(self.plan.root, event["task"], event["file"])
                    == event["hash"],
                    f"changed historical evidence: {event['file']}",
                )

    def priorities(self) -> dict[str, int]:
        remaining: dict[str, int] = {}
        for name in reversed(self.work):
            children = [
                remaining[c] for c in remaining if name in self.plan.tasks[c]["needs"]
            ]
            own = 0 if name in self.good else self.plan.tasks[name]["days"]
            remaining[name] = own + max(children, default=0)
        return remaining

    def queue(self) -> list[str]:
        if active := self.busy:
            return [active]
        rank = self.priorities()
        ready = [
            n
            for n, w in self.work.items()
            if n not in self.good and w.status != BLOCKED and not self.missing(n)
        ]
        return sorted(ready, key=lambda n: (n not in self.stale, -rank[n], n))

    def overlap(self, key: str) -> str:
        values = []
        pending = []
        for name in self.plan.interfaces[key]:
            if name not in self.good:
                pending.append(name)
            if path(self.plan.root, f"research/interfaces/{name}.json").exists():
                values.append(self.plan.identities(name)[key])
        if len(set(values)) > 1:
            return "MISMATCH"
        return "PENDING " + ", ".join(pending) if pending else "PASS"
