"""Command line interface. Never execute commands provided as evidence."""

import argparse
import json
import sys
from pathlib import Path

from .ledger import ACTIVE, DELEGATION, Ledger
from .plan import GATES, TASKS, Plan, require
from .views import blockers, brief, cover, next_work, reports, status


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ss-os", description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("validate", help="verify plan, history, seals and generated pages")
    subs.add_parser("next", help="show eligible tasks in priority order")
    subs.add_parser("status", help="print progress or rebuild both pages").add_argument(
        "--write", action="store_true"
    )
    context = subs.add_parser("context", help="inspect one brief or its blockers")
    context.add_argument("view", choices=["build", "blockers"])
    context.add_argument("task", choices=TASKS, metavar="TASK")
    subs.add_parser("cover", help="check a cumulative internal gate").add_argument(
        "gate", choices=GATES
    )
    subs.add_parser("overlap", help="compare shared interface digests").add_argument(
        "key", nargs="?"
    )
    subs.add_parser("history", help="show events").add_argument(
        "task", choices=TASKS, nargs="?", metavar="TASK"
    )

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("task", choices=TASKS, metavar="TASK")
        return sub

    start = command("start", "reserve a planned or blocked task")
    start.add_argument("--by", required=True)
    start.add_argument("--budget", required=True)
    start.add_argument("--output", dest="outputs", action="append", required=True)
    start.add_argument("--input", dest="inputs", action="append", default=[])
    start.add_argument("--authority")
    for action, about in (
        ("block", "record blocker and release writer"),
        ("note", "record handoff"),
        ("return", "return review for changes"),
        ("reopen", "invalidate a completed package"),
    ):
        command(action, about).add_argument("--reason", required=True)
    command("begin", "print the pre-check digest")
    evidence = command("evidence", "register sanitized check results")
    evidence.add_argument("--begin", required=True)
    evidence.add_argument("--check", dest="checks", action="append", required=True)
    evidence.add_argument(
        "--result", choices=["PASS", "FAIL", "SKIPPED", "NOT RUN"], required=True
    )
    evidence.add_argument("--exit-code", type=int)
    evidence.add_argument("--command", required=True)
    evidence.add_argument("--file", required=True)
    evidence.add_argument("--claim", required=True)
    command("submit", "verify all claims and request review")
    accept = command("accept", "seal a reviewed task and show the next work")
    accept.add_argument("--subject", required=True)
    accept.add_argument("--review", dest="file", required=True)
    accept.add_argument("--by", required=True)
    authority = accept.add_mutually_exclusive_group(required=True)
    authority.add_argument("--approval", help="explicit decision reference")
    authority.add_argument(
        "--delegated",
        dest="approval",
        action="store_const",
        const=DELEGATION,
        help="record Codex internal acceptance under the 2026-12-14 delegation",
    )
    return p


def execute(root: Path, args: argparse.Namespace) -> int:
    db = Ledger(Plan(root))
    action = args.action
    if action == "status":
        if args.write:
            reports(db, True)
        print(status(db), end="")
    elif action == "validate":
        require(not db.stale, f"stale evidence: {db.stale}")
        db.validate_history()
        reports(db, False)
        if db.archived:
            from .study import REVISION

            print(f"Study software at {REVISION}. Current product excluded.")
        print(
            f"PASS: {len(db.work)} tasks, {len(db.plan.gates)} stages, "
            f"{len(db.plan.interfaces)} interfaces, {len(db.events)} events, "
            f"{len(db.good)} verified packages. Structural checks only."
        )
    elif action == "context":
        if args.view == "build":
            print(brief(db, args.task))
        else:
            print("\n".join(blockers(db, args.task)) or "No recorded blockers.")
    elif action == "next":
        print(next_work(db))
    elif action == "history":
        for event in db.events:
            if not args.task or event["task"] == args.task:
                print(json.dumps(event, sort_keys=True))
    elif action == "cover":
        message, ready = cover(db, args.gate)
        print(message)
        return 0 if ready else 1
    elif action == "overlap":
        labels = [args.key] if args.key else list(db.plan.interfaces)
        results = {key: db.overlap(key) for key in labels}
        for key, value in results.items():
            print(key, value)
        return int(any(v != "PASS" for v in results.values()))
    elif action == "begin":
        require(db.work[args.task].status == ACTIVE, "begin requires an active card")
        print(db.snapshot(args.task))
    else:
        fields = vars(args).copy()
        fields.pop("task")
        fields.pop("action")
        db.record(args.task, action, **fields)
        print(
            f"Recorded {len(db.events):06} · {args.task} · {db.work[args.task].status}"
        )
        if action == "submit":
            print("Subject:", db.work[args.task].subject)
        reports(db, True)
        if action == "accept":
            print(next_work(db))
    return 0


def main(root: Path) -> int:
    args = parser().parse_args()
    try:
        return execute(root, args)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"ss-os: {exc}", file=sys.stderr)
        return 2
