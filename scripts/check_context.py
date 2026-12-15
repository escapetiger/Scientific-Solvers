#!/usr/bin/env python3
"""Check local documentation, routing and generated SS-OS cards.

Uses only the Python standard library. It does not check external URLs,
scientific correctness, agent compliance, installed software, or Git state.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urlparse


def prose_only(text: str) -> str:
    """Remove fenced code before interpreting Markdown links."""
    result: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is None and (stripped.startswith("```") or stripped.startswith("~~~")):
            fence = stripped[:3]
            continue
        if fence and stripped.startswith(fence):
            fence = None
            continue
        if fence is None:
            result.append(line)
    return "\n".join(result)


def check_cards(root: Path, errors: list[str]) -> int:
    """Check headings, lifecycle and handoffs against the local S plan."""
    plan = root / "research/plan.toml"
    cards = root / "docs/tasks/solo-work.md"
    if not all(p.is_file() and not p.is_symlink() for p in (plan, cards)):
        errors.append("Expected regular files for the development plan and task cards.")
        return 0
    try:
        tasks = tomllib.loads(plan.read_text(encoding="utf-8")).get("tasks")
    except ValueError as exc:
        errors.append(f"Invalid research/plan.toml: {exc}")
        return 0
    if not isinstance(tasks, dict) or not tasks:
        errors.append("No tasks defined in research/plan.toml.")
        return 0
    parts = re.split(
        r"^## (S[0-9]+)$", prose_only(cards.read_text(encoding="utf-8")), flags=re.M
    )
    names = parts[1::2]
    if names != list(tasks):
        errors.append("Generated task IDs or order differ from research/plan.toml.")
    allowed = {"Not started", "In progress", "Blocked", "Ready for review", "Done"}
    for name, body in zip(names, parts[2::2], strict=True):
        progress = re.findall(r"^- Progress: (.+)$", body, re.M)
        if len(progress) != 1 or progress[0] not in allowed:
            errors.append(f"{name}: missing or invalid task progress.")
        if not re.search(r"^- Handoff — .+$", body, re.M):
            errors.append(f"{name}: missing handoff.")
    return len(names)


class ContextReport(TypedDict):
    status: str
    scope: str
    markdown_files: int
    local_links: int
    task_cards: int
    errors: list[str]
    warnings: list[str]


def inspect(root: Path) -> ContextReport:
    errors: list[str] = []
    warnings: list[str] = []
    required = [
        "AGENTS.md",
        "CLAUDE.md",
        "docs/README.md",
        "docs/STATUS.md",
        "docs/COMMANDS.md",
        "docs/tasks/README.md",
        "docs/tasks/solo-work.md",
        "docs/OS.md",
        "research/plan.toml",
        "tools/ss-os",
        "docs/architecture/decisions/ADR-0003-poisson-pilot-api.md",
        "docs/architecture/decisions/README.md",
        "docs/architecture/decisions/ADR-0001-baseline-decisions.md",
        "docs/architecture/decisions/ADR-0002-repository-and-environment.md",
    ]
    for name in required:
        if not (root / name).is_file():
            errors.append(f"Missing required file: {name}")
    bridge = root / "CLAUDE.md"
    if bridge.is_file() and bridge.read_text(encoding="utf-8").strip() != "@AGENTS.md":
        errors.append("CLAUDE.md must import AGENTS.md without a second rule set.")
    if (root / "AGENTS.md").is_file() and (root / "AGENTS.md").stat().st_size > 8192:
        warnings.append(
            "AGENTS.md exceeds the local 8 KiB review budget; consider routing detail."
        )
    for directory in ("docs/adr", "docs/reference"):
        if any((root / directory).rglob("*.md")):
            errors.append(f"Duplicate documentation tree: {directory}")
    for obsolete in (root / "docs/tasks").glob("T[0-9][0-9][0-9]-*.md"):
        errors.append(f"Retired task card in active queue: {obsolete.name}")
    docs = sorted(
        set(
            list(root.glob("*.md"))
            + list((root / "docs").rglob("*.md"))
            + list((root / "environments").rglob("*.md"))
        )
    )
    link_count = 0
    link_pattern = re.compile(r'\[[^\]\n]+\]\(([^\s)]+)(?:\s+"[^"\n]*")?\)')
    for doc in docs:
        rel = str(doc.relative_to(root))
        if doc.is_symlink():
            errors.append(f"Document symlink needs explicit review: {rel}")
            continue
        text = doc.read_text(encoding="utf-8")
        for raw in link_pattern.findall(prose_only(text)):
            parsed = urlparse(raw)
            if parsed.scheme or raw.startswith("#"):
                continue
            path = unquote(parsed.path)
            if not path:
                continue
            target = (doc.parent / path).resolve()
            link_count += 1
            if not target.is_relative_to(root):
                errors.append(f"{rel}: local link escapes repository: {raw}")
            elif not target.exists():
                errors.append(f"{rel}: broken local link: {raw}")
        if doc.name.startswith("ADR-") and re.search(
            r"^- Status: Accepted", text, re.M
        ):
            if "YYYY-MM-DD" in text or "Approval evidence: not yet approved" in text:
                errors.append(
                    f"{rel}: accepted ADR contains an unapproved/placeholder field."
                )
    tasks = check_cards(root, errors)
    return {
        "status": "PASS" if not errors else "FAIL",
        "scope": "Local document structure and relative links only; not scientific validation.",
        "markdown_files": len(docs),
        "local_links": link_count,
        "task_cards": tasks,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the structural report as JSON."
    )
    args = parser.parse_args()
    result = inspect(args.root.resolve())
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"{result['status']}: {result['markdown_files']} Markdown files, "
            f"{result['local_links']} local links, {result['task_cards']} task cards."
        )
        print(result["scope"])
        for severity, messages in (
            ("errors", result["errors"]),
            ("warnings", result["warnings"]),
        ):
            for message in messages:
                print(f"{severity.upper()}: {message}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
