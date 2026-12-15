# Development OS implementation and handoff

**14 December 2026 · Local tooling verification.** The owner requested a project-specific development OS before S01. The entry checkout was main at `ed9c229` with the six-month planning edits and untracked private client brief present. No S package was started or accepted.

## Scope

The [operating guide](../OS.md) explains the [CLI](../../tools/ss-os), [plan](../../research/plan.toml), evidence, single-writer queue and review procedure. The [status page](../STATUS.md) and [work breakdown](../tasks/solo-work.md) are generated. Earlier scientific observations are retained in the [pilot record](pilot-baseline.md). Guidance, the command registry and the local CI workflow now route to the OS. The project uses no IMCE runtime or imported IMCE code.

A one-time comparison with the pre-migration task draft checked all 32 titles, months, days, prerequisites, requirement IDs, outputs, checks and boundaries. All matched. The 74 check statements now have task-local IDs. The initial validator refused to overwrite unmanaged pages. The migration preserved the historical material and explicitly marked the generated files after comparing the drafts. Import ordering, unused imports and a JSON return type issue from initial tool checks were corrected.

## Transition to a single active queue

On 14 December the owner requested removal of obsolete material. The cleanup retired 28 files from the active tree, including the former task series, its template and execution plan, the archived October roadmap, superseded delivery metadata and seven pilot-only scripts. The [command registry](../COMMANDS.md), environment notes, approved benchmark documentation and requirement mappings now describe current use. The context checker compares the generated S headings with the plan and checks each card’s status and handoff. Its regression tests cover missing, duplicated and retired cards.

The ignored pre-cleanup snapshot at `.local/retired/2026-12-14-ss-os/before.zip` contains 128 files, including uncommitted project edits. Its SHA-256 is `10c2f2a5104036acc518cd04a073e8775845a01a11614d8bc2864863ef85f21f`. Local byte comparisons verified the snapshot and confirmed unchanged solver source, package tests, examples, environment declarations, accepted ADRs, plan, generated cards and status. The private client brief was excluded and checked separately. Do not redistribute the snapshot.

The benchmark Markdown is part of the dataset source bundle. New provenance hashes reflect the editorial cleanup. Historical catalogs and their recorded hashes remain untouched. Existing schema identifiers and referenced generation scripts retain their original names for compatibility.

## Local checks

Commands run from the project root using the existing scientific-solvers tools. The following returned zero.

```sh
tools/ss-os status --write
tools/ss-os validate
tools/ss-os next
tools/ss-os context build S01
tools/ss-os context build S25
tools/ss-os context blockers S10
python3 -B -m unittest discover -s tools -v
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
ruff format --check .
ruff check .
python -m mypy
python3 -B scripts/check_context.py
git diff --check
```

All 13 tooling tests passed in temporary workspaces. The complete simulated sequence exercised all three gates, file changes and dependent invalidation. Other cases included a second writer, changed references, blocked work, a mismatched shared manifest, invalid paths, wrong review subjects, missing approval, stale evidence and failed or skipped checks. The source-tree core suite passed 132 tests with 32 deselected. The separate numerical integration suite passed 32 with 132 deselected. A strict typing issue in the context report was fixed with an explicit result schema. The document check covers 40 Markdown files and all 32 S cards. Remote CI was NOT RUN.

In the real workspace `tools/ss-os overlap` and `tools/ss-os cover G1`, `tools/ss-os cover G2` and `tools/ss-os cover G3` each returned 1 as expected. Nine groups are pending. Cumulative verified counts are 0/16, 0/24 and 0/32. The 71-day longest dependency chain is a scheduling metric. The solo estimate remains 96 active days.

## Delegated internal acceptance

On 2026-12-14 after the S01 submission, the owner delegated internal decisions and acceptance to Codex. The [workflow](../development/workflow.md#codex-delegation) governs the current queue. The numbers above describe the initial setup. Use [current status](../STATUS.md) for live progress.

On the uncommitted main checkout at `ed9c229`, the tooling, context and whitespace commands listed above returned zero after the change. The 14 tooling tests include a delegated self-review, wrong reviewer, rejected verdict, changed submission, replay and next-card selection. The S01 checklist replayed successfully. Its original subject passed `accept --by codex --delegated` with its existing separate review and offered S02 and S04. No client acceptance was recorded. The CLI checks declared files and attestations. It does not execute reported checks or independently authenticate the writer, reviewer or client.
