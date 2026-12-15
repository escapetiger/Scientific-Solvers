# Development, review and handoff

## Codex delegation

On 2026-12-14, after submission of S01, the owner requested autonomous development led by Codex with no owner decisions or acceptance steps. This standing instruction supersedes earlier per-card assignment, internal approval and acceptance requirements, including the pending S01 handoff. Retain the original records. Codex makes internal scientific and engineering decisions, chooses bounded local work, documents assumptions, tests, reviews and accepts or returns each submission. Attribute decisions to Codex under delegation. Keep internal acceptance separate from client decisions.

1. Resume the active card or take the first eligible item from `tools/ss-os next`. Inspect the current subject, files and running jobs before resuming. Use one writer. Resolve uncertainties using the brief, accepted decisions, measured results and reversible defaults. Record durable technical decisions in the [decision register](../architecture/decisions/README.md).
2. Record budgets before execution. Use the existing environment and bounded local resources. For S10 and S11 first record a dated allocation based on S08 and S09, available capacity, data permissions, stop limits and measured costs. Reassess after failures. A task acceptance alone grants no compute or data access.
3. Perform the [review pass](../OS.md#review-return-and-acceptance) even when reviewing your own work. Correct failures and repeat affected checks. After acceptance validate and proceed to the next eligible card immediately. No owner response or separate assignment is needed.
4. When a real dependency is missing, record the affected action, the evidence needed to resume and any independent work. Block only a card that cannot advance, release the writer and continue the queue. Check blocked work again when inputs change. Leave a resumable handoff when interrupted or when all remaining work depends on external facts.

This delegation applies to private development. Preserve the environment, existing work and Git restrictions in AGENTS.md. It supplies no client signature, written test agreement, final-label access, third-party rights, paid resources, publication or external communication authority. Keep missing external evidence open. Prepare local simulations or replay kits where useful and identify their limits. Never present them as witnessed results.

## S-series workflow

Use the [development OS](../OS.md) for S01–S32. Record a bounded handoff using `tools/ss-os note SNN --reason "..."` before switching sessions. Retain the same identity for self-review. An optional second reviewer stays read-only. Add evidence with the CLI and regenerate the pages after a plan change.

## One writer, durable task context
Launch from the repository root. Codex selects the task and holds the single writer slot. Any additional reviewer stays read-only.

The task card and brief describe goal, prerequisites, read set, permitted changes, exclusions, checks, stop conditions and handoff. Its progress states are `Not started`, `In progress`, `Blocked`, `Ready for review`, `Done`. Keep the handoff in the journal.

## Normal loop
1. Inspect instructions, task card, working tree, relevant files and environment facts. Report conflicts and existing user edits.
2. State a short bounded plan. Resolve only decisions that genuinely block the task; do not hold a documentation or core-import task hostage to future GPU/ML choices.
3. Make small changes. Preserve unrelated files; do not auto-stash, reset or overwrite user work. Environment changes need explicit approval.
4. Run declared checks and record exact commands, return codes, relevant outputs, versions, and skipped checks. Tests are evidence of what ran, not of an unseen machine.
5. Review the diff, artifacts, instruction links and task evidence. A read-only review names files/lines and material findings, not style churn.
6. Resolve findings and hand off. Commit/push only when requested. Record actual commit identity or dirty-tree state; a reviewer must not claim a different revision was checked.

## Agent switching and interruption
Before switching, the writer records the branch, base commit, changed files, commands, results, blockers, artifact paths and next safe command in an SS-OS handoff. Include uncommitted changes explicitly. The next agent re-reads the card and checks Git; it does not assume the previous session memory was shared.

After a crash, inspect the workspace and running processes before resuming. Do not launch duplicate data generation/training or infer completion from a partial file. Prefer atomic manifests and explicit incomplete states for long jobs when implemented.

## Scope, cost and permissions
An ordinary implementation task does not authorize dependency upgrades, paid compute, external uploads, opening the repository, choosing a license, publishing packages, changing accepted decisions or running unbounded experiments. Specify time/sample/GPU budgets in research tasks. Reject hidden oracle inputs and hidden fallback costs in reviews.

## Completion evidence and operations
A patch is review-ready when implementation, relevant tests, documentation and failure behavior agree, or the remaining blocker is precisely reported. Large artifacts live outside Git with hashes and provenance. Keep an independent backup of irreplaceable datasets/weights; verify restoration after such assets exist. A Git remote is not a backup of ignored data.

For release, test a clean reconstruction and representative experiments, audit dependency/data/model permissions, and obtain owner authorization. Production operations and team governance grow with actual needs; they are not prerequisites for the first slice.
