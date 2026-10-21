# Development, review and handoff

## One writer, durable task context
Codex and Claude Code use the same repository rules. Launch them from the repository root. Before a session, the owner assigns one task and one writer; the other agent may review read-only. Do not run two writers against the same worktree. Separate worktrees/branches are an explicit future coordination choice, not an automatic workaround.

Each task card contains goal, prerequisite evidence, read set, permitted changes, exclusions, checks, stop conditions and a handoff section. Its progress states are `Not started`, `In progress`, `Blocked`, `Ready for review`, `Done`. The owner accepts completion. Avoid a second global handoff log duplicating task content.

## Normal loop
1. Inspect instructions, task card, working tree, relevant files and environment facts. Report conflicts and existing user edits.
2. State a short bounded plan. Resolve only decisions that genuinely block the task; do not hold a documentation or core-import task hostage to future GPU/ML choices.
3. Make small changes. Preserve unrelated files; do not auto-stash, reset or overwrite user work. Environment changes need explicit approval.
4. Run declared checks and record exact commands, return codes, relevant outputs, versions, and skipped checks. Tests are evidence of what ran, not of an unseen machine.
5. Review the diff, artifacts, instruction links and task evidence. A read-only review names files/lines and material findings, not style churn.
6. Resolve findings and hand off. Commit/push only when requested. Record actual commit identity or dirty-tree state; a reviewer must not claim a different revision was checked.

## Agent switching and interruption
Before switching, the writer stops, records current branch/base commit, changed files, commands/results, blockers, artifact paths and the next safe command in the task card. Include uncommitted changes explicitly. The next agent re-reads the card and checks Git; it does not assume the previous session memory was shared.

After a crash, inspect the workspace and running processes before resuming. Do not launch duplicate data generation/training or infer completion from a partial file. Prefer atomic manifests and explicit incomplete states for long jobs when implemented.

## Scope, cost and permissions
An ordinary implementation task does not authorize dependency upgrades, paid compute, external uploads, opening the repository, choosing a license, publishing packages, changing accepted decisions or running unbounded experiments. Specify time/sample/GPU budgets in research tasks. Reject hidden oracle inputs and hidden fallback costs in reviews.

## Completion evidence and operations
A patch is review-ready when implementation, relevant tests, documentation and failure behavior agree, or the remaining blocker is precisely reported. Large artifacts live outside Git with hashes and provenance. Keep an independent backup of irreplaceable datasets/weights; verify restoration after such assets exist. A Git remote is not a backup of ignored data.

For release, test a clean reconstruction and representative experiments, audit dependency/data/model permissions, and obtain owner authorization. Production operations and team governance grow with actual needs; they are not prerequisites for the first slice.
