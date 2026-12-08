# Task queue

Execute one bounded task at a time. Every card starts `Not started`; update that card, not a parallel status spreadsheet. The owner authorizes implementation and accepts completion. Read global instructions, current state, the card, then its selected guides. Future output paths in cards are plans, not broken promises of existing files.

| Order | Task | Entry evidence | Main exit |
|---|---|---|---|
| 0 | [T000: adopt/inspect](T000-adopt-baseline.md) | Pack available; working repository/environment reported | Shared-context check, actual inventory, captured environment and bounded open choices |
| 1 | [T001: engineering skeleton](T001-engineering-skeleton.md) | T000 inventory and package/tool choices | Core install/import, quality checks, minimal CI and registered commands |
| 2 | [T002: FEniCSx Poisson](T002-fenicsx-poisson.md) | T001; local FEniCSx available | First adapter, continuous-reference convergence and failure checks |
| 3 | [T003: shared contracts](T003-shared-contracts.md) | T002 adapter and API proposal | Second producer, distinct statuses and oracle-free runtime tests |
| 4 | [T004: benchmarks/data](T004-benchmarks-and-data.md) | Contracts usable; scope confirmed | Three problem specifications, references, datasets and frozen splits |
| 5 | [T005: neural baseline](T005-neural-baseline.md) | T004 tiny datasets and approved backend trial | Reproducible model, training/checkpoint/inference and cost evidence |
| 6 | [T006: reliability/fallback](T006-reliability-and-fallback.md) | Classical/neural baselines and calibration data | Bounded query-time policy, correction/fallback, honest failure/cost trace |
| 7 | [T007: domain decomposition](T007-domain-decomposition.md) | T006 baseline | Tested subdomain coupling and controlled transient extensions |
| 8 | [T008: comparison/release](T008-comparison-and-release.md) | Earlier gates evidenced | Frozen four-way experiments and reproducible delivery |

T004–T008 are scoped work packages, not permission to implement all details in one agent run. Split each into smaller task cards when its prerequisites exist, preserving requirement IDs and scientific checks. The project [roadmap](../project/roadmap.md) describes overlap and reviews.

The owner-authorized 2026-10-22 autonomous sequence and recovery state are in
[the persistent execution plan](execution-plan.md). That explicit assignment
authorizes sequential T005–T008 work; scientific/operation limits still apply.

## Session prompts

Implementation:

> Read AGENTS.md, docs/README.md, docs/STATUS.md and the assigned task card. Inspect the current files. Work only on that task, within its permissions and stop conditions. Do not alter the working environment without explicit approval. Run and report actual checks; update the task evidence and handoff. Do not commit or push unless asked.

Independent review:

> Read the same task and instructions. Review the current diff and evidence without editing. Identify material issues with file/line references. Distinguish checks you ran from the other agent's reports. Do not redesign unrelated architecture or install dependencies.

Restart/handoff:

> Read the task's latest handoff and inspect Git status before continuing. Verify the branch/base revision and outstanding edits. Do not assume another agent's memory or unfinished processes are available or safe to resume.

Use [the template](TEMPLATE.md) for new tasks. No separate Codex-only/Claude-only task versions.
