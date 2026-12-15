# Scientific Solvers — shared agent instructions

## Purpose
Build an independent, mathematically clear PDE toolbox combining classical numerical methods, neural operators, and reliability-driven hybrid solving. The repository belongs under the owner's personal GitHub account. Do not depend on, inspect, or migrate the `asc-*` repositories or the `AI4SciComp` environment for this project.

## Start each task
Read [the context map](docs/README.md), [current state](docs/STATUS.md), and the assigned [task card](docs/tasks/README.md). Load only the relevant routed guides, decisions, source, tests, and configuration. Inspect `git status --short` before editing. For S tasks follow the [development OS](docs/OS.md). Run `tools/ss-os validate`, `tools/ss-os next` and `tools/ss-os context build SNN` with the assigned ID. Use the CLI for evidence and handoff. The status and S cards are generated. A referenced future path is not an existing implementation.

## Autonomous development
On 2026-12-14 the owner delegated internal development decisions, task selection, review and acceptance to Codex. Follow the [delegation and limits](docs/development/workflow.md#codex-delegation). Continue through eligible work without per-task owner prompts. Verify each result, review the exact submission in a separate pass and record delegated acceptance with the real reviewer identity. Repair failures or isolate a concrete blocker and continue independent work. Never infer client consent or an external grant.

## Working rules
- Preserve unrelated work. Only one agent writes to a worktree at a time; the other reviews read-only. Do not commit, push, publish, reset, clean, or change repository visibility without authorization.
- Follow the confirmed [decisions](docs/architecture/decisions/README.md). Record durable internal changes and their evidence under the delegation. Preserve prior decisions and identify superseded provisions explicitly.
- Prefer composition, small protocols, and mathematical names. Do not create a class, wrapper, directory, or universal solver signature for every concept. Add abstractions for tested consumers.
- Keep classical and neural paths independently usable. Analysis supplies evidence; orchestration decides and executes. Keep framework details out of mathematical contracts, optional integrations out of core imports, and the import graph acyclic.
- Keep array ownership, dtype, device, backend, synchronization, and gradient effects explicit at boundaries. Do not change an existing computation's semantics through an undocumented conversion or fallback.
- Use English for repository code, comments, documentation, configuration keys, tests, logs, branches, and commit messages. Quoted source titles/data may retain their original spelling. Reply to the owner in the language of the request.
- Protect the working Conda environment. Inspect first; do not install, upgrade, downgrade, recreate, or change channels without an approved environment task. No global environment/backend mutation.
- Runtime policy uses query-time information only. Training references may supervise training; an independent calibration split may tune reliability. Final ID/OOD test labels must not train models, tune thresholds, or enter runtime decisions. See [evaluation guidance](docs/context/experiments-and-evidence.md).
- Keep `Action`, `ExecutionStatus`, and `ValidationStatus` distinct. Execution success is not proof of solution accuracy; an unknown reference error is not itself an execution failure.
- Test changed behavior and relevant failure paths. Numerical and performance claims need appropriate experiments, not just passing imports. Report unavailable tests as NOT RUN or SKIPPED, never PASS. Record exact commands and evidence.
- Do not expose secrets or upload code, private data, raw environment exports, or model artifacts to external services without authorization. Do not select a project license or publication policy on the owner's behalf.

## Commands and completion
Use [the command registry](docs/COMMANDS.md); inspect configuration when a command is missing rather than guessing. The registry distinguishes shipped utilities from future package commands.

Finish with changes, checks actually run, remaining limits, and the next bounded step. Update the task's evidence/handoff section; update current state only when facts change. Hand off files and evidence, not assumed agent memory. Read [the collaboration workflow](docs/development/workflow.md) for review and interruption recovery.
