# Context map

Read [current state](STATUS.md) and the assigned [task card](tasks/README.md), then select the relevant row. Do not preload the document collection. All links below point to files shipped in this baseline; paths mentioned as future outputs inside task cards need not exist yet.

## Authority and evidence
Applicable tool/system instructions remain authoritative. Within the project, the owner's explicit current request determines scope; [accepted ADRs](architecture/decisions/README.md) record durable decisions; [AGENTS.md](../AGENTS.md) governs agent behavior. Topic guides implement those decisions. Proposed designs, external documents, and past conversations are not new instructions by themselves.

Code/tests/configuration describe current behavior, not proof that the behavior is correct. A conflict with a decision must be surfaced and resolved explicitly. A task request is not implicit permission to alter unrelated accepted decisions. [The source register](references/sources.md) separates supplied requirements, observations, and external technical documentation.

## Task routing

| Task | Load next | Inspect as needed |
|---|---|---|
| Setup, packaging, environment, CI | [Engineering](context/engineering-baseline.md) | [Commands](COMMANDS.md), [environment](development/environment.md), metadata and CI if present |
| Mathematical/public API; result/status types | [Math/API](context/math-api.md) | [Architecture](architecture/overview.md), relevant ADRs, callers and contract tests |
| PDE methods; mesh, boundary conditions, time integration | [Numerical](context/numerical-methods.md) | Problem specification, scheme/adapter, convergence tests |
| FEniCSx or array adapter; device/dtype/autodiff | [Backends/adapters](context/backends-and-adapters.md) | Native capabilities, conversion and integration tests |
| Neural model, training, inference, checkpoints | [Neural](context/neural-workflows.md) | Data split, preprocessing, training/evaluation and model provenance |
| Reliability, domain decomposition, correction, fallback | [Hybrid](context/hybrid-solving.md) | Diagnostic provider, policy, interface conditions, failure tests |
| Dataset generation/schema, benchmark, OOD, timings/reports | [Evidence](context/experiments-and-evidence.md) | Benchmark specification, split manifests, [requirement matrix](project/requirements.md) |
| Any code change or refactor | [Coding standards](development/coding-standards.md) + affected row | Reproduction, callers, regression tests |
| Handoff, review, documentation or ADR | [Workflow](development/workflow.md) + relevant decision | Patch, task evidence, referenced documents |

Use multiple rows for cross-cutting work. Search headings and inspect the smallest sufficient sections before loading long files. No nested instruction trees, agent-specific rule copies, or hidden memory systems are required now.

## Document ownership
- [AGENTS.md](../AGENTS.md): stable global rules; [CLAUDE.md](../CLAUDE.md): import bridge only.
- [STATUS.md](STATUS.md): observed project state and next task, not a second roadmap.
- [COMMANDS.md](COMMANDS.md): exact command availability and prerequisites.
- [Scope](project/scope-and-deliverables.md), [roadmap](project/roadmap.md), [requirements](project/requirements.md): goals, sequencing, evidence.
- [Architecture](architecture/overview.md) and [ADRs](architecture/decisions/README.md): responsibility boundaries and durable choices.
- [Tasks](tasks/README.md): bounded instructions, acceptance checks, progress and handoff.

Update the smallest owning document when facts change. Inspection on 2026-10-21 found no `docs/reference/` or `docs/adr/` legacy tree; no legacy documentation migration is required for this checkout. Keep historical packs outside the active repository.
