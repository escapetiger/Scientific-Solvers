# Architecture decision records

One location; one [template](template.md). Use ADRs for durable public contracts, dependency boundaries, scientific evaluation protocols, compatibility or scope changes. Routine local implementation choices stay in code/tasks.

| Record | Status / scope |
|---|---|
| [ADR-0001](ADR-0001-baseline-decisions.md) | Accepted: the owner-confirmed result/action/status distinction; explicit evaluation interpretation |
| [ADR-0002](ADR-0002-repository-and-environment.md) | Accepted in its confirmed scope: personal independent repository and existing local development baseline; remaining choices explicitly excluded |
| [ADR-0003](ADR-0003-poisson-pilot-api.md) | Accepted: compatible generation, P1 assessment, canonical stub and strict manifests; [numerical evidence](../../reports/pilot-baseline.md) remains limited to the tested scope |
| [ADR-0004](ADR-0004-toolbox-boundaries.md) | Proposed four-layer toolbox, independent methods and versioned migration from benchmark applications |
| [ADR-0005](ADR-0005-pdebench-scope.md) | Accepted owner scope for the PDEBench product, with engineering choices documented separately |
| [ADR-0006](ADR-0006-method-comparison.md) | Accepted workbench study extension, concurrent method execution, trace-preserving comparisons and compatibility |
| [ADR-0007](ADR-0007-finite-elements.md) | Accepted native finite element library, shared adaptive meshes and interactive observations |
| [ADR-0008](ADR-0008-basics-and-methods.md) | Accepted shared finite element methods, Basics models, benchmark applications and order comparisons |
| [ADR-0009](ADR-0009-operator-experiments.md) | Accepted composable field operators, explicit trial lineage, independent evaluation and versioned local models |
| [ADR-0010](ADR-0010-workspaces.md) | Accepted four task-specific workspaces, reusable numerical components, query-time composition and offline benchmark scoring |
| [ADR-0011](ADR-0011-bilingual-workbench.md) | Superseded in part by ADR-0012. Local preferences and stable scientific data formats still apply |
| [ADR-0012](ADR-0012-language-switch.md) | Accepted single-language workbench with in-place switching across all four workspaces |
| [ADR-0013](ADR-0013-spectral-responses.md) | Accepted learned frequency responses, input-based P1 resolution planning and independent development scoring |

Draft new ADRs as `Proposed`. Codex may accept internal technical decisions under the [2026-12-14 delegation](../../development/workflow.md#codex-delegation). Record the date, rationale, evidence, consequences, reviewer and authority. Attribute the decision to Codex. Preserve the original text of earlier decisions and identify any changes in a superseding ADR. Use `Proposed`, `Accepted`, `Superseded`, or `Rejected` consistently.

Number new ADRs after inspecting the current directory; use the next available number. Record actual evidence separately from decision acceptance. Owner approval does not mean a test has passed.
