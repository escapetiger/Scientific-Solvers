# Architecture decision records

One location; one [template](template.md). Use ADRs for durable public contracts, dependency boundaries, scientific evaluation protocols, compatibility or scope changes. Routine local implementation choices stay in code/tasks.

| Record | Status / scope |
|---|---|
| [ADR-0001](ADR-0001-baseline-decisions.md) | Accepted: the owner-confirmed result/action/status distinction; explicit evaluation interpretation |
| [ADR-0002](ADR-0002-repository-and-environment.md) | Accepted in its confirmed scope: personal independent repository and existing local development baseline; remaining choices explicitly excluded |
| [ADR-0003](ADR-0003-poisson-pilot-api.md) | Accepted: compatible generation, P1 assessment, canonical stub and strict manifests; [numerical evidence](../../reports/pilot-baseline.md) remains limited to the tested scope |

Draft new ADRs as `Proposed`. Codex may accept internal technical decisions under the [2026-12-14 delegation](../../development/workflow.md#codex-delegation). Record the date, rationale, evidence, consequences, reviewer and authority. Attribute the decision to Codex. Preserve the original text of earlier decisions and identify any changes in a superseding ADR. Use `Proposed`, `Accepted`, `Superseded`, or `Rejected` consistently.

Number new ADRs after inspecting the current directory; do not assume ADR-0003 is free. Record actual evidence separately from decision acceptance. Owner approval does not mean a test has passed.
