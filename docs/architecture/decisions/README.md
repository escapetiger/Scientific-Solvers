# Architecture decision records

One location; one [template](template.md). Use ADRs for durable public contracts, dependency boundaries, scientific evaluation protocols, compatibility or scope changes. Routine local implementation choices stay in code/tasks.

| Record | Status / scope |
|---|---|
| [ADR-0001](ADR-0001-baseline-decisions.md) | Accepted: the owner-confirmed result/action/status distinction; explicit evaluation interpretation |
| [ADR-0002](ADR-0002-repository-and-environment.md) | Accepted in its confirmed scope: personal independent repository and existing local development baseline; remaining choices explicitly excluded |
| [ADR-0003](ADR-0003-poisson-pilot-api.md) | Accepted: compatible generation, P1 assessment, canonical stub and strict manifests; numerical candidates await verification/review |

Agents draft new ADRs as `Proposed`. Only the owner approves them; an agent may record explicit approval with date and source. Changing an accepted decision requires a new superseding ADR, not silent replacement. Corrections to transcription or overbroad wording must be identified and must not invent owner approval of a new design. Use `Proposed`, `Accepted`, `Superseded`, or `Rejected` consistently.

Number new ADRs after inspecting the current directory; do not assume ADR-0003 is free. Record actual evidence separately from decision acceptance. Owner approval does not mean a test has passed.
