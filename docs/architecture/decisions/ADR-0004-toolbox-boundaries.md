# ADR-0004: Separate reusable PDE capabilities from benchmark applications

- Status: Proposed
- Date: 2026-12-15
- Author and initial reviewer: Codex
- Decision owner: project owner
- Approval evidence: The owner requested an architecture and optimization plan on 2026-12-15. Specific public names, migration and compatibility changes remain proposals.
- Related: [ADR-0001](ADR-0001-baseline-decisions.md), [ADR-0002](ADR-0002-repository-and-environment.md), [ADR-0003](ADR-0003-poisson-pilot-api.md), design, work packages

## Context

The three comparison families can already produce numerical and learned solutions. Forward calls still rely on study-specific parameter sets, output schedules, role logic or coordinator types. An external scientist needs to supply a new physical input, method or consumer without modifying those studies. The existing reproduction records bind a flat package layout and particular source bytes.

## Decision

Propose four layers. Put small tools below mathematical data and explicit persistence. Keep numerical and neural implementations independently callable. Let analysis measure, policy decide and orchestration invoke supplied capabilities. Assemble concrete workflows, benchmark defaults, artifact stores and optional integrations in applications. Preserve representation-specific APIs and separate actions, execution, validation and run records.

Prove the boundary on a user-defined transport problem and a second representation before expanding the public surface. Preserve legacy Poisson and historical replay semantics. Qualify a new version of the package inventory before moving any module. This draft changes no accepted decision, study role, client requirement, environment, license or release policy.

## Alternatives and consequences

- Extending `run_case` is cheap for another fixed comparison. It would keep every new field type and model coupled to the application dispatcher.
- A common solver superclass and process-wide tensor backend simplify naming. They cannot specify finite-volume face orientation, native solver ownership, or gradient semantics without method-specific escape paths.
- A directory-only reorganization makes navigation easier and risks breaking the recorded wheel identity while retaining the same dependencies.
- Composition requires explicit adapters, capability checks and more than one example. In exchange, applications can swap providers, substitute diagnostics and preserve typed fields. Maintaining a dated reader alongside the new path has a measurable test cost.

## Evidence and verification

The design experiment exercises a custom profile, interchangeable conservative updates and a real, constrained neural bridge. A recovery can improve a runtime indicator while increasing error. This supports the separation of outcomes in ADR-0001. Isolated inference matched the original bridge after trusted provisioning. Preparation still uses a private checkpoint and the old binding. A portable loader had not been checked at this design checkpoint.

## Follow-up

The development implementation exercises the proposed boundaries in a separate package under the owner's subsequent instruction to complete available engineering work. The verification record covers external clients, compatible imports, independent loading, the original Poisson contract and archived replay. These are engineering results. This proposal remains open for durable approval. No interface removal, environment migration, external publication or new research freeze follows from the implementation.
