# ADR-0010 · Schemes, Operators, Orchestrators and Benchmarks

**Accepted** on 17 December 2026 in Asia/Shanghai by Codex under the [development delegation](../../development/workflow.md#codex-delegation). The owner named four responsibilities and asked for separate workspaces and reuse between them. Codex interpreted the enumeration as four entry points and selected the engineering and evaluation details.

## Context and scope

Verifying a weak form, fitting weights, selecting a solver at query time and measuring a computed field require different inputs and evidence. A single menu previously placed classical discretizations, field prediction, regional enrichment and a benchmark catalogue on the same decision path. That made it difficult to reuse configurations or distinguish a solver decision from an accuracy measurement.

This supersedes the combined browser flow of [ADR-0005](ADR-0005-pdebench-scope.md), [ADR-0006](ADR-0006-method-comparison.md), [ADR-0008](ADR-0008-basics-and-methods.md) and [ADR-0009](ADR-0009-operator-experiments.md) where it mixes these responsibilities. It extends the study and operator-plan formats with optional settings and a generation operation. The finite element library of [ADR-0007](ADR-0007-finite-elements.md), existing mathematical method IDs, historical records, prior numerical interpretations and independent final partitions keep their meanings.

## Decision

1. Keep one Python distribution, numerical registry, study engine and loopback server. The four navigation targets have separate workflows, drafts, validation and handoffs. Explicit study scopes constrain the methods and file inputs on the server. Older unscoped clients retain their numerical semantics.
2. A `Scheme` stores a formulation and checked finite element options. Applications, the operator data generator and the routing policies bind it against the problem and mesh. Preserve native fields. Convert to a nodal supervision view explicitly. Store the teacher, observation grid, seed, partition identities and content checksums with managed datasets.
3. Keep field training and inference in Operators. A simulation requests a compatible frozen version. Reuse of a trial checkpoint requires its exact fingerprint and publishes an independent numeric copy if necessary. It neither triggers a final assessment nor changes the default model. Keep named single-method configurations separate from model files.
4. Support three explicit compositions. The input gate can bypass one solver. The agreement gate executes both. Each returns a native component field with trace diagnostics. Regional NOEM retains its own element response and assembly. Use only information available for this query. Prediction failure is explicit and the permitted numerical recovery is a configuration choice.
5. Fix cases, participants and measurement policy before solving. Keep a common coarse input and timeline. Evaluate native results independently after the group joins. An optional CG1 control measures agreement and has its own cost. An analytic reference measures error. A file observation is a separate post-run read. Record failed and unavailable outcomes as well as the scored count. Labels for checkpoint versions, rule variants and polynomial orders belong to the study.
6. Preserve at most four simultaneous participants and one active local job. Experiments, generated datasets, saved weights and recipes persist separately from the temporary result history. Use existing storage, atomic writes and canonical JSON. Introduce no additional service or framework.

## Consequences and review

The two gates are interpretable user-configured rules. The input RMS is model-specific. Agreement costs both solves and can be small when both solvers are inaccurate. The library enforces compatibility and preserves versions. Physical parameter sweeps need a matching version for each case. Saved selected regions require mesh identity. A future adaptive policy needs independent calibration and new evidence under the existing [evaluation rules](../../context/experiments-and-evidence.md).

Codex performs a separate review of the exact [product inventory](../../tasks/workspaces.md) under delegation. The [verification record](../../reports/workspaces.md) and [usage guide](../../workspaces.md) describe scope and remaining limits. The decision supplies no client consent, publication authority, access to sealed data or accuracy guarantee.
