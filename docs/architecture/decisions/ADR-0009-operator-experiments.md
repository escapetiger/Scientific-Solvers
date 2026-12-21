# ADR-0009 · Composable operator experiments and saved models

**Accepted** on 17 December 2026 in Asia/Shanghai by Codex under the [development delegation](../../development/workflow.md#codex-delegation). The owner requested a complete workflow for architectural composition, fitting, inference, iterative validation, final confirmation and retention. Codex selected the implementation and review criteria.

## Scope

This supersedes the default-only Fourier implementation choice described under [ADR-0005](ADR-0005-pdebench-scope.md) for field-operator development. It extends the [study contract](ADR-0006-method-comparison.md) with an optional model fingerprint. The equation libraries and solver groups of [ADR-0008](ADR-0008-basics-and-methods.md), the local NOEM response model, historical study constraints and prior evidence retain their meanings.

## Decision

1. Keep the existing `neural` method ID and provide an additional five-stage operator workspace. Layer order, dimensions, activation and residual choices are explicit data. Restrict composition to tested blocks with a common hidden width. Model identity covers the stack as well as its numeric weights. Preserve reading, writing and fingerprinting of earlier Fourier models.
2. Share mathematical and mesh contracts between differentiable fitting and portable prediction. The optional PyTorch import belongs to fitting and device inspection. Store detached binary64 arrays and verify the frozen numerical path. No Python expressions, plugin code or executable checkpoints are accepted by the model importer.
3. Allocate whole trajectories before fitting. Use training data for normalization and updates, a validation split for checkpoint selection and separate development ID/OOD partitions for repeated diagnostics. Freeze the model and evaluation protocol before reading final labels. Record limits separately from execution status. An imported model may have unknown training history.
4. Keep one compute worker for the local server. Reserve source history and parent fingerprints when launching a trial. Resume the same optimizer only against identical training data. A fine-tuning request creates a separate trial. Retain a recoverable best checkpoint and a latest checkpoint, a learning history and a clear cleanup scope.
5. Keep versions in local storage. The default quick fit is independent of saved and imported versions. An explicitly pinned simulation requires compatible weights. A changed checkpoint or missing version yields a visible error. Offline evaluation and simulation continue to use distinct evidence paths.

## Consequences and review

A constrained numeric format permits inspection and version checks without executing uploaded model code. It limits the supported layers and geometry. An editable plan and a stable fingerprint can reproduce the intended experiment when its files and dependencies are available. Different hardware, data outside this workspace and external model histories require independent verification. Retaining checkpoints and development observations consumes disk space. The user controls their removal.

Codex reviews this change in a separate pass against the product inventory. See the [plan and acceptance record](../../tasks/operators.md), [verification](../../reports/operators.md) and [operator guide](../../operators.md). Revisit these contracts before introducing conditional physics, cross-host workers, additional data roles or a new model schema. This decision grants no external approval.
