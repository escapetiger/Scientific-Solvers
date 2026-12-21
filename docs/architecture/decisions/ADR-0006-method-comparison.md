# ADR-0006 · Workbench studies with multiple methods

**Accepted** on 16 December 2026 by Codex under the [internal development delegation](../../development/workflow.md#codex-delegation). The owner requested simultaneous selection, simulation and comparison figures. Codex selected the data format, scheduling and observation rules and performed a separate self-review.

## Context

The [PDEBench product scope](ADR-0005-pdebench-scope.md) supplies four methods on two mesh types. The existing CG control runs after a forward solve and uses the result mesh. A method comparison needs independent choices, a shared physical query and aligned plots even when DG has coincident vertices or NOEM adds private vertices.

## Decision

A version 1 workbench study may specify an ordered `methods` array of two to four distinct method IDs. Existing `method` studies, downloads and controls keep their semantics. Supplying both keys is invalid. The new form requires a comparison-capable server. Earlier releases reject that form. The CLI and the Python `solve` function retain single-result contracts. No earlier ADR is superseded.

Keep one job per server. Load the common inputs once per parameter value. Execute methods in a bounded thread pool inside the cancellable worker process. Report progress and store each completion under its original case and method index. Keep run failure, cancellation, a saved field and accuracy evidence distinct. The browser observes stored results through the [workbench endpoints](../../COMMANDS.md#multi-method-workbench) after the job ends.

Display a single scalar at a shared instant on a nested partition. Preserve both traces of a DG jump. Evaluate the others on the NOEM partition when present. Compute full-domain spatial L² differences with the simplex mass formula. Allow any successful method as the baseline. This observation supplies no model selection, training example or accuracy decision.

## Consequences and review

Four separate jobs could use different inputs or evict partial results independently. A process per method would require additional copies of the input and separate cancellation. Threads share immutable input and start together. Resource contention and the Python interpreter can limit speed. The workbench therefore reports both elapsed job time and overlapping forward times. Sequential parameter cases bound concurrent memory use.

Review the [implementation](../overview.md#multiple-methods-in-one-study) and [verification record](../../reports/pdebench-comparison.md) before changing the nested partition, adding independent method meshes or altering storage lifetimes. Those changes would require new alignment and resource checks.
