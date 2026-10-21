# ADR-0001: Results, actions, execution and validation

- Status: Accepted
- Decision date: 2026-10-20
- Decision owner: project owner
- Approval evidence: the owner's explicit agreement to the separated concepts in the planning conversation.
- v14 editorial clarification: remove the earlier accidental prohibition on all reference-based training/calibration; distinguish unknown accuracy from execution failure. These clarify the intended leakage boundary, not a new empirical guarantee.

## Decision

| Concept | Responsibility |
|---|---|
| `Solution` | Mathematical result and its representation/provenance; not execution status or an accuracy certificate |
| `SolveReport` | Execution facts: status, path, convergence/failure details and timing/cost |
| `ValidationReport` | Assessment against declared criteria; include assessment scope, metric, reference or evidence identity, and limits |
| `RunRecord` | Persistent links among configuration, versions, artifacts, reports and output identifiers |
| `Action` | `ACCEPT`, `ADAPT`, `CORRECT`, `FALLBACK` |
| `ExecutionStatus` | Successful, failed, timed out or cancelled execution; precise enum fields require the API task |
| `ValidationStatus` | `PASS`, `FAIL`, `UNVERIFIED` relative to a stated criterion |

Do not introduce `SolveResult` as a second public name for `SolveReport`. These are conceptual boundaries, not a requirement to implement seven classes immediately. A small manifest is sufficient until real reuse justifies a schema.

`FAIL` is not a fifth hybrid action. A policy that exhausts its budget stops with a terminal execution outcome. A missing reference gives unknown reference error, not automatically a failed computation. Runtime acceptance can coexist with `ExecutionStatus.SUCCESS` and no offline accuracy assessment; never present it as proven reference-error compliance.

## Online/offline information boundary
Runtime policy may use problem/query data, predicted fields, calibrated indicators, residuals, uncertainty estimates, solver status and cost estimates available for that query. It must not read the query's hidden reference solution, realized reference error or final-test label to select an action.

Training reference solutions are legitimate supervision on the training split. Validation data may support model selection. A disjoint calibration split (or a declared non-overlapping portion of validation data) may use reference errors to select reliability thresholds. Final ID/OOD test labels are reserved for frozen offline evaluation, never tuning or runtime control. Any offline OOD-development/calibration population must be separately declared; final OOD tests remain held out.

A ValidationReport must distinguish a runtime-indicator criterion from a reference-based error criterion. Passing one must not imply passing the other. Numerical fallback can fail and needs its own execution checks; it is not an unconditional accuracy certificate.

## Verification
T003/T006 test execution and validation independently, deny reference-store access to the runtime path, and demonstrate that changing final-test labels cannot alter a fixed policy's actions. Precise public fields and serialization remain subject to tested API proposals.
