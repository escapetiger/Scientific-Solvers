# Requirements-to-evidence matrix

This is an engineering evidence index, not a contract amendment. Scope follows [the current source-based summary](scope-and-deliverables.md); experiments must cite their final approved specification.

| ID | Requirement | Planned evidence | Task |
|---|---|---|---|
| R01 | Independent, reusable classical/neural interfaces | Core-only import, adapter contracts, two producers | T001–T003 |
| R02 | Elliptic, parabolic and hyperbolic parameterized benchmarks | Three specifications, reference methods, time/space convergence as applicable | T004 |
| R03 | FEniCSx classical integration and trusted references | Poisson convergence; PETSc status; configurations/provenance | T002, T004 |
| R04 | Neural training, checkpoints, inference and trained weights | Replayable small run, save/restore, ID evaluation, artifact hashes | T005 |
| R05 | Predefined splits and agreed OOD changes | Group-level split manifest, separate calibration, final tests isolated | T004–T005 |
| R06 | Reliability evidence with declared limitations | Calibration versus validation errors; false acceptance and coverage | T006 |
| R07 | Bounded accept/adapt/correct/fallback | Traces, termination budgets, success/failure/timeout tests | T006 |
| R08 | Domain-decomposition hybrid research | Coupling specification, interface checks, fallback and ablation | T007 |
| R09 | Four-way scientific comparison | Paired common tasks, fixed quality/timing protocol, repeated experiments | T008 |
| R10 | Complete stage and lifecycle costs | Data/train/infer/diagnose/correct/fallback/transfer costs; query-count analysis | T005–T008 |
| R11 | Source, weights, data/generators, documentation and report | Delivery inventory with license/provenance and checksums | T008 |
| R12 | Reproducible and honest evaluation | Clean-environment replay, disclosed skips/failures/limits | All; final T008 |

## Acceptance record
For each final result record: requirement ID, protocol revision, source commit/dirty status, artifact identifiers, command, environment/hardware identity, actual outcome, and limitations. A local run, a CI run, a source review, and an owner-reported result are different evidence types.

The approximately 5% ID and 10% OOD reference targets concern final system outputs under agreed conditions, not a guarantee for every neural prediction. Define how failures, abstentions, near-zero solutions and transient checkpoints enter aggregate results. Do not omit failed cases from quality/latency summaries.

No raw run paths or completed evidence entries are invented in this baseline. Task completion supplies the actual links.
