# Requirements-to-evidence matrix

## Internal readiness and client review evidence

The [work packages](../tasks/solo-work.md) specify checks. Each review requires evidence from all listed members and their inputs, compatible artifacts at each handoff and a recorded review disposition. Missing or stale evidence leaves the affected item open. The R identifiers below map each requirement to current work.

| Client review / internal readiness | Brief requirement | Required packages | Evidence for review |
|---|---|---|---|
| Stage 1 · M4 / D3 | SoW §§3–4, toolbox and three classical families | S01–08 | Decision register, contracts, automated examples, refinement and pilot cost records |
| Stage 1 · M4 / D3 | Data, trained models, generalisation and initial hybrid | S09–13 | Three split catalogs, quality ledger, model bundles, baselines, initial correction |
| Stage 1 · M4 / D3 | Deliverable E1 and §3.5 | S14–16 | Interim report with settings and sizes, demo, written test conditions and certificate status |
| Stage 2 · M6 / D4 | SoW §3, coordinated Poisson solve | S17–20 | Calibration, local coupling, scheduling, correction and fallback traces |
| Stage 2 · M6 / D4 | Transient extensions and E2 | S21–24 | Heat and transport trajectory evidence, integrated examples, second interim report |
| Stage 3 · M8 / D6 | SoW §§4–5, comparative science | S25–28 | Frozen protocol, access log, paired observations, OOD, ablations, repeated runs, statistics |
| Stage 3 · M8 / D6 | Reproduction, delivery and final review | S29–32 | Reproduction record, English report, verified inventory, demonstration and issue register |

### Deliverable and acceptance checks

| Group | Producers | Verification before handoff |
|---|---|---|
| A · Python toolbox | S03–07, S18–23 | S29 installs in the agreed environment, invokes modules and demonstrates complete hybrid examples with automated validation |
| B · Trained operators | S11, S15 | S29 reloads weights with model and training settings and runs inference with the supplied programs |
| C · Benchmarks | S05–10 | S29 runs generation and loading, checks reference fields and split documentation against the manifest |
| D · Technical documentation | S04, S15, S23 | S29 follows installation, configuration, interface and user instructions without undocumented local steps |
| E · Two interim reports | S16, S24 | S31 verifies both reviewed versions and corresponding evidence inventories |
| F · English research report | S28, S30 | S29 and S32 compare core reproduced results against stated tolerances and audit conclusions, limitations and recommendations |

D3, D4 and D6 are internal baseline checkpoints. Earlier packages use the same evidence requirements. Track client minutes, certificate status, witnessed reproduction and receipt separately. S01 records outstanding delivery-form requirements under the referenced main agreement. S31 checks project IP, third-party notices and recipient authorization for each group. S32 records actual delivery dates, written deviations and review outcomes. Refer contractual acceptance questions to the owner with the applicable agreement and evidence. Internal checks alone cannot establish client acceptance.

### Compatibility checks across packages

| Boundary | Required match | On mismatch |
|---|---|---|
| S05–08 → S10 → S11 | Equation version, physical units, group identity, time grid, field representation and normalisation | Quarantine affected groups and rebuild dependent evidence |
| S11 → S17–23 | Model and preprocessing hashes, mesh, diagnostic version, trajectory semantics and thresholds | Withhold affected acceptance decisions and recalibrate |
| S14 → S25–28 | Written populations, metrics, budgets, aggregation, failure rules and timing boundaries | Hold release or flag deviation and retain original observations |
| S28 → S29–32 | Source revision, environment, fields, run identifiers, table scripts and report values | Reconcile before delivery and preserve discrepancy records |

## Requirements by work package

This is an engineering evidence index, not a contract amendment. Scope follows [the current source-based summary](scope-and-deliverables.md); experiments must cite their final approved specification.

| ID | Requirement | Planned evidence | S cards |
|---|---|---|---|
| R01 | Independent, reusable classical/neural interfaces | Core-only import, adapter contracts, two producers | S03, S04, S15, S18, S23, S29 |
| R02 | Elliptic, parabolic and hyperbolic parameterized benchmarks | Three specifications, reference methods, time/space convergence as applicable | S02, S05, S06, S07, S09, S10, S14, S16 |
| R03 | FEniCSx classical integration and trusted references | Poisson convergence; PETSc status; configurations/provenance | S05, S06, S07, S10 |
| R04 | Neural training, checkpoints, inference and trained weights | Replayable small run, save/restore, ID evaluation, artifact hashes | S08, S11, S13, S15, S16, S29 |
| R05 | Predefined splits and agreed OOD changes | Group-level split manifest, separate calibration, final tests isolated | S02, S08, S09, S10, S14, S16, S25, S26 |
| R06 | Reliability evidence with declared limitations | Calibration versus validation errors; false acceptance and coverage | S09, S13, S17, S20, S21, S22, S23, S24, S27, S28 |
| R07 | Bounded accept/adapt/correct/fallback | Traces, termination budgets, success/failure/timeout tests | S03, S18, S20, S21, S22, S23, S24 |
| R08 | Domain-decomposition hybrid research | Coupling specification, interface checks, fallback and ablation | S19, S20, S21, S22, S23, S24, S27 |
| R09 | Four-way scientific comparison | Paired common tasks, fixed quality/timing protocol, repeated experiments | S12, S13, S14, S20, S23, S25, S26, S27, S28, S30 |
| R10 | Complete stage and lifecycle costs | Data/train/infer/diagnose/correct/fallback/transfer costs; query-count analysis | S08, S09, S11, S12, S13, S17, S18, S19, S23, S26, S27, S28, S30 |
| R11 | Source, weights, data/generators, documentation and report | Delivery inventory with license/provenance and checksums | S01, S04, S10, S15, S16, S24, S29, S30, S31, S32 |
| R12 | Reproducible and honest evaluation | Clean-environment replay, disclosed skips/failures/limits | S01, S04, S12, S14, S15, S16, S24, S25, S28, S29, S30, S31, S32 |

## Acceptance record
For each final result record: requirement ID, protocol revision, source commit/dirty status, artifact identifiers, command, environment/hardware identity, actual outcome, and limitations. A local run, a CI run, a source review, and an owner-reported result are different evidence types.

The approximately 5% ID and 10% OOD reference targets concern final system outputs under agreed conditions, not a guarantee for every neural prediction. Define how failures, abstentions, near-zero solutions and transient checkpoints enter aggregate results. Do not omit failed cases from quality/latency summaries.

Record current evidence with the [development OS](../OS.md). Each generated S card shows the latest claims and handoff.
