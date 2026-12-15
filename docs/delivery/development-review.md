# Internal evidence review

**Scope.** Codex exercises the owner's delegated engineering review under the [development workflow](../development/workflow.md). The [formal status](../STATUS.md) records accepted work through G2. Formal G3 starts with a written bilateral schedule and separate authorization for the reserved labels. Neither is present. The [access record](../../research/rehearsal/freeze.json) is a denial record. The independent study uses different physical identities.

## Read the evidence

Start with the [CPU examples](../development/toolbox.md), the [first interim report](../reports/interim-1.md) and [second interim report](../reports/interim-2.md). Use the [execution record](../../research/rehearsal/README.md) for the frozen input set, command history and interruptions. See the [transfer record](review.md) for restrictions and the [replay guide](local-replay.md) for the private kit.

The following checks run from the project root using CPython 3.14 and the standard library. They require no installed solver, model or label access. The first verifies the journal against the task graph. The second reports internal G2 coverage. The third compares every requirement with its plan entries, source digests, calibration and dependency evidence.

```sh
python -B tools/ss-os validate
python -B tools/ss-os cover G2
PYTHONPATH=tools python -S -B -m study.review --preflight
PYTHONPATH=tools python -S -B -m study.review
```

The fourth command compares the full review index in `research/rehearsal/review.json` with current evidence. The [review tool](../../tools/study/review.py) checks the recorded scope, file identities and paper-to-result links separately. A digest check can establish byte equality with a trusted record. It cannot establish authorship, a right to distribute an artifact or a scientific guarantee.

## Requirement review

The [requirements](../project/requirements.md) and [plan](../../research/plan.toml) own the card assignments. The links below identify the main evidence and the qualification a reader should retain for each finding.

| ID | Evidence and technical finding | Limit on use |
|---|---|---|
| R01 | The [interfaces](../architecture/solver-boundaries.md), [optional imports](../../tests/test_import.py) and [examples](../../examples/solve.py) support solver-specific contracts and detached outputs. | Use the trusted private checkpoints for learned paths. The shared comparison adapter covers only the three named families. |
| R02 | The [benchmark cards](../project/benchmark-cards.md) define steady Poisson, transient heat and periodic transport with separate parameter, data and geometry shifts. | Smooth, finite-dimensional inputs and fixed topology. |
| R03 | [Poisson](../../research/evidence/S05/check-01.md), [heat](../../research/evidence/S06/check-01.md) and [transport](../../research/evidence/S07/check-01.md) have solver and refinement evidence. The [data audit](../../research/evidence/S10/check-01.md) distinguishes field qualification from online accuracy. | DOLFINx P1 solves cover the two rectangle families. Transport uses analytic P0 reference projections and an independent conservative solver. |
| R04 | [Model selection](../development/stage1-models.md) and [training records](../../research/evidence/S11/check-01.md) give 2,000 updates per family, validation histories, fitted parameters and reload checks. | One training seed. The response networks use the known basis. Validation participated in selection. |
| R05 | The [allocation](../project/sampling-plan.md), [selection procedure](../../src/scientific_solvers/development.py) and [freeze](../../research/rehearsal/freeze.json) distinguish the original 1,440 identities from the 24 integration and 768 study groups. | The private kit includes 672 original development fields. No reserved label or numerical result from the reserved allocation supports this study. |
| R06 | [Poisson indicators](../reports/poisson-diagnostics.md) and the [Stage 2 calibration table](../reports/interim-2.md) document 64 calibration groups per family. Direct coverage and false acceptance have separate denominators. | A small residual can coexist with higher continuous error. Calibration performance alone cannot establish risk on new queries. |
| R07 | The [controller](../../src/scientific_solvers/strategy.py), [trajectory contract](../../src/scientific_solvers/trajectory.py) and [demonstration](../development/stage2-demo.md) distinguish the proposed action, execution and validation, with bounded correction and recovery. | An exhausted or cancelled solve has no usable complete field. Runtime acceptance leaves reference accuracy unverified. |
| R08 | [Schwarz coupling](../reports/poisson-strips.md), [heat projection](../development/heat-routes.md) and [transport flux sharing](../development/transport-routes.md) demonstrate interface consistency and fallback. | Two subdomains on a serial CPU. Changes in iterations and changes in wall time need separate evidence. |
| R09 | The [paired design](../development/research-matrix.md) prespecifies four primary routes and four mechanism variants per query. [Short integration](../../research/evidence/S23/check-01.md) exercises the full matrix before the larger study. | Families and shifts remain separate. Injected failures have their own population and cannot estimate ordinary failure incidence. |
| R10 | [Cost inputs](../../research/rehearsal/lifecycle-inputs.json) and the [cost model](../development/rehearsal-protocol.md#cost-model) separate one-time charges, cold setup, warm operation and exclusive stages. | A crossing with unequal quality is arithmetic only. An incomplete cell has no cost projection. Costs exclude human work, storage, environment setup and development pilots. |
| R11 | [Resources](../../research/rehearsal/resources.json), [notices](../../research/rehearsal/notices.json) and the [six-part inventory procedure](../../tools/study/bundle.py) cover the authorized local scope. | Rights, missing notices, target, recipient, actual transfer and receipt remain open. |
| R12 | The [protocol](../development/rehearsal-protocol.md), [independent integrations](../../tools/study/audit.py), [statistical checks](../../tools/study/crosscheck.py) and [reconciliation](../../tools/study/reconcile.py) retain misses, failed executions and skips. | Same-host replay and client witnessing remain distinct. A replicated numerical result gives no independent measurement of cold-start speed. |

## Internal disposition • 14 December 2026 UTC

The development work supports the numerical results and engineering demonstrations below. Codex reviewed the preserved evidence separately from implementation. These records cover the technical questions behind S25–S32 within the private scope. The formal cards keep their original prerequisites.

| Question | Evidence and result |
|---|---|
| Can the study run without official labels? | The [freeze](../../research/rehearsal/freeze.json) precedes dispatch. The disjoint draw contains 768 new physical groups. Runtime readers passed the denial checks. No request for an official result was executed. |
| Are the comparisons complete? | The [dispatch audit](../../research/rehearsal/dispatch.json) reconciles 24,612 scheduled queries. All 3,072 primary assignments returned. Of 3,072 ablations, 3,070 returned. Both interruptions remain visible. All 36 forced events behaved as expected. |
| What met the proposed thresholds? | The [quality table](../../research/rehearsal/results/quality.csv) shows 768/768 each for classical, corrected and hybrid. Neural reached 612/768. The [action table](../../research/rehearsal/results/policy.csv) has 189 direct hybrid accepts, 579 corrections and no nominal fallback. The largest hybrid errors were 3.981% ID and 0.883% on shifts. Zero observed false accepts supplies no rare-event guarantee. |
| Is the cost argument supported? | The [contrasts](../../research/rehearsal/results/effects.csv) show one lower paired hybrid time against classical and eleven higher. The only projected hybrid [crossover](../../research/rehearsal/results/cost.csv) was at 43,754 heat ID queries in one process. Its [sensitivity](../../research/rehearsal/diagnostics.json) makes extrapolation uncertain. All 863 inconclusive contrasts and both withheld projections remain visible. |
| Can the results be obtained from packaged code? | The [same-host CPU replay](../reports/reproduction.md) regenerated 672 reference fields, reloaded three models and compared 6,178 primary requests including interventions. All 6,154 returned fields matched byte for byte. The two missing ablation primaries stayed skipped. The [reconciliation](../../research/rehearsal/reconciliation.json) covers all 96 cells. The largest difference in an error statistic was 2.22e-16. |
| Does the report describe the evidence? | The [English report](../reports/final-research.md) and [PDF](../reports/final-research.pdf) show failures, policy behavior and both positive and negative results. The review checks the 48 printed primary rows against CSV and all 96 denominators against replay. The [presentation record](../../research/rehearsal/presentation.json) covers 16 pages, five figures and both viewers at desktop and mobile widths. |
| Can a reviewer exercise the workflow? | The [demonstration](review.md#demonstration-outline) uses the [restore guide](local-replay.md), 12 public examples, a separate 24-request recovery exercise, the [comparison viewer](../reports/study-explorer.html) and 38 selected field examples. A distinct archive digest and restoration record must identify the copy actually tested. |

The full index is specific to the recorded G2 state and open G3 scope. Recheck a later formal campaign against its own approved conditions, allowed roles, allocation, code and environment. Preserve this development record separately.

## Internal review boundaries

- Preserve the original internal technical reviews through S24, including [the S20 failure](../../research/evidence/S20/failure-01.md) and its [follow-up](../../research/evidence/S20/check-02.md).
- Treat the independent S25–S28 work as a development exercise under a fixed protocol. Apply the error limits to unrounded values, retain denominators and show incomplete rows. The [proposed schedule](../project/test-schedule-v2.md) remains unsigned.
- For S29–S32 distinguish testing on an existing local CPU prefix, replay in an approved target environment, a client-run record, actual transfer and acceptance. A separate local copy on the same disk does not test recovery from device loss.
- Keep the [open items](../project/decision-log.md) and [deviation register](review.md#deviations-and-external-dependencies) with the technical findings. No client contact, publication, service deletion or rights decision follows from this review.
