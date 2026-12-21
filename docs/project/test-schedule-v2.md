# Proposed Stage 1 Acceptance Certificate test schedule

**Revision 0.2 · 14 December 2026 · UNSIGNED · technical proposal**

This revises the [initial schedule](test-conditions.md) for discussion following the [validation study](../reports/stage1-comparison.md). The [brief](../references/sources.md) calls for written test conditions recorded with the Stage 1 certificate. The 5% ID and 10% OOD figures remain reference targets. Neither party has recorded an agreement here. The [machine-readable draft](../../research/contracts/test-definition-draft.json) carries no release authority.

## Population and methods

Apply the equations and domains on the [benchmark cards](benchmark-cards.md). Use physical parameters at millionth precision from the [allocation](sampling-plan.md), seed 20261214, with membership from the [dataset manifest](../../research/contracts/stage1-datasets.json). All cases below are separate from the 128 training, 32 validation and 64 calibration groups per family.

| Family | ID | Parameter shift | Condition shift | Geometry shift |
|---|---:|---|---|---|
| Poisson | 64 | 32 low and 32 high conductivity | 64 constant nonzero traces | 64 rectangles |
| Heat | 64 | 64 high diffusivities | 64 ambient shifts | 64 rectangles |
| Transport | 64 | 64 high speed magnitudes | 64 additive third modes | 64 longer periods |

Balance transport signs 32/32 in each column. Keep one shift per group. Pair four routes on each of 768 groups. Report 48 cells and 3,072 primary outputs. Compare a tuned classical route, a trained operator, prediction plus bounded numerical correction and the complete decomposed hybrid. Apply proposed attainment to the **complete hybrid** in each of its 12 cells. The other routes and predeclared ablations receive their own tables. Use independent development trials for tuning. No test cases may choose a mesh, method, model, diagnostic or threshold.

## Proposed execution envelope

Use a named Linux x86-64 CPU host, one real float64 MPI rank, one intra-op thread, no competing jobs, at least 16 GiB installed memory, 2 GiB peak worker RSS limit and 30 s per whole query. Record actual CPU, affinity, software, device and timer before use. The [development host](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/runtime-checklist.md) is a candidate only. Include failure, retry and synchronization in elapsed time. Time one cold run and three warm runs in balanced rotating order. Use warm run one for accuracy, retain discrepancies and flag any disagreement for review. Report median and p95 with paired case-level resampling. Account separately for process startup, model load, data generation, training, calibration and tuning.

Start comparisons on 32 subdivisions per axis for rectangle P1 outputs. Heat uses 64 backward Euler steps. Use 512 periodic P0 cells for transport and round the required upwind steps up to a multiple of four with CFL at most 0.5. Propose at most one correction and one classical fallback per hybrid query. Freeze solver tolerances, refinement levels, interface conditions, retry budgets and exact configurations after development and before test release. Numerical references must pass their own 0.5% ID and 1% OOD checks. Score against the continuous analytic solution offline. Keep reference stores unmounted during execution.

## Statistic and worked cases

Report absolute spatial L2 error E and reference norm N in physical coordinates. Form E/N when N exceeds 1e-12. For Poisson score the steady field. For heat and transport record the initial field and score the maximum over t = 0.0625, 0.125 and 0.25. Require all observations. Record the trapezoidal ratio in [revision 0.1](test-conditions.md) separately. In S13 the late transport miss would have disappeared under the weighted statistic.

Compare unrounded values to the cell limit, including equality. A measured exceedance fails. Otherwise any missing required measurement leaves accuracy unverified. Only a successful complete field within threshold passes. Count scheduled cases once including unrun, timed out, failed and unverifiable cases. Report pass fraction, measured errors and failures separately. Show descriptive 95% Wilson intervals and false accepts per accepted query and per scheduled query. A zero denominator is undefined. Proposed complete attainment requires 64/64 per full-hybrid cell. Always retain reasons and complete cost records.

| Illustrative ID query | Execution | Accuracy | Passes / scheduled | Measurable primary error |
|---|---|---|---|---|
| Corrected steady field with E=0.1 and N=2 | SUCCESS | PASS | 1/1 | 5% |
| Near-zero steady field with E=1e-14 and N=1e-12 | SUCCESS | UNVERIFIED | 0/1 | Undefined |
| Complete heat trajectory with positive errors 3%, 6%, 4% | SUCCESS | FAIL | 0/1 | 6% |
| No returned solution before the time limit | TIMED_OUT | UNVERIFIED | 0/1 | Undefined |
| Linear solver fails after all permitted attempts | FAILED | UNVERIFIED | 0/1 | Undefined |

These five arithmetic examples give one pass among five scheduled attempts and two measurable primary errors with mean 5.5%. They span different problems for illustration. Formal reporting never pools families to cover a missed cell.

## Reproduction and open records

Require identical query, code, environment, model, normalization, calibration and protocol digests on the approved replay target. Compare execution and validation statuses exactly. For replayed float64 fields propose absolute tolerance 1e-10 plus relative tolerance 1e-8 times the original magnitude, and 1e-8 absolute tolerance on scalar error statistics. Tolerance cannot change an accuracy decision. Report timing distributions separately. Investigate discrepancies without replacing groups, changing targets or overwriting observations.

| Record | Current disposition |
|---|---|
| Certificate schedule, both parties, signatories, date and agreed exceptions | OPEN · no bilateral written record |
| Final test authorization, access log and frozen artifact identities | OPEN · separate controlled release at S25 |
| Actual target, reconstruction operator, witness, replay report and minutes | OPEN · local self-review only |
| Bracketed Stage 3 provision and referenced parent §3.6.2(a) | OPEN · interpretation unresolved independently of the test schedule |

Record any replacement text and signed version separately. See [A3–A6](decision-log.md) for the applicable open items.
