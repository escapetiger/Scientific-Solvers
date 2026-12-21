# Scientific Solvers · First interim technical report

14 December 2026 · Stage 1 · Private review draft

**Main finding.** The toolbox generated qualified numerical reference fields and trained a reproducible CPU neural operator for each of three smooth problem families. All classical validation runs met the proposed 5% target. The neural transport route missed one trajectory at the final checkpoint. A separate forced Poisson correction reduced the algebraic residual while slightly increasing the continuous error. These two observations motivate checkpoint-aware diagnostics and explicit assessment of correction quality in Stage 2.

This report concerns development validation. No final evaluation or client reproduction took place. The [evidence index](../../research/contracts/interim-1.json) identifies the files behind each table and the [review record](stage1-review.md) distinguishes local results from external decisions.

## 1. Scope and methods

The [three benchmark cards](../project/benchmark-cards.md) define a steady elliptic problem with two forcing modes, a parabolic problem with a two-mode initial field and signed periodic advection. The physical parameters include amplitude, harmonic mix, material coefficient or velocity and domain size. Geometry changes preserve topology. This setting exercises the numerical and workflow contracts. It does not cover heterogeneous media, shocks or arbitrary geometry.

The toolbox separates [solvers, analysis and policy](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/architecture/solver-boundaries.md). Classical paths use FEniCSx for the two P1 triangle families and conservative finite volumes for P0 cell averages. The optional PyTorch operators learn a frequency response from physical input modes. Offline assessment integrates the reconstructed field against the analytic solution across the physical domain. An execution report, policy action and accuracy assessment remain independent. Calibration and final reference stores do not enter the training mounts or the comparison worker.

## 2. Data and qualification

**Table 1 · Independent physical groups.** Source [dataset manifest](../../research/contracts/stage1-datasets.json) and [offline audit](../../research/evidence/S10/check-01.md). ID and the three single-axis shifts are reserved for later assessment.

| Family | Train | Validation | Calibration | ID | Parameter | Condition | Geometry | Qualified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Poisson | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |
| Heat | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |
| Transport | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |

All 1,440 production attempts in this private research allocation qualified on their first attempt. Mesh levels, observations and replays contribute no additional groups. Continuous relative L2 qualification limits were 0.5% for unshifted cases and 1% for shifted cases. Reference generation used 64 Poisson subdivisions per axis, 32 heat subdivisions with 128 backward Euler steps, and 512 transport cells. For transport the [earlier upwind trial](../../research/evidence/S08/check-01.md) missed the ID qualification limit. Its failure remains recorded. The accepted reference path projects the translated analytic initial profile into physical cell averages. Upwind remains a separate classical runtime route.

Generation took 154.15 s of local wall time. One verified working copy contains 280,693,000 bytes. A same-disk private replica matched all file digests. The audit repeated a training solve in each family, recomputed train-only statistics, checked every disposition and tested denied reads. Independent disaster recovery remains open.

## 3. Learned operators and paired validation

The [model manifest](../../research/contracts/stage1-models.json) and [training audit](../../research/evidence/S11/check-01.md) cover one trial per family. Each used CPU float64, seed 20261215, 2,000 Adam updates and 21 validation observations including initialization. The chosen steps were 1,800 for Poisson, 1,900 for heat and 2,000 for transport. A fresh process reloaded each selected checkpoint with zero maximum drift on the stored example. The models encode the known input basis and use fitted response networks. Their results concern this finite-dimensional input space.

**Table 2 · Validation against the continuous solution.** Source [paired ledger](../../research/contracts/validation-results.json). The comparison uses 32 subdivisions per axis for both rectangular outputs, 64 heat steps and 512 transport cells. Each method receives the same 32 physical groups per family. Measure steady relative spatial L2 or maximum relative error over times 0.0625, 0.125 and 0.25. Assess the initial projection separately. Evaluate the 5% threshold before rounding.

| Problem | Route | Passes | Mean error | Worst error | Median wall ms |
|---|---|---:|---:|---:|---:|
| Poisson | Classical | 32/32 | 0.280% | 0.297% | 33.36 |
| Poisson | Neural | 32/32 | 0.408% | 3.698% | 1.65 |
| Heat | Classical | 32/32 | 0.211% | 0.236% | 49.33 |
| Heat | Neural | 32/32 | 0.230% | 0.248% | 2.23 |
| Transport | Classical | 32/32 | 0.569% | 0.846% | 7.31 |
| Transport | Neural | 31/32 | 1.848% | 9.201% | 1.38 |

All 192 executions returned fields. The [comparison report](stage1-comparison.md) includes uncertainty, tail latency, model load and timing boundaries. First-use compilation, untuned baselines, different errors and reuse of validation for selection limit comparisons. A single measured attempt per route and group cannot support a production speedup claim. The transport miss had a time-weighted error below 5%. A checkpoint maximum caught the late excursion.

## 4. Preliminary correction and next experiments

The [forced trace](../../research/contracts/validation-results.json) covers a deliberately rejected neural field on the first Poisson validation input. CG with Jacobi preconditioning converged after 91 of 256 allowed iterations. The algebraic residual fell from 0.001904 to 9.27e-13, while continuous relative L2 increased from 0.190% to 0.285%. Both fields passed. The experiment demonstrates the correction path without estimating a natural rejection rate. The assembled residual measures the discrete system. It cannot certify continuous solution accuracy.

Next compare the residual with a cheaper diagnostic, fit thresholds on independent calibration cases and report false acceptance and coverage. Exercise bounded recovery under rejection, cancellation, timeout and failed solves. Extend interface coupling to all three families before the four-way comparison. Preserve the observed adverse cases as development evidence.

## 5. Reproduction and review

The [local demonstration](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage1-demo.md) provides separate data and inference commands. The [runtime checklist](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/runtime-checklist.md) specifies native and optional dependencies. Source, data and model artifacts remain private. The [draft test schedule](../project/test-schedule-v2.md) proposes 5% ID and 10% OOD for the complete hybrid on the agreed population. The assignment of binding conditions to the Stage 1 certificate, final test access, client review, witnessing and external transfer are open. No signed acceptance is recorded.
