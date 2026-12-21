# Scientific Solvers · Second interim technical report

14 December 2026 UTC · Stage 2 · Private technical review draft

**The largest observed reliability gain came from detecting parameter extrapolation.** On two new conductivity cases and two speed cases, pure operator errors reached 26.0% and 64.0% respectively. The full hybrid used numerical correction on every shifted query and met the proposed limits on all 24 development inputs. The classical and unconditional correction controls also met those limits. The present experiments give no general speed guarantee. Two groups per population are enough to exercise the code and far too few to estimate reliability precisely.

The [first interim report](interim-1.md) established the [operator checkpoints](../../research/contracts/stage1-models.json) and independent data allocations. This report describes the subsequent coupling, decision rules and recovery experiments. See the [demonstration](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage2-demo.md), [review record](stage2-review.md) and [evidence index](../../research/contracts/interim-2.json). No formal final evaluation, external review, release or transfer occurred.

## 1. Decision process

The [CPU toolbox](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/toolbox.md) separates classical solvers, trained operators, diagnostics and the controller. A query supplies physical inputs only. The controller checks structural validity and membership of the calibration support. Direct acceptance requires an admissible empirical indicator and problem-specific invariants. A shifted input requires a numerical solve. An invalid prediction is discarded. The controller permits one correction and one classical recovery, each covering the remaining suffix in a transient problem. Successful execution, runtime validation and offline reference accuracy have separate records.

**Table 1 · Independent calibration.** Each row uses 64 physical groups disjoint from training and validation. Subtract the positive part of the rank-62 observed excess of error over indicator from 0.05. Each trajectory contributes one excess. The resulting cutoff can only tighten the raw threshold. Sources are the [Poisson](../../research/contracts/poisson-calibration.json), [heat](../../research/contracts/heat-calibration.json) and [transport](../../research/contracts/transport-calibration.json) records.

| Family | Indicator cutoff | Within cutoff | Measured false accepts |
|---|---:|---:|---:|
| poisson | 0.04743467 | 64/64 | 0 |
| heat | 0.04810001 | 64/64 | 0 |
| transport | 0.05000000 | 63/64 | 0 |

Zero observed misses on the calibration allocation cannot quantify conditional risk on new queries. The margin is tied to the specified resolution, preprocessing, weights, invariant checks and problem distribution. No general PDE error bound follows. Validation and the new development examples remain separate from threshold fitting.

## 2. Coupled algorithms

### Elliptic

The [Poisson solver](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/hybrid-routes.md) uses DOLFINx P1 assembly, 32 intervals per coordinate and two overlapping vertical strips. Each predicts independently at physical nodes. After boundary and overlap checks, blend with a linear ramp. Evaluate the assembled residual ratio and boundary trace. The [indicator experiment](../../research/evidence/S17/check-01.md) also tested a cheaper finite-difference stencil. On 32 validation queries both accepted all proposals. Measured diagnostic totals were 3.26 s for assembly-based evaluation and 0.273 s for the stencil. The current policy uses the system that also supports the numerical recovery path.

Use multiplicative Schwarz with principal-block LU, shared conforming trace and weak residual checks. The [overlap experiment](poisson-strips.md) varied one, two and four mesh layers on each side and two termination tolerances. It rejected 18 deliberately inconsistent prediction pairs. Neural starting fields reduced the local solves from 758 to 588 across the matched cases, while the timed work rose from 0.095 s to 0.463 s. Local inference and joining can consume more than the saved iterations. The integrated route uses four layers, 40 sweeps at most and one cold global CG fallback.

### Parabolic

The [heat solver](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/heat-routes.md) works with the fluctuation above ambient temperature. The two strips forecast all 64 backward Euler endpoints. After overlap checks, project the direction v by the scalar (vᵀ M w_old)/(vᵀ (M+hK)v). The projection enforces the energy identity along one direction. Independently track cumulative relative equation defects, the largest scalar adjustment, external trace, energy loss and absolute energy-balance residual. On rejection recompute the uncommitted interval and the remaining trajectory with Schwarz. Failed local work restarts global CG from the same trusted state. Each successful interval commits once.

In eight independent validation cases, disabling direct acceptance and integrating with the strip correction gave a maximum checkpoint difference of 7.35e-12 from global integration. The direct hybrid difference reached 4.08e-4. Every committed numerical or projected step met its energy criterion. The retained time history distinguishes propagation error from a one-step defect.

### Hyperbolic

The [transport solver](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/transport-routes.md) uses 512 periodic P0 cells and both signs of velocity. The classical comparator is conservative first-order upwind. Two half-domains forecast midpoint averages with halos. Validate the duplicate halo and face forecasts, then use a single oriented flux on each shared face. A quadratic filter bounds the discrete energy by limiting the flux departure from upwind. Every update uses the same old state. The indicator accumulates relative unfiltered changes against upwind. This safety mechanism incurs an explicit low-order update even on direct acceptance.

The numerical correction restricts the forecast remainder around a Lax–Wendroff flux, then enforces the same energy condition. A failed correction uses pure upwind. Check mass, half-domain balance, integrated cell conservation and CFL. The eight signed validation trajectories exhibited hybrid mass drift at most 1.67e-16. Matched partitioned and monolithic flux computations gave identical fields in that experiment. No result here covers discontinuities or inflow boundaries.

## 3. Paired development comparison

**Table 2 · Worst continuous relative L2 error in each two-group cell.** The [comparison record](../../research/contracts/integration-evidence.json) covers a new disjoint allocation, with each method evaluated on the same groups. The [physical assessment](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/src/scientific_solvers/physical_metrics.py) includes the Jacobian for rectangles and physical cell widths for longer periods. It uses degree 12 checked against 8. For transients the primary error is the maximum over t = 0.0625, 0.125 and 0.25. Assess the initial projection and trapezoidal ratio separately. Pass counts use the unrounded 0.05 ID and 0.10 shifted thresholds. Condition denotes a constant trace, an ambient offset or a third harmonic respectively. The geometry axis preserves topology.

| Family | Method | ID | Parameter | Condition | Geometry | Passed |
|---|---|---:|---:|---:|---:|---:|
| poisson | classical | 0.002729 | 0.002738 | 0.001559 | 0.002714 | 8/8 |
| poisson | neural | 0.002977 | 0.260321 | 0.001381 | 0.003074 | 7/8 |
| poisson | corrected | 0.002729 | 0.002738 | 0.001559 | 0.002714 | 8/8 |
| poisson | hybrid | 0.002977 | 0.002738 | 0.001559 | 0.002714 | 8/8 |
| heat | classical | 0.002158 | 0.003817 | 0.001504 | 0.002215 | 8/8 |
| heat | neural | 0.002392 | 0.005174 | 0.001365 | 0.002351 | 8/8 |
| heat | corrected | 0.002158 | 0.003817 | 0.001504 | 0.002215 | 8/8 |
| heat | hybrid | 0.002077 | 0.003817 | 0.001504 | 0.002215 | 8/8 |
| transport | classical | 0.005028 | 0.011836 | 0.012176 | 0.005573 | 8/8 |
| transport | neural | 0.004549 | 0.640408 | 0.070792 | 0.013065 | 6/8 |
| transport | corrected | 0.003863 | 0.004982 | 0.005492 | 0.003778 | 8/8 |
| transport | hybrid | 0.003924 | 0.004982 | 0.005492 | 0.003778 | 8/8 |

The six full-hybrid ID queries accepted directly. The eighteen shifted queries used bounded correction. The main adverse result is the large pure-operator extrapolation error on conductivity and signed speed changes. Each problem's shift can be recognized from the supplied inputs. Strong hybrid results here do not imply that the controller can detect hidden distribution shifts. The strong classical baseline limits the case for extra complexity.

**Table 3 · Indicative median query milliseconds.** These are separate eight-group ID validation exercises, with single-trial timing including first calls but excluding checkpoint loading. The clocks include their own stage costs. See [Poisson](../../research/contracts/poisson-routes.json), [heat](../../research/contracts/heat-routes.json) and [transport](../../research/contracts/transport-routes.json). Different method order and process startup effects preclude a definitive speed ranking.

| Family | Classical | Neural | Corrected | Hybrid |
|---|---:|---:|---:|---:|
| Poisson | 25.80 | 1.69 | 38.21 | 38.16 |
| Heat | 27.43 | 2.59 | 30.01 | 24.43 |
| Transport | 7.48 | 1.08 | 18.11 | 18.29 |

The transport route guide rounded its corrected median twice. Table 3 uses a single rounding from the stored seconds and supersedes that displayed 18.12 ms figure.

For heat the repeat hybrid median reached 27.17 ms. A small apparent gain is sensitive to measurement noise. In Poisson and transport the full hybrid was slower than the classical comparator in these runs. Offline costs, cold starts, paired timing repeats, uncertainty and amortization require a larger study.

## 4. Recovery and readiness

The [integrated exercise](../../research/evidence/S23/check-01.md) ran 192 nominal observations, including four paired ablations, and 36 separate interventions. All twelve held-out role requests were denied in each worker. The stress tables keep failed attempts, cancellations and timeouts in the denominator. The [demonstration](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage2-demo.md) repeats successful and failed recovery on all three families. Neither exercise estimates deployed failure frequencies.

The [comparative proposal](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/research-matrix.md) pairs interventions with controls, separates ID from three OOD populations and preserves each trajectory as one sampling unit. A development rehearsal can use a separate seed. Formal release remains subject to [written conditions and independent access authority](../project/test-schedule-v2.md). Remaining uncertainties include the host specification, client environment, reconstruction and witnessing, IP and transfer conditions, and external review of any material change.
