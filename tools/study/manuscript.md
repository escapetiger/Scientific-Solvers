# Reliability and cost in hybrid PDE solvers

{{subtitle}}

When can a learned proposal finish a solve accurately, and when does checking it cost more than it saves? We compare four routes for Poisson, heat and periodic transport on a shared CPU.

> **Principal result.** {{principal}}

{{headline}}

Each entry gives hybrid passes out of scheduled cases and the largest measured error. The proposed relative error limits are 5% in distribution (ID) and 10% under each separate shift.

### What changes in practice

{{implications}}

### How to read the evidence

Sections 1–4 define the problems and methods. Sections 5–7 report each equation. Sections 8–13 compare mechanisms, reliability and cost. Sections 14–15 cover verification, use and limitations.

**Study status.** Independent development data. The proposed test schedule remains unsigned. Official labels stayed sealed. Client acceptance and target qualification remain open.

{{cover_identity}}

<!-- page -->

## 1. Physical problems and populations

All three nondimensional families live on simple domains. Write ξ = x/L. The rectangular problems occupy (0,L) × (0,1). Define φₘ = sin(mπξ) sin(πy) and λₘ = π²[(m/L)² + 1] for m = 1, 2. A nonzero b prescribes a constant Dirichlet trace. These manufactured solutions permit a continuous error measurement independent of the discrete scheme.

### Poisson · steady diffusion

**−κ Δu = A(λ₁φ₁ + βλ₂φ₂).** The reference is b + (A/κ)(φ₁ + βφ₂). Changing conductivity at fixed forcing tests extrapolation of the inverse response. The classical comparator solves a conforming piecewise-linear finite element system.

### Heat · transient diffusion

**∂ₜu − κ Δu = 0.** The initial state is b + A(φ₁ + βφ₂). Each mode decays by exp(−κλₘt). The reference uses the actual physical width. The discrete baseline advances the fluctuation u − b by backward Euler with a consistent mass matrix.

### Transport · conservative translation

**∂ₜu + c ∂ₓu = 0** on the period [0,L). Use θ = 2π((x − ct)/L − phase). The translated profile is A(sin θ + β sin 2θ) + γ sin 3θ. The third amplitude is additive. A positive or negative c determines the upwind direction. Cell averages use physical edges.

### Single-axis changes

| Family | In distribution | Parameter | Condition | Geometry |
|---|---|---|---|---|
| Poisson | κ 0.5–2 | 0.25–0.4 or 2.5–3 | b 0.25–0.5 | L 1.25–1.5 |
| Heat | κ 0.01–0.1 | κ 0.15–0.2 | b 0.25–0.5 | L 1.25–1.5 |
| Transport | speed 0.5–1.25 | speed 1.5–2 | γ 0.25–0.5 | L 1.25–1.5 |

The default width is one, with b and γ zero. Every population uses A in [0.5,1.5], β in [−0.25,0.25] and transport phase in [0,1). The design balances velocity signs in each population and low versus high conductivity in shifted Poisson. Geometry preserves topology. A change to heat b moves the initial and boundary states together.

The comparison uses 32 intervals on each axis for the triangular P1 fields, 64 heat steps and 512 periodic P0 cells. Transport uses the smallest step count divisible by four with Courant number at most 0.5. Spatial or temporal subdivisions never count as additional physical groups.

### Refinement checks before training

| Classical discretization | Observed spatial order | Observed temporal order |
|---|---:|---:|
| Poisson P1 | 1.992–1.998 | Steady |
| Heat P1 and backward Euler | 1.998–2.041 | 0.987–0.996 |
| Transport upwind and Euler | 0.969–0.998 | 1.003–1.016 |

These are the last two observed rates across the earlier refinement sequences. Heat uses a fixed-grid extrapolate for time and a separate continuous comparison for space. Transport separates the semi-discrete and time errors for each sign. See `research/evidence/S05` through `S07` for the individual checks. The rates apply to these smooth fixtures.

<!-- page -->

## 2. Reference fields and learned operators

### Development and held-out roles

The original allocation had 480 groups per family. Training used 128, validation 32 and calibration 64. The four reserved groups of 64 per family remained outside this comparison. All descendants of a physical input inherit the same role. The fixed input transforms use no fitted standardization. The preflight verified selected file hashes and denied all twelve restricted roles.

A separate draw with seed 20261217 used millionth-precision parameters. Its SHA256-based keys included the family, population and index. The membership check excluded 257 historical identities, all 1,440 original identities and the 24 short integration groups. The larger allocation has 64 independent inputs per population. Repeated queries and time windows stay paired with the original input.

### Reference quality

The original reference generator used a finer 64-by-64 P1 grid for Poisson and 32-by-32 P1 with 128 time steps for heat. First-order upwind had failed an earlier reference qualification check. The accepted transport generator instead projects the exact translated solution into 512 physical cell averages. The online classical method remains upwind.

{{training}}

The reference column gives the maximum continuous error across the 224 accessible fields per family. Their qualification limit was 0.5%. The selected validation score uses the numerical fields, while the independent study scores the represented solution directly against the analytic one. The two quantities have different reference errors.

### Inductive bias and training

Each family learns a multiplier of known input modes. A scalar input passes through two tanh layers of width 32 and a linear output. Poisson uses log(κλₘ/20) and scales forcing modes by λₘ/20. Heat uses z = κλₘt with response 1 + z f(z). Transport uses z = mct/L and two outputs for a complex multiplier. Its real part starts at one and its imaginary part at zero. The temporal forms preserve the initial trace. Basis evaluation reconstructs P1 nodal fields or P0 cell averages.

A CPU float64 trial per family used seed 20261215, 2,000 Adam updates, learning rate 0.003 and batches of 16. The objective averaged squared relative spatial errors with trapezoidal checkpoint weights for transients. Validation ran at initialization and every 100 steps. We retained the earliest minimum of the mean steady or worst positive-time error and froze the model and optimizer before calibration.

The known basis, simple geometry and one training seed narrow what these results can establish. In particular, a third-mode coefficient can reuse the same learned response even when its training amplitude was zero. This extrapolation can involve values of z outside the training range.

### Why score the trajectory separately

In the earlier validation comparison the transport operator passed 31 of 32 cases. The final checkpoint on one case reached 9.201% even though the weighted result stayed below 5%. An independent Poisson intervention also reduced the algebraic residual while raising physical error from 0.190% to 0.285%. These observations motivated separate reporting of time, residual and solution errors. Both are documented in `docs/reports/interim-1.md`.

<!-- page -->

## 3. Decisions, coupling and recovery

**Four routes.** The classical solver runs independently of the models. The standalone operator predicts the complete observation set. The globally corrected route always uses a numerical correction. The full hybrid forms two local proposals, validates their interface and either accepts an admissible result or performs bounded numerical work.

### Elliptic coupling

Two vertical strips overlap by four mesh intervals on each side of the midpoint. Require compatible exterior traces and a maximum shared nodal jump of 1e−10. A linear ramp joins valid predictions. An assembled residual ratio tests the proposal. Invalid pairs are discarded. Multiplicative Schwarz uses principal-block LU, at most 40 sweeps and a 15 s local budget. The exchange tolerance is 1e−8. Recovery starts global conjugate gradients from a cold state. Check numerical residuals against 1e−9. Global cold and warm iteration limits are 1,000 and 256.

### Heat projection

For w = u − b, let B = M + hK, h = 1/256 and r = M w_old. Both strips forecast the 64 endpoints. Project a joined direction v to w_trial = αv where α = (vᵀr)/(vᵀBv). Use the larger of the sum of relative defects ‖r − B w_trial‖₂/‖r‖₂ and the largest |1 − α| in the prefix. Reject nonpositive or degenerate projections. Enforce nonincreasing mass-matrix energy and check the backward Euler balance to 1e−10.

On rejection solve the current uncommitted interval and remaining suffix by Schwarz. Reuse LU factors for up to 12 sweeps per step. Require relative defect at most 1e−12 and overlap change at most 1e−10. A failed update restarts the same interval from the trusted state with global CG. The global control uses CG at every endpoint with the model prediction as its initial guess.

### Periodic face coupling

Each half forecasts midpoint averages with a one-cell halo. Share one oriented flux on each interface. With W the upwind candidate, U the old state and D the raw neural departure from W, select the largest θ in [0,1] satisfying ‖W + θD‖² ≤ ‖U‖². The gate accumulates unfiltered ‖D‖/‖U‖. Direct acceptance still pays for the upwind update.

For signed Courant number ν, the correction starts with the Lax–Wendroff flux C = c((1+ν)Uᵢ + (1−ν)Uᵢ₊₁)/2. Clip the learned remainder about C to one quarter of the absolute difference between upwind and C at each face. Reapply the energy filter. Recovery uses upwind. Check mass, cell balance, half-domain balance and energy.

### Calibration and decisions

{{calibration}}

Each cutoff equals 0.05 minus the positive part of the rank-62 excess of reference error over indicator among 64 calibration groups. One trajectory contributes one excess. The thresholds are empirical. The support check uses the physical inputs. Known shifts trigger numerical work even for a small indicator. Unknown shifts can evade this check.

<!-- page -->

## 4. Measurement and uncertainty

### Paired execution

{{run_design}}

All eight methods rotate through the execution positions. The four ablations remove partitioning, disallow direct acceptance, skip correction or remove the learned correction seed or remainder. Each is paired with the full hybrid on the same groups. A separate recovery-disabled control is used in forced failures. No trial is replaced or used to select a new method.

Each nominal unit starts a new process and empty temporary JIT cache. It executes one cold and three warm queries. The operating system page cache persists. Runtime workers see only the physical request, approved code, small manifests and a selected model when needed. They receive no offline evaluator or reference fields. Query wall time includes conversion to a detached CPU field, interface work, correction and fallback. Startup, policy binding, model construction, serialization and observation are separate.

### Accuracy and marked failures

For a detached field use E = ‖u_h − u_ref‖₂ and N = ‖u_ref‖₂ in physical coordinates. With rectangular mode amplitudes a₁ and a₂, N² = L[b² + 8ba₁/π² + (a₁² + a₂²)/4]. Periodic translation has N² = L[A²(1 + β²) + γ²]/2. The represented P0 error includes the projection error. Quadrature degrees 8 and 12 must agree to 1e−10 in relative error.

Score the first warm field. Use E/N for the steady solve or its maximum at times 1/16, 1/8 and 1/4. The initial observation and weighted ratio remain separate. Values with N ≤ 1e−12 are undefined. A measured exceedance fails. Missing required values otherwise remain unverified. Only a successful complete field at or below 5% ID or 10% under the named shift passes. Decisions use unrounded values. Execution, recorded acceptance and offline grading are distinct.

### Precision

Report 95% Wilson intervals for observed proportions and 2,000 paired whole-group bootstrap draws for estimates and contrasts. Use seed 20261218 plus four times the family index plus the population index. Sample within the predefined sign or conductivity strata. Use the same draws across routes. Report linear 2.5th and 97.5th percentiles and measured counts. A zero denominator has no estimate. All scheduled groups enter the pass denominator.

Even 64/64 yields a Wilson lower limit near 94.3%. With 32/32 it is about 89.3%. No multiplicity adjustment was applied. A null effect, few direct accepts or zero observed failures cannot certify equivalence or rare-event safety.

### Comparisons and missing data

Compare each learned route with classical, the hybrid with neural and global correction, and each variant with the hybrid. Use complete pairs for numerical differences and every scheduled pair for pass differences. Retain the sample size and number of nonempty resamples. An interval needs two observations. Label it lower or higher only when it lies strictly on one side of zero. Report an interval touching zero as inconclusive. An unmeasured result supplies no evidence of either direction.

<!-- page -->

{{families}}

<!-- page -->

## 8. Four-way comparison

![Accuracy and latency]({{fig}}/comparison.png)

Each family has its own error and latency profile. Vertical segments connect each median with the worst error or p95 latency. Group warm medians use all three repeat times. The dashed target applies to each physical group before summarization.

![Population pass rates]({{fig}}/pass-rates.png)

The denominator includes failed and unverifiable queries. A short interval at 100% still allows unobserved failures. The source tables are `quality.csv`, `estimates.csv` and `timing.csv`.

<!-- page -->

## 9. Transient error and stratified results

![Errors at four checkpoints]({{fig}}/trajectories.png)

The primary statistic takes a maximum within each trajectory before aggregating. A curve of average errors at a given time cannot recover the distribution of those maxima. The supplementary weighted ratio uses squared L² errors and norms with weights (1, 2, 3, 2). The offset-free ratio divides the error by the norm of the fluctuation above b.

{{trajectory_findings}}

### Balanced subgroups

{{strata}}

The table gives passes and worst errors for the full hybrid and the standalone neural route. `strata.csv` also reports each control and ablation with subgroup Wilson limits. `checkpoints.csv` retains absolute errors, reference norms, relative and fluctuation errors by time.

<!-- page -->

## 10. Mechanism tests

![Paired effects of each ablation]({{fig}}/mechanisms.png)

The signs are variant minus full hybrid. A negative time or error difference favours the variant. A positive pass difference favours the variant. Each bar uses the same paired group resamples as the primary comparison.

{{ablation_findings}}

Removing partitioning replaces local correction with a global solve. Disabling direct acceptance forces correction. Skipping correction routes rejections to recovery. Cold correction keeps prediction and gating but removes the learned seed or flux remainder.

<!-- page -->

## 11. Reliability and controlled failures

### Direct acceptance and recovery

{{reliability}}

Direct denotes a final ACCEPT without earlier intervention. Correction and fallback counts record attempted actions and may overlap within a query. False acceptance means a runtime ACCEPT followed by a failed independent measurement. A dash means no estimate. The complete denominators and conditional Wilson intervals are in `policy.csv`. Transport counts flux updates separately from linear subdomain solves.

### Forced events

{{stress}}

These interventions share the first ID groups across routes. They test rejection, rollback, recovery exhaustion, timeout and cancellation. The recovery-disabled counterfactual is expected to fail after correction loss. The forced events have no role in the nominal pass fractions.

{{invariants}}

<!-- page -->

## 12. Where the time goes

{{time_table}}

Times above are milliseconds. For each group subtract the classical warm median from the hybrid warm median. Paired Δ is the median of these differences. Its interval is the paired bootstrap range. First use gives the hybrid median including process startup, policy binding, model construction and one cold query. The largest stage is selected by mean warm time. Nested solver timings are already counted.

### Interpreting apparent acceleration

{{timing_findings}}

Cold times can include compilation and first assembly. Host load was uncontrolled on WSL. The exploratory blocks of sixteen inputs per cell in `timing-blocks.csv` cannot distinguish load from differences in the inputs.

### One-time charges

{{charges}}

Generation charges the entire original family dataset once, including reserved fields, for each route using a model. Training uses the original selected trial. Calibration uses a fresh replay of the unchanged fit for the hybrid and its variants. Poisson includes two diagnostics and 32 extra validation groups. Storage services, backups, human effort, preliminary experiments, environment setup and general research time are excluded.

<!-- page -->

## 13. Amortization

![Lifecycle projections]({{fig}}/lifecycle.png)

For Q queries in one process, cost equals one-time charges plus mean first use plus (Q − 1) times mean warm time. The table gives the first Q that matches or beats classical cost, assuming sustained positive mean savings.

{{crossings}}

An asterisk flags unequal quality. A dash means no supported finite crossover. See `cost.csv` for all seven query counts, charges and variants.

<!-- page -->

## 14. Independent verification and replay

### Three checks of the primary results

The first check verifies the frozen order, chained receipts, query and model hashes, compressed records, clocks and statuses. Scores are reused only for a byte-identical field on the same query. The check flags changed fields and decisions across repetitions, even inside the numerical tolerance.

The second check recomputes continuous errors from archived primary fields. For P1 triangles it integrates the squared piecewise-linear function with an exact element mass form. Cross terms use cosine load moments from the product-to-sum identity. Expand around one vertex through order 14 with phase increments bounded by 0.30 radians. For periodic P0 fields it uses the exact sinc-weighted sine averages. This calculation avoids the production quadrature. A separate reduction checks counts, medians, tails and error summaries.

{{statistical_check}}

{{audit}}

### Running the same code from a wheel

{{reproduction}}

The replay requires identical statuses, action sequences, geometry and checkpoint times. The per-value tolerance is 1e−10 plus 1e−8 times the original magnitude. Scalar primary errors may differ by at most 1e−8. No tolerance can reverse an accuracy decision. Regeneration uses only the permitted roles. The saved model probes use an absolute tolerance of 1e−12.

The CPU replay reuses processes across queries and cannot reproduce cold-start timings. The CUDA-only test was skipped in this prefix. See `docs/reports/reproduction.md` for the discrepancies and complete counts. A different host, target installation and witnessed run remain open.

<!-- page -->

## 15. Conclusions and evidence map

### Choosing a route

{{recommendations}}

### Limits to generalization

These examples have smooth, low-dimensional initial or forcing modes and fixed topology. Both the operator and the diagnostic design exploit that structure. The controller checks known physical ranges explicitly. A shifted problem with a hidden change to the equation can escape this rule. Calibration observations are finite and descriptive. The study leaves heterogeneous coefficients, new topology, shocks, long-time dynamics, distributed memory and model-seed variability open.

A practical extension would first obtain independent tasks representative of the intended workload. Before changing the controller, compare the cost of the gate and the distribution of false acceptances with a tuned baseline at matched precision. Any changed model, diagnostic or execution envelope needs a new freeze and independent evidence. The present results should remain intact.

### Traceability within the accompanying kit

| Evidence | Relative location |
|---|---|
| Equations and assessment rules | `docs/project/benchmark-cards.md` |
| Design, timing and analysis | `docs/development/rehearsal-protocol.md` |
| Exact commands and study identifiers | `research/rehearsal/README.md` |
| Models, calibration and policy bindings | `research/contracts/` |
| Tables, figures and export hashes | `research/rehearsal/results/` |
| Analysis, checks and report assembly | `tools/study/` |
| Raw development study and observations | `.local/study-main-01/` |
| Interactive result explorer | `docs/reports/study-explorer.html` |
| Restoration, rights and review | `docs/delivery/local-replay.md` and `docs/delivery/review.md` |

{{identities}}

**Disposition.** This report documents private technical findings. The unsigned schedule and missing permission to release the official data preclude a formal test result. Client reproduction, witnessing, receipt and acceptance require their own dated evidence.
