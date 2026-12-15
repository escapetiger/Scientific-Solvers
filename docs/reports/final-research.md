# Reliability and cost in hybrid PDE solvers

**English research report · independent development study** · 2026-12-14 UTC

When can a learned proposal finish a solve accurately, and when does checking it cost more than it saves? We compare four routes for Poisson, heat and periodic transport on a shared CPU.

> **Principal result.** The hybrid met the proposed target on every scheduled case in 12 of 12 populations. The corresponding counts were 12 for classical, 7 for neural and 12 for global correction. The hybrid had a lower median warm time than classical in 1 of 12 populations.

| Hybrid | ID | Parameter | Condition | Geometry |
| --- | ---: | ---: | ---: | ---: |
| Poisson | 64/64 · 3.981% | 64/64 · 0.300% | 64/64 · 0.242% | 64/64 · 0.300% |
| Heat | 64/64 · 0.230% | 64/64 · 0.411% | 64/64 · 0.160% | 64/64 · 0.237% |
| Transport | 64/64 · 3.639% | 64/64 · 0.513% | 64/64 · 0.883% | 64/64 · 0.408% |

Each entry gives hybrid passes out of scheduled cases and the largest measured error. The proposed relative error limits are 5% in distribution (ID) and 10% under each separate shift.

### What changes in practice

Of 768 hybrid queries, 189 finished by direct acceptance and 579 used correction. The standalone operator missed the limit on 156 queries. Only Heat ID combined full attainment with a projected cost advantage over classical, starting at query 43,754 in one process. Costs depend on the host and query mix.

### How to read the evidence

Sections 1–4 define the problems and methods. Sections 5–7 report each equation. Sections 8–13 compare mechanisms, reliability and cost. Sections 14–15 cover verification, use and limitations.

**Study status.** Independent development data. The proposed test schedule remains unsigned. Official labels stayed sealed. Client acceptance and target qualification remain open.

Scientific Solvers · 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz · 768 independent queries · 24,612 executions scheduled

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

| Family | Reference max | Chosen step | Validation mean | Seed |
| --- | ---: | ---: | ---: | ---: |
| Poisson | 0.075% | 1800 | 0.346% | 20261215 |
| Heat | 0.256% | 1900 | 0.036% | 20261215 |
| Transport | 0.384% | 2000 | 1.749% | 20261215 |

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

| Family | Cutoff | Within cutoff | False accepts |
| --- | ---: | ---: | ---: |
| Poisson | 0.04743467 | 64/64 | 0 |
| Heat | 0.04810001 | 64/64 | 0 |
| Transport | 0.05000000 | 63/64 | 0 |

Each cutoff equals 0.05 minus the positive part of the rank-62 excess of reference error over indicator among 64 calibration groups. One trajectory contributes one excess. The thresholds are empirical. The support check uses the physical inputs. Known shifts trigger numerical work even for a small indicator. Unknown shifts can evade this check.

<!-- page -->

## 4. Measurement and uncertainty

### Paired execution

On 768 physical groups the experiment scheduled 3,072 primary route outputs and 3,072 ablations, with 24,576 nominal executions and 36 separate fault probes. The 6,180 assignments were serial, using one logical CPU, one real float64 rank and one thread. Elapsed time including pauses was 5.285 hours. The driver accounted for 5.138 hours. Returned query times covered 24,604 of 24,612 scheduled executions. A 30 s query limit, 180 s process limit and 2 GiB peak worker RSS check bounded the study.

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

## 5. Poisson results

Errors are percentages of the reference norm. Warm and cold columns give median milliseconds. The warm p95 uses the distribution of group medians. Pass decisions precede rounding.

| Shift | Route | Pass | Median | p95 | Worst | Warm | p95 ms | Cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | Classical | 64/64 | 0.278% | 0.297% | 0.300% | 24.44 | 31.86 | 2,312.9 |
| ID | Neural | 64/64 | 0.207% | 1.051% | 3.981% | 1.46 | 1.98 | 4.9 |
| ID | Corrected | 64/64 | 0.278% | 0.297% | 0.300% | 39.66 | 51.28 | 2,263.2 |
| ID | Hybrid | 64/64 | 0.207% | 1.051% | 3.981% | 39.62 | 60.27 | 2,257.2 |
| Param. | Classical | 64/64 | 0.278% | 0.298% | 0.300% | 24.61 | 31.19 | 2,322.2 |
| Param. | Neural | 32/64 | 8.970% | 37.927% | 41.403% | 1.52 | 2.89 | 5.0 |
| Param. | Corrected | 64/64 | 0.278% | 0.298% | 0.300% | 38.97 | 63.38 | 2,254.2 |
| Param. | Hybrid | 64/64 | 0.278% | 0.298% | 0.300% | 71.47 | 90.79 | 2,289.9 |
| Cond. | Classical | 64/64 | 0.162% | 0.227% | 0.242% | 23.88 | 27.32 | 2,273.0 |
| Cond. | Neural | 64/64 | 0.129% | 0.355% | 2.836% | 1.50 | 2.00 | 5.0 |
| Cond. | Corrected | 64/64 | 0.162% | 0.227% | 0.242% | 38.86 | 49.29 | 2,258.8 |
| Cond. | Hybrid | 64/64 | 0.162% | 0.227% | 0.242% | 66.79 | 91.38 | 2,284.6 |
| Geom. | Classical | 64/64 | 0.278% | 0.297% | 0.300% | 23.88 | 31.97 | 2,297.8 |
| Geom. | Neural | 59/64 | 0.292% | 13.002% | 17.821% | 1.47 | 2.30 | 4.9 |
| Geom. | Corrected | 64/64 | 0.278% | 0.297% | 0.300% | 38.72 | 65.67 | 2,244.4 |
| Geom. | Hybrid | 64/64 | 0.278% | 0.297% | 0.300% | 68.11 | 100.13 | 2,278.3 |

### Policy workload and paired accuracy

| Population | Direct | Corrections | Fallbacks | Δ error pp | Direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID | 64/64 | 0 | 0 | 0.1052 | inconclusive |
| Parameter | 0/64 | 64 | 0 | 2.49e-09 | higher |
| Condition | 0/64 | 64 | 0 | -4.13e-09 | inconclusive |
| Geometry | 0/64 | 64 | 0 | -2.39e-10 | inconclusive |

Δ error is the mean within-group hybrid error minus classical error in percentage points. Direction uses the paired interval. A small directional difference can have little practical consequence.

The largest neural error was 41.403% in parameter cases. In that population the full hybrid reached 0.300% at worst. The neural pass rate split sharply by shifted conductivity, 0/32 for low κ and 32/32 for high κ. Across all three shifts the largest absolute difference between hybrid and classical relative errors was 6.09e-10. The strip solve added latency on all three shifts.

<!-- page -->

## 6. Heat results

Errors are percentages of the reference norm. Warm and cold columns give median milliseconds. The warm p95 uses the distribution of group medians. Pass decisions precede rounding.

| Shift | Route | Pass | Median | p95 | Worst | Warm | p95 ms | Cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | Classical | 64/64 | 0.217% | 0.231% | 0.239% | 21.67 | 29.03 | 2,304.0 |
| ID | Neural | 64/64 | 0.236% | 0.245% | 0.248% | 1.54 | 2.60 | 5.0 |
| ID | Corrected | 64/64 | 0.217% | 0.231% | 0.239% | 23.84 | 31.62 | 2,231.8 |
| ID | Hybrid | 64/64 | 0.212% | 0.225% | 0.230% | 21.35 | 26.02 | 2,238.1 |
| Param. | Classical | 64/64 | 0.276% | 0.396% | 0.411% | 27.25 | 32.81 | 2,299.2 |
| Param. | Neural | 64/64 | 0.240% | 0.627% | 0.758% | 1.58 | 2.34 | 5.0 |
| Param. | Corrected | 64/64 | 0.276% | 0.396% | 0.411% | 27.97 | 35.98 | 2,237.7 |
| Param. | Hybrid | 64/64 | 0.276% | 0.396% | 0.411% | 44.79 | 54.44 | 2,252.7 |
| Cond. | Classical | 64/64 | 0.123% | 0.148% | 0.160% | 21.67 | 26.66 | 2,270.9 |
| Cond. | Neural | 64/64 | 0.130% | 0.158% | 0.170% | 1.48 | 2.12 | 5.0 |
| Cond. | Corrected | 64/64 | 0.123% | 0.148% | 0.160% | 23.09 | 31.46 | 2,219.9 |
| Cond. | Hybrid | 64/64 | 0.123% | 0.148% | 0.160% | 37.60 | 45.55 | 2,226.5 |
| Geom. | Classical | 64/64 | 0.220% | 0.235% | 0.237% | 21.46 | 28.01 | 2,285.7 |
| Geom. | Neural | 64/64 | 0.231% | 0.248% | 0.250% | 1.60 | 2.12 | 4.9 |
| Geom. | Corrected | 64/64 | 0.220% | 0.235% | 0.237% | 23.88 | 28.77 | 2,236.3 |
| Geom. | Hybrid | 64/64 | 0.220% | 0.235% | 0.237% | 37.49 | 43.98 | 2,244.9 |

### Policy workload and paired accuracy

| Population | Direct | Corrections | Fallbacks | Δ error pp | Direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID | 64/64 | 0 | 0 | -0.0061 | lower |
| Parameter | 0/64 | 64 | 0 | 1.06e-11 | higher |
| Condition | 0/64 | 64 | 0 | 7.26e-12 | higher |
| Geometry | 0/64 | 64 | 0 | 1.56e-12 | inconclusive |

Δ error is the mean within-group hybrid error minus classical error in percentage points. Direction uses the paired interval. A small directional difference can have little practical consequence.

The largest neural error was 0.758% in parameter cases. In that population the full hybrid reached 0.411% at worst. The operator alone passed all four populations and had the shortest median warm time in each. The hybrid projected the ID trajectories without iterative correction. On shifts the support check forced correction. Hybrid and classical relative errors then had a maximum absolute difference of 1.15e-12.

<!-- page -->

## 7. Transport results

Errors are percentages of the reference norm. Warm and cold columns give median milliseconds. The warm p95 uses the distribution of group medians. Pass decisions precede rounding.

| Shift | Route | Pass | Median | p95 | Worst | Warm | p95 ms | Cold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | Classical | 64/64 | 0.591% | 0.785% | 0.900% | 9.95 | 15.49 | 49.0 |
| ID | Neural | 57/64 | 1.529% | 9.658% | 21.379% | 0.74 | 1.17 | 2.3 |
| ID | Corrected | 64/64 | 0.379% | 0.412% | 0.434% | 24.38 | 38.22 | 27.6 |
| ID | Hybrid | 64/64 | 0.577% | 2.302% | 3.639% | 21.83 | 37.21 | 24.7 |
| Param. | Classical | 64/64 | 1.034% | 1.234% | 1.337% | 18.96 | 24.26 | 55.7 |
| Param. | Neural | 0/64 | 42.671% | 76.930% | 87.590% | 0.71 | 1.09 | 2.3 |
| Param. | Corrected | 64/64 | 0.463% | 0.497% | 0.513% | 48.66 | 65.02 | 51.5 |
| Param. | Hybrid | 64/64 | 0.463% | 0.497% | 0.513% | 48.61 | 61.22 | 51.1 |
| Cond. | Classical | 64/64 | 1.468% | 2.444% | 3.370% | 9.89 | 15.68 | 46.3 |
| Cond. | Neural | 16/64 | 28.478% | 119.604% | 184.803% | 0.69 | 1.21 | 2.2 |
| Cond. | Corrected | 64/64 | 0.570% | 0.766% | 0.883% | 23.45 | 34.67 | 25.0 |
| Cond. | Hybrid | 64/64 | 0.570% | 0.766% | 0.883% | 25.69 | 38.27 | 27.1 |
| Geom. | Classical | 64/64 | 0.482% | 0.643% | 0.699% | 7.30 | 9.98 | 45.3 |
| Geom. | Neural | 64/64 | 0.472% | 3.543% | 4.058% | 0.73 | 1.05 | 2.2 |
| Geom. | Corrected | 64/64 | 0.368% | 0.392% | 0.408% | 18.28 | 24.33 | 20.6 |
| Geom. | Hybrid | 64/64 | 0.368% | 0.392% | 0.408% | 18.06 | 25.89 | 20.5 |

### Policy workload and paired accuracy

| Population | Direct | Corrections | Fallbacks | Δ error pp | Direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID | 61/64 | 3 | 0 | 0.2907 | higher |
| Parameter | 0/64 | 64 | 0 | -0.5752 | lower |
| Condition | 0/64 | 64 | 0 | -0.9610 | lower |
| Geometry | 0/64 | 64 | 0 | -0.1352 | lower |

Δ error is the mean within-group hybrid error minus classical error in percentage points. Direction uses the paired interval. A small directional difference can have little practical consequence.

The largest neural error was 184.803% in condition cases. In that population the full hybrid reached 0.883% at worst. Of 7 ID queries outside the neural limit, 3 required correction. The other 4 had distinct hybrid fields even on direct acceptance. The hybrid advances conservative fluxes with an energy filter. Direct acceptance therefore cannot validate the standalone forecast.

<!-- page -->

## 8. Four-way comparison

![Accuracy and latency](../../research/rehearsal/results/comparison.png)

Each family has its own error and latency profile. Vertical segments connect each median with the worst error or p95 latency. Group warm medians use all three repeat times. The dashed target applies to each physical group before summarization.

![Population pass rates](../../research/rehearsal/results/pass-rates.png)

The denominator includes failed and unverifiable queries. A short interval at 100% still allows unobserved failures. The source tables are `quality.csv`, `estimates.csv` and `timing.csv`.

<!-- page -->

## 9. Transient error and stratified results

![Errors at four checkpoints](../../research/rehearsal/results/trajectories.png)

The primary statistic takes a maximum within each trajectory before aggregating. A curve of average errors at a given time cannot recover the distribution of those maxima. The supplementary weighted ratio uses squared L² errors and norms with weights (1, 2, 3, 2). The offset-free ratio divides the error by the norm of the fluctuation above b.

Across the four primary routes, replacing the worst positive time with the weighted ratio would hide 19 transient misses, including 19 neural and 0 hybrid outcomes. For shifted heat traces the worst hybrid error changes from 0.160% to 0.236% when measured against the fluctuation.

### Balanced subgroups

| Family | Population | Stratum | Neural | Worst | Hybrid | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Poisson | Parameter | high | 32/32 | 3.208% | 32/32 | 0.300% |
| Poisson | Parameter | low | 0/32 | 41.403% | 32/32 | 0.299% |
| Transport | ID | negative | 27/32 | 21.379% | 32/32 | 2.095% |
| Transport | ID | positive | 30/32 | 9.837% | 32/32 | 3.639% |
| Transport | Parameter | negative | 0/32 | 87.590% | 32/32 | 0.513% |
| Transport | Parameter | positive | 0/32 | 82.562% | 32/32 | 0.502% |
| Transport | Condition | negative | 13/32 | 106.716% | 32/32 | 0.773% |
| Transport | Condition | positive | 3/32 | 184.803% | 32/32 | 0.883% |
| Transport | Geometry | negative | 32/32 | 3.544% | 32/32 | 0.408% |
| Transport | Geometry | positive | 32/32 | 4.058% | 32/32 | 0.388% |

The table gives passes and worst errors for the full hybrid and the standalone neural route. `strata.csv` also reports each control and ablation with subgroup Wilson limits. `checkpoints.csv` retains absolute errors, reference norms, relative and fluctuation errors by time.

<!-- page -->

## 10. Mechanism tests

![Paired effects of each ablation](../../research/rehearsal/results/mechanisms.png)

The signs are variant minus full hybrid. A negative time or error difference favours the variant. A positive pass difference favours the variant. Each bar uses the same paired group resamples as the primary comparison.

| Variant | Faster | Slower | E ↓ | E ↑ | Solves ↓ | Misses | Unknown | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No partition | 10 | 0 | 4 | 0 | 6 | 0 | 0 | 0 |
| No direct gate | 0 | 4 | 1 | 1 | 0 | 0 | 1 | 0 |
| Skip correction | 10 | 0 | 3 | 3 | 6 | 0 | 0 | 579 |
| Cold correction | 7 | 0 | 3 | 4 | 0 | 0 | 1 | 0 |

Counts through Solves ↓ give populations with directional paired effects for warm time, error E or subsolves. Misses and fallbacks count individual queries. Across all 1,296 contrasts in `effects.csv`, 168 were lower, 265 higher, 863 inconclusive and 0 insufficient. Missing errors occurred in Poisson Parameter with no direct gate (63/64) and Heat ID with cold correction (63/64). Both retain full pass denominators and have no cost projection.

Across the Poisson shifts cold correction used 3.03–5.97 more subsolves on average yet saved 8.52–12.81 ms in paired medians. On all transport shifts removing the learned flux remainder reduced both mean error and paired time.

Removing partitioning replaces local correction with a global solve. Disabling direct acceptance forces correction. Skipping correction routes rejections to recovery. Cold correction keeps prediction and gating but removes the learned seed or flux remainder.

<!-- page -->

## 11. Reliability and controlled failures

### Direct acceptance and recovery

| Family | Population | Direct | False / D | Upper | False / A | Missing | Solves |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Poisson | ID | 64/64 | 0/64 | 5.7% | 0/64 | 0 | 0.0 |
| Poisson | Parameter | 0/64 | — | — | 0/64 | 0 | 19.0 |
| Poisson | Condition | 0/64 | — | — | 0/64 | 0 | 14.4 |
| Poisson | Geometry | 0/64 | — | — | 0/64 | 0 | 12.7 |
| Heat | ID | 64/64 | 0/64 | 5.7% | 0/64 | 0 | 0.0 |
| Heat | Parameter | 0/64 | — | — | 0/64 | 0 | 372.9 |
| Heat | Condition | 0/64 | — | — | 0/64 | 0 | 256.0 |
| Heat | Geometry | 0/64 | — | — | 0/64 | 0 | 256.0 |
| Transport | ID | 61/64 | 0/61 | 5.9% | 0/64 | 0 | 0.0 |
| Transport | Parameter | 0/64 | — | — | 0/64 | 0 | 0.0 |
| Transport | Condition | 0/64 | — | — | 0/64 | 0 | 0.0 |
| Transport | Geometry | 0/64 | — | — | 0/64 | 0 | 0.0 |

D includes direct outputs. Upper gives the Wilson upper limit for their false fraction. A includes all accepted outputs. Missing counts unverified acceptances. Solves gives the mean number of subdomain solves per query.

A follow-up on standalone neural misses found 152 hybrid corrections and 4 direct passes on different fields. All direct passes on those inputs were transport ID.

Direct denotes a final ACCEPT without earlier intervention. Correction and fallback counts record attempted actions and may overlap within a query. False acceptance means a runtime ACCEPT followed by a failed independent measurement. A dash means no estimate. The complete denominators and conditional Wilson intervals are in `policy.csv`. Transport counts flux updates separately from linear subdomain solves.

### Forced events

| Reject | Recover | Exhaust | Timeout | Cancel | Recovery off |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |

Entries count matches to expected behavior. There were 12 successful returns, 12 failures, 6 timeouts and 6 cancellations. Only the successful returns had verifiable fields. See `stress.csv`.

These interventions share the first ID groups across routes. They test rejection, rollback, recovery exhaustion, timeout and cancellation. The recovery-disabled counterfactual is expected to fail after correction loss. The forced events have no role in the nominal pass fractions.

On nominal hybrid queries the maximum Poisson overlap mismatch was 0 and the heat balance defect 4.38e-16. Transport maxima were 3.05e-16 for mass drift, 8.24e-18 for block imbalance and 6.66e-16 for energy growth. Diagnostics describe internal consistency. Independent fields determine accuracy.

<!-- page -->

## 12. Where the time goes

| Family | Population | Paired Δ | 95% interval | First use | Hybrid stage | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Poisson | ID | 16.10 | [14.69, 18.30] | 3,509.4 | diagnostic | 39.85 |
| Poisson | Parameter | 46.26 | [44.81, 51.24] | 3,524.8 | correction | 43.54 |
| Poisson | Condition | 43.75 | [40.57, 45.45] | 3,530.7 | correction | 42.20 |
| Poisson | Geometry | 44.27 | [41.69, 46.26] | 3,507.3 | correction | 44.03 |
| Heat | ID | -0.98 | [-1.72, -0.35] | 3,508.7 | assembly | 12.07 |
| Heat | Parameter | 18.22 | [16.02, 19.15] | 3,547.3 | correction | 24.76 |
| Heat | Condition | 15.87 | [14.86, 17.70] | 3,449.5 | correction | 17.39 |
| Heat | Geometry | 15.81 | [15.36, 16.60] | 3,482.7 | correction | 17.36 |
| Transport | ID | 12.00 | [10.89, 13.89] | 1,284.8 | proposal | 12.23 |
| Transport | Parameter | 28.76 | [27.26, 31.01] | 1,339.3 | correction | 29.77 |
| Transport | Condition | 15.47 | [13.34, 16.50] | 1,275.7 | correction | 14.77 |
| Transport | Geometry | 10.45 | [9.47, 12.37] | 1,271.9 | correction | 10.31 |

Times above are milliseconds. For each group subtract the classical warm median from the hybrid warm median. Paired Δ is the median of these differences. Its interval is the paired bootstrap range. First use gives the hybrid median including process startup, policy binding, model construction and one cold query. The largest stage is selected by mean warm time. Nested solver timings are already counted.

### Interpreting apparent acceleration

Paired intervals favoured hybrid in 1 population and classical in 11. The largest stage by mean time was most often correction (9 populations).

An exploratory check found Poisson ID hybrid medians of 38.37, 39.14, 120.10 ms in successive warm positions. The cause is unresolved. The cost model retains all three measurements.

Cold times can include compilation and first assembly. Host load was uncontrolled on WSL. The exploratory blocks of sixteen inputs per cell in `timing-blocks.csv` cannot distinguish load from differences in the inputs.

### One-time charges

| Family | Generation s | Training s | Calibration s | Hybrid total s |
| --- | ---: | ---: | ---: | ---: |
| Poisson | 97.01 | 14.22 | 12.53 | 123.76 |
| Heat | 53.44 | 7.49 | 9.81 | 70.74 |
| Transport | 3.26 | 4.98 | 4.24 | 12.49 |

Generation charges the entire original family dataset once, including reserved fields, for each route using a model. Training uses the original selected trial. Calibration uses a fresh replay of the unchanged fit for the hybrid and its variants. Poisson includes two diagnostics and 32 extra validation groups. Storage services, backups, human effort, preliminary experiments, environment setup and general research time are excluded.

<!-- page -->

## 13. Amortization

![Lifecycle projections](../../research/rehearsal/results/lifecycle.png)

For Q queries in one process, cost equals one-time charges plus mean first use plus (Q − 1) times mean warm time. The table gives the first Q that matches or beats classical cost, assuming sustained positive mean savings.

| Family | Population | Neural | Corrected | Hybrid |
| --- | --- | ---: | ---: | ---: |
| Poisson | ID | 4,709 | — | — |
| Poisson | Parameter | 4,590∗ | — | — |
| Poisson | Condition | 4,810 | — | — |
| Poisson | Geometry | 4,734∗ | — | — |
| Heat | ID | 2,804 | — | 43,754 |
| Heat | Parameter | 2,278 | — | — |
| Heat | Condition | 2,797 | — | — |
| Heat | Geometry | 2,921 | — | — |
| Transport | ID | 948∗ | — | — |
| Transport | Parameter | 490∗ | — | — |
| Transport | Condition | 968∗ | — | — |
| Transport | Geometry | 1,433 | — | — |

Heat ID saved 1.641 ms per warm query on average. At a fixed 71.82 s premium, inserting the two interval endpoints gives 19,677 or 353,328 queries. These scenarios omit uncertainty in the premium.

An asterisk flags unequal quality. A dash means no supported finite crossover. See `cost.csv` for all seven query counts, charges and variants.

<!-- page -->

## 14. Independent verification and replay

### Three checks of the primary results

The first check verifies the frozen order, chained receipts, query and model hashes, compressed records, clocks and statuses. Scores are reused only for a byte-identical field on the same query. The check flags changed fields and decisions across repetitions, even inside the numerical tolerance.

The second check recomputes continuous errors from archived primary fields. For P1 triangles it integrates the squared piecewise-linear function with an exact element mass form. Cross terms use cosine load moments from the product-to-sum identity. Expand around one vertex through order 14 with phase increments bounded by 0.30 radians. For periodic P0 fields it uses the exact sinc-weighted sine averages. This calculation avoids the production quadrature. A separate reduction checks counts, medians, tails and error summaries.

The third check recomputed 864 estimates and 1,296 contrasts with separate sampling and order-statistic code. The largest difference across metrics was 4.55e-13. Of 96 cost cells, 2 had incomplete timings and no projection. Rebuilding the error summaries from the wheel replay below changed a statistic by at most 2.22e-16.

The audit checked 6,154 primary fields and 96 nominal cells. The largest primary error difference was 2.18e-13, with 0 changed decisions. Repeat checks flagged 2 units. Across eight methods, 5,986 nominal queries passed, 156 exceeded the accuracy limit and 2 remained unverified. Peak worker memory was 670.7 MiB. The host exposed 15.49 GiB, below the proposed 16 GiB.

### Running the same code from a wheel

Using the existing separate CPU environment on this host with Python 3.14.8, DOLFINx 0.11.0 and PyTorch 2.14.1+cpu, the rebuilt package ran 12 public examples and 24 demonstration requests, including 6 forced exhaustions. Regeneration checked 672 development fields and reloaded all three selected checkpoints. The replay compared 6,142 nominal queries and 36 interventions. Two worker interruptions left eight scheduled attempts without results. The replay skipped units 892 and 1070. Of 6,154 available fields, 6,154 were byte-identical. Maximum discrepancies were 0 per field value and 0 in error, with 0 unresolved comparisons.

The replay requires identical statuses, action sequences, geometry and checkpoint times. The per-value tolerance is 1e−10 plus 1e−8 times the original magnitude. Scalar primary errors may differ by at most 1e−8. No tolerance can reverse an accuracy decision. Regeneration uses only the permitted roles. The saved model probes use an absolute tolerance of 1e−12.

The CPU replay reuses processes across queries and cannot reproduce cold-start timings. The CUDA-only test was skipped in this prefix. See `docs/reports/reproduction.md` for the discrepancies and complete counts. A different host, target installation and witnessed run remain open.

<!-- page -->

## 15. Conclusions and evidence map

### Choosing a route

Among routes that passed every case, the first-place counts for median warm time were classical 5, neural 7, global correction 0, hybrid 0. Each population had at least one qualifying route. These ranks describe the observed sample. They cannot select an algorithm for a new query without further validation.

Start with classical when inputs vary or the model cannot be trusted. Test the fast standalone operator on narrowly defined workloads such as the heat family here. The hybrid provides a record of acceptance and recovery, at a measurable cost. For shifted transport, compare its accuracy against an inexpensive higher-order flux before attributing the gain over upwind to learning. Recheck both quality and cost on the deployment hardware.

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

SHA256 digests in full

- Design   `9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704`
- Summary   `db609151136958ac07dcaf556cd249f9611fa28475fb8b9d4b08a71c028874a4`
- Export   `b82370f7411222c9f78b885e3dd7f1679fefe37c1cab754a9613c450e81f21bb`

**Disposition.** This report documents private technical findings. The unsigned schedule and missing permission to release the official data preclude a formal test result. Client reproduction, witnessing, receipt and acceptance require their own dated evidence.
