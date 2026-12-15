# Scientific Solvers · Proposed test conditions

**Discussion draft 0.1 · 14 December 2026 · Awaiting feedback**

The project brief (§3.5 and Statement of Work §§4–5) sets relative L² reference targets of **at most 5% in distribution (ID) and 10% out of distribution (OOD)**. The parties are to agree the specific conditions in writing by Stage 1 acceptance and record them in the Stage 1 Acceptance Certificate. All design choices below are proposals. The bracketed Stage 3 provision and the referenced parent §3.6.2(a) remain open.

## Decisions requested

| Item | Proposed choice | Confirmation needed |
|---|---|---|
| 1 · Coverage | Three smooth parameterized problems, each with ID and three separate OOD populations | Confirm that boundary or initial shifts and changes in domain size cover the intended applications. Identify additional geometries or data requirements early. |
| 2 · Target | Assess each scheduled full hybrid output, including recovered solutions. Report all four methods separately. | Confirm the binding method, per-instance rule, transient aggregation and treatment of missing or failed outputs. |
| 3 · Workload | Pair methods on identical cases with common resource limits and a fixed timing protocol | Confirm target hardware, concurrency, per-query limits, acceptable uncertainty and which setup costs matter for deployment. |
| 4 · Replay | Run representative examples and core comparisons in an agreed environment, by the client or in its presence | Specify the environment, numerical tolerances, witness or client operator, review window and required evidence format. |

## Cases and comparisons

Use nondimensional inputs. Vary one axis at a time outside the ID range, retaining all other ID parameters. The unit square has zero Dirichlet boundary values. The unit interval is periodic. Geometry tests change width or period while preserving topology. A finer mesh is a refinement check.

| Family | ID | Parameter OOD | Condition OOD | Geometry OOD |
|---|---|---|---|---|
| Elliptic Poisson | Two-mode forcing, conductivity 0.5–2 | Conductivity 0.25–0.4 or 2.5–3 | Constant boundary value 0.25–0.5, unchanged forcing | Rectangle width 1.25–1.5 |
| Parabolic heat | Two-mode initial profile, diffusivity 0.01–0.1 | Diffusivity 0.15–0.2 | Add the same 0.25–0.5 offset to boundary and initial values | Rectangle width 1.25–1.5 |
| Hyperbolic transport | Two-mode periodic profile, speed magnitude 0.5–1.25 | Magnitude 1.5–2 | Add a third harmonic of amplitude 0.25–0.5 | Period 1.25–1.5 |

Balance velocity signs within each transport population. Use independent analytic solutions with physical coordinates and check any numerical reference by refinement. Proposed numerical reference error budgets are 0.5% ID and 1% OOD. Qualify references separately from measured system accuracy.

Compare a tuned classical method, a neural operator, neural prediction with numerical correction, and the complete hybrid with decomposition, reliability checks and bounded classical fallback. This gives 12 family and method combinations and 48 reporting cells including shifts. Predeclare settings and budgets using development results. Report each cell even if a method fails on every query.

Assign whole physical instances to disjoint sets before deriving meshes, patches or time windows. Exclude all previously exposed development cases from final testing. Fit normalization and models on training data, select on validation and fit reliability thresholds on independent calibration data. Keep final references accessible only to offline scoring. Freeze inputs, software, models, thresholds, run order and the analysis plan before releasing final cases. Runtime decisions use query data only.

## Scoring and failures

For each output, integrate over its physical domain. For a transient, evaluate the initial projection at time 0 and the solution at times 0.0625, 0.125 and 0.25.

$$
E(t)=\left(\int_\Omega |u_h-u_{\rm ref}|^2\,dx\right)^{1/2},
\quad N(t)=\left(\int_\Omega |u_{\rm ref}|^2\,dx\right)^{1/2},
\quad r(t)=E(t)/N(t)\quad (N(t)>10^{-12}).
$$

Integrate reconstructed piecewise linear triangular fields for Poisson and heat and piecewise constant cell averages for transport. Account for physical area or length, including on resized domains. Report the absolute error and reference norm whenever available. Leave relative error undefined for missing references or norms at or below the floor.

- Use the steady relative error for Poisson and the maximum relative error over the three positive times for heat and transport. Check the threshold before rounding. Report initial projection separately.
- Also report the transient diagnostic $\sqrt{\sum_t w_t E(t)^2 / \sum_t w_t N(t)^2}$ with weights $(0.03125,0.0625,0.09375,0.0625)$ in time order. Leave it unverified for missing inputs or a weighted reference RMS of at most $10^{-12}$, using total time 0.25.
- A known threshold violation fails the accuracy test. Otherwise, missing required measurements leave accuracy unverified. Only a successful execution with complete required measurements within target passes. An execution error, timeout, invalid field or abstention without a solution cannot pass. Record the action, execution outcome and offline assessment separately.
- Propose that every scheduled full hybrid case must pass to demonstrate full attainment within its cell. Count each case once as unrun, unsuccessful execution, or successful execution with a pass, measured failure or unverified accuracy. Give reasons for missing outcomes. Show the pass count divided by all scheduled cases alongside the error distribution for measurable results. Never assign a synthetic error to a missing field.

For example, a heat ID case with positive-time errors of 3%, 6% and 4% fails at the second checkpoint. A fallback that finishes within budget and returns a fully verified 5% ID solution passes at the limit. Charge every attempt to that query. If one of ten scheduled cases times out and the other nine pass, attainment is 9/10. The timeout has no relative error.

## Timing, reliability and replay

Measure wall time from query receipt to a synchronized usable output or terminal failure. Record cold and warm runs separately. Propose three timed warm repetitions per case in balanced method order, with an independent cold run. Predeclare the run used for accuracy and record any disagreement across repeats. Retain all durations, timeouts, retries and memory measurements. Record model load, transfers, assembly, inference, checks, correction and fallback separately. Report data generation, training and calibration costs and their effect at different query volumes.

Report median and tail latency, the fraction of proposals accepted, inaccurate accepts per accepted proposal and per query, recoveries and unrecovered failures. Leave rates with zero denominators undefined. Quantify uncertainty over independent cases using 95% binomial intervals for proportions and paired case resampling for latency differences where supported. Timing repeats do not add independent cases. Compare removal of diagnostics, correction, partitioning and local neural initialization one at a time. Restrict fallback removal to offline stress tests.

**Stage 1 items still OPEN.** Use pilot timing, storage, qualification rates and baseline variability to propose independent counts by population, seeds, grid and step sizes, retry limits, solver settings and statistical precision. Record the selected settings and sizes in the first interim report. Agree the workload, timing limits, reproducibility tolerances and how to resolve deviations before final testing. Include the agreed version, parties, dates and any exceptions in the written record.

For replay, verify installation, model loading and inference, data generation and reading, and a complete hybrid workflow for each family. Match case identities and settings by digest. Compare reproduced statuses, fields and reported statistics using the agreed tolerances. Record differences and the actual operator or witness. Leave client reproduction pending until that run is documented.
