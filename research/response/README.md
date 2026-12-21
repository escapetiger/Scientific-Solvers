# Accuracy of parameterized Poisson, heat and transport

21 December 2026 · development study by Codex · product 0.8.0.dev0

The complete partitioned hybrid and a new standalone neural operator each met the proposed error criterion on **all 1,536 matched development problems**. Every one of the 12 family-by-population cells passed 64/64 in each of two separately drawn cohorts. The earlier standalone neural control passed 1,233/1,536. The [18 December experiment](../accuracy/README.md) already showed a successful hybrid on a different development draw. The main improvement here is the accuracy of predictions under a change of physical inputs.

![Worst continuous relative errors in each matched cell](../../docs/reports/response.png)

The limits are **5% ID and 10% OOD**. The [test schedule](../../docs/project/test-schedule-v2.md) is unsigned. This study uses generated development inputs, excludes all reserved cases by identity and uses no reserved field. It supplies no client acceptance decision. The [study cards](../../docs/project/benchmark-cards.md) describe smooth constant-coefficient problems with low spatial modes. The results have no demonstrated extension to the entire PDEBench catalogue.

## Measurement

Use the [declared protocol](plan.md). The reference is the continuous solution, including the offset on the rectangle and the additive third harmonic on the line. Integrate the difference between that solution and the actual P1 triangles or P0 cell averages in physical coordinates. For the steady problem use one relative L² norm. For heat and transport require the initial projection and score the largest of the three post-initial ratios at times 1/16, 1/8 and 1/4. The initial and time-weighted values are separate diagnostics. A measured exceedance fails before rounding. Otherwise a missing observation or reference norm at most 1e-12 prevents a pass.

| Method | ID passed | ID peak | OOD passed | OOD peak |
| --- | ---: | ---: | ---: | ---: |
| Historical classical control | 384/384 | 0.8659% | 1,152/1,152 | 3.6174% |
| Historical learned predictor | 365/384 | 16.1471% | 868/1,152 | 226.5808% |
| New learned response | 384/384 | 0.3836% | 1,152/1,152 | 0.7556% |
| Prediction with numerical correction | 384/384 | 0.3836% | 1,152/1,152 | 0.7675% |
| Complete hybrid | 384/384 | 0.3836% | 1,152/1,152 | 0.7675% |

[Cell results](cells.csv) contain the two draws separately, including medians, p95, extreme errors, decisions, false acceptances, the pilot, ablations and stress cases. All ratios in the data files use fractions. The [aggregate record](results.json) includes the method and population summaries, model digests, policy, cross-checks, costs and run identities. The displayed percentages are rounded only after assessment.

| Complete hybrid | ID | Parameter shift | Condition shift | Geometry shift |
| --- | ---: | ---: | ---: | ---: |
| Poisson | 0.2224% | 0.2987% | 0.2520% | 0.3015% |
| Heat | 0.2306% | 0.4002% | 0.1703% | 0.2433% |
| Signed transport | 0.3836% | 0.3847% | 0.7675% | 0.3834% |

Each entry is the maximum over two 64-input cells. The complete hybrid accepted 384 ID proposals directly and corrected all 1,152 shifted queries. There were 0/1,536 inaccurate final acceptances and 0/384 inaccurate direct acceptances. A 64/64 result has a descriptive 95% Wilson interval of 94.34% to 100%. Balanced signs and conductivity tails are fixed strata. Reruns add no independent cases. Wilson entries for fixed stress grids or tiny pilot groups are arithmetic summaries only.

## Why the prediction improved

- The earlier Poisson operator missed all 64 low-conductivity cases across the two draws while passing 64/64 high-conductivity cases. The new response explicitly scales the argument κλ by a power of two and learns a bounded scalar map. The actual forcing, width and nonzero trace remain inputs.
- All earlier heat predictions passed. The new model lifts the trace and learns a short dissipative propagator, then composes contractive steps. Heat is included as a control against regressions.
- The earlier transport operator passed only 1/128 high-speed queries and 41/128 third-harmonic queries. A single shared complex multiplier now acts on the Fourier coefficients of the initial cell averages. The gain respects periodicity, the sign of velocity and preservation of modal magnitude. The training fields excite just two modes. A third mode uses the same fitted map.

The [derivation](analysis.md) explains the learned responses, temporal composition and error decomposition. [Training](training.py) uses 128 generated ID inputs per family and measures modal quotients from training fields. Three seeds and four widths give 36 readout fits. Validation on 32 different ID inputs per family selects the smallest width whose worst error across seeds is at most 1e-6. Seed 1702 is fixed as primary. Poisson selected 12 hidden units, heat and transport 8 each. Training, selection and [64-case calibration per family](calibrate.py) use disjoint physical groups. All three diagnostics used a cap of 0.01 and each accepted 64/64 proposals on its own calibration set. Calibration measures evidence for a decision. A small indicator alone does not establish solution error.

The [adapter](bridge.py) runs the new predictor in the unchanged partition implementations at `6714fa8`. This keeps local overlap, signed common flux, bounded correction and one fallback available for the original comparison. The adapter is specific to the three cards. At query time the Poisson coefficients describe the prescribed right-hand side. All future modes come from fitted responses. The [product API](../../docs/response.md) also handles full uniform input grids through sine transforms and periodic Fourier transforms. It never imports the study solvers.

## Verification beyond the sampled peak

1. **Independent integration.** [Score](score.py) uses degree 8 and 12 rules. On the repeated cohort the largest absolute difference in ratios was 2.52e-15. [Independent checks](independent.py) use a separate P1 mass and interpolation remainder integral and exact Fourier integrals for P0. Across the two cohorts all 7,680 selected fields, including previous controls, agreed within 8.3e-15 in relative error. The full-grid product predictions and the strip implementation agreed pointwise within 8.6e-12 on these cohorts.
2. **Endpoint and simultaneous shifts.** The [fixed stress grid](challenge.md) covers 324 Poisson, 216 heat and 1,296 transport cases, including signs, near-period wrapping and up to three simultaneous changes. Both methods passed 1,836/1,836. Neural and hybrid peaks were 0.7921% and 0.8241%. The latter occurred at A = γ = 0.5, β = 0, c = 2, L = 1 and phase 0.999999. The hybrid accepted 96 directly and corrected 1,740. The largest cross-implementation field gap was 2.02e-11. Fixed endpoints may recur in earlier exploratory work. No population inference is drawn from them.
3. **Conditional analytic calculation.** [Rational interval estimates](envelope.py) bound the ideal direct prediction with the stored weights on these smooth inputs. Including spatial representation, the bounds are 0.31528% for Poisson, 0.32536% for heat, 0.39003% for two-mode transport and 0.79793% for transport with an additive third mode, rounded up. For a direct prediction P with conditional bound δ, an attached hybrid H satisfies the triangle inequality bound δ + (1 + δ)‖H − P‖/‖P‖. Evaluated with measured discrepancies it reached 0.934% on the matched cohorts and 1.028% on the stress grid, rounded up. These are conditional real-arithmetic calculations. Floating-point execution, failed solvers and arbitrary inputs require separate checks.
4. **Tighter numerical reference checks.** The original upwind P0 control passed the system criterion throughout. Only 1,247/1,536 classical outputs cleared the stricter 0.5% ID and 1% OOD quality check. The [separate native experiment](reference.md) uses the product's continuous P1 Poisson and heat solvers and projects the evolved upwind discontinuous P1 transport field onto the same 512 P0 cells. This transport calculation uses twice the internal spatial coefficients and more time steps. Both native FEM and standalone prediction passed the tighter limits in all 96 pilot, 1,536 matched, 1,836 endpoint and 384 new cases. Only the last 384 are additional draws. Their ID and shifted maxima were 0.38352% and 0.68562% after rounding up. See [all 60 cells](references.csv). The largest mass drift was below 2.23e-14.
5. **Ablations and failures.** The 96-case pilot produced 96 passes for each new primary method and 77 for the old neural control. Disabling direct acceptance, partitioning, warm correction or correction entirely gave 96/96 each. Without correction, 72 queries used fallback and the peak rose from 0.6340% to 2.1519%. These smooth cases provide no evidence that partitioning is necessary for accuracy. In 18 forced interventions, three unavailable providers recovered by correction, three additional failures recovered by fallback, six exhausted or disabled recovery attempts failed, three runs were cancelled and three timed out. The 12 unsuccessful attempts returned no complete field and stayed unverified.

## Spatial resolution on a different problem

A separate [P1 study](adaptive.md) starts from a continuous 64-interval periodic interpolant. Score every post-initial field against its exact translation over the union of input and output knots. The retained field model passed 64/256 profiles from each of two draws. The same-mesh response passed 132/256 on the first draw. At 128, 256 and 512 output intervals it passed 192, 256 and 256. The first passing resolution, 256, passed all 256 new inputs with a 5.8974% maximum. The high bands used a 10% goal. [Per-band measurements](spectra.csv) also report the best possible error of a field in the same output space.

The input-only planner takes a weight-specific gain estimate and the jumps in the input slope. Under the original band limits it passed 512/512 checks with a mean of 124.625 output intervals. With 5% imposed on **every** band, including a third seed, 768/768 passed with a peak below 3.398%. Another 260 checks on 65 rough and alternating inputs at two speeds and two periods passed with a maximum below 3.42%. These 1,540 checks include repeated inputs and criteria. No change was made to the 512-cell P0 comparison or the workbench's saved models.

## Sensitivity to faulty neural output

The [recovery stress experiment](faults.md) reuses the 384 independent reference checks. The original hybrid met the **project** limits on all 1,920 calls and showed no inaccurate acceptances. Every biased or inconsistent proposal triggered correction. Every forced correction failure triggered one classical fallback. The largest error was in transport under a 25% amplitude loss. All three families and 60 intervention cells are in [faults.csv](faults.csv).

| Intervention | Complete hybrid peak | Transport cases meeting the tighter ID/OOD reference limits |
| --- | ---: | ---: |
| Clean | 0.6937% | 128/128 |
| Biased proposals | 3.1739% | 23/128 |
| Second region biased after t = 1/8 for transients | 0.6877% | 128/128 |
| Unavailable predictor | 0.6877% | 128/128 |
| Forced correction failure | 2.9557% | 53/128 |

An inaccurate neural term can still enter the original bounded transport correction. The first-order fallback also diffuses the solution. To address these two effects, the [additional policy](guard.md) keeps the original prediction and at most one correction, with the original fallback disabled. It estimates the physical relative error of every frame. A missing candidate or any estimate over the budget selects a single **independent** DG P1 solve. Check the projected DG result again. The decision uses the specified bandwidth, initial averages, geometry, speed and output, without any true solution or population label. This is a separate optional policy. The original 5% and 10% comparison remains intact.

On the same 128 transport problems the biased and forced-recovery peaks both dropped to 0.68562%. A further 128 independent transport inputs used identical settings. Across 256 inputs with six states each, including reversed forecasts, all **1,536/1,536** trajectories passed the additional budget of 0.5% for the two-mode card and 1% with the third mode. Exactly 512 used DG, including all 256 missing candidates. None of the clean candidates needed DG. The largest final error was 0.98238% with a reversed prediction, rounded to five decimal places. This is separate from the 1,536 matched physical problems in the primary study. A perturbation counts as a repeat of its underlying input.

[Recovery details](guard.csv) report worst observed ratios, estimated maxima, cost of checking and recovery, and how often the initial candidate would have met the budget despite a switch. There were no such switches in this sample. In an independent audit of [9,248 previously saved trajectories](previous.csv) the computed estimate exceeded the measured relative error by between 8.89e-9 and 6.79e-6 including roundoff. No finite collection verifies the band limit of an arbitrary continuous function. Read the assumptions in the [proof](guard.md#algorithm-and-assumptions) before using the estimator.

A [separate check of the estimator](test_portable.py) used 1,024 random Fourier polynomials, including nonzero means and both odd and even grids. The four proposals per input were accurate averages, biased, reversed and noisy. On the 20,480 frames the largest shortfall against 16-point Gauss integration was 2.23e-16 or less. Excess conservatism reached 0.06883 in relative error on these broader spectra. A conservative estimate can cause avoidable work even on an acceptable field.

## Cost and repeatability

The [timing table](times.csv) uses the first 768-case cohort. Each of the four primary routes ran once per case and then three more times in a balanced order. A case contributes the median of those three warm calls. For each of 12 cells the table gives the median of first calls, warm median and p95, and warm differences from the classical control. The intervals are 95% bootstrap percentiles for differences of the statistics, resampling paired case identifiers 1,999 times with seed 20261221. The [stage costs](stages.csv) account separately for nonoverlapping operations and remaining solver and adapter time. Offline scoring is excluded. See [the calculation](summarize.py) for all denominators.

| Route | Setup, s | Warm mean, ms | 100 queries, ms each | 1,000 queries, ms each | 10,000 queries, ms each |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical classical | 0 | 26.681 | 26.681 | 26.681 | 26.681 |
| Learned response | 0.902 | 1.929 | 10.946 | 2.830 | 2.019 |
| With correction | 0.902 | 40.580 | 49.597 | 41.482 | 40.670 |
| Complete hybrid | 18.202 | 52.034 | 234.051 | 70.235 | 53.854 |

These estimates weight each cell equally. The last three columns add setup divided by the query count to the warm mean. Charge the three learned methods for roster creation, the full training and validation process and one load of all three models. Add calibration for the hybrid. Roster creation took 0.26 s, fitting and validation 0.64 s, loading 0.00171 s and calibration 17.30 s. The separate interval analysis took 4.07 s. Model-specific components and historical control loads are in [the recorded costs](results.json). No route is charged for development labor or solver process startup. A case's first call shares a process and may reuse compiled forms.

The learned response had lower median latency than the historical classical control in all 12 cells. The complete hybrid was slower in 11, with the ID heat cell the exception. Retaining the partition exchange and correcting every shifted input costs time. These observations support an accuracy result only. The development host was a Linux x86-64 WSL2 guest on an Intel Core i7-11800H. The main solver used logical CPU 2, one real MPI rank, one thread and `perf_counter`. The longest of the 21,450 recorded calls took 4.207 s or less. The guest exposed 16,246,640 KiB of RAM, below the proposed 16 GiB. Other development activity used different logical CPUs during portions of the replay. A dedicated timing run, true cold processes and the agreed target remain outstanding.

The final replay reproduced all 21,450 calls, including the 12 expected unsuccessful interventions. Compared with the initial experiment, the saved fields, actions, execution states, scores and verdicts matched exactly. Repeating the three supplements preserved all 3,852 native pairs, 1,920 original fault trials and 1,536 guarded trajectories. On the native pairs a separate rebuild without the optional numerical and training frameworks produced the same per-case record. Its 24,840 measured frame errors agreed with the two-rule assessment within 8.30e-15.

## Reproduction

Use an existing Python 3.14 environment at the checkout root. Give each experiment a fresh directory name. A full checkout needs Git history for revision `6714fa890f4155ee7f06198ca721a00a4b18d903`. The Linux host used Python 3.14.8, NumPy 2.5.4 and SciPy 1.18.1. All computations here used CPU float64. No client file, reserved reference, personal operator library or internet connection is needed.

### Standalone finite element and neural results

```sh
bash research/response/portable.sh native-replay
```

This [standalone script](portable.sh) uses the historical generator only to reproduce development input identities. It fits the 36 candidates from training fields, checks the selected model digests and applies [both product methods](../../examples/parameterized.py) and [independent physical integration](independent.py) to the same 3,852 problems. Each line in `.local/native-replay/measurements.jsonl` contains a pair of results, including the initial and later errors. The experiment is deterministic on this host. A different BLAS or build may change the fitted weights. Investigate any digest mismatch before using the results.

The local [demonstration kit](kit.md) includes these inputs and the three selected responses. It runs without a Git checkout. From its extracted directory the following checks take only the product dependencies. Use `--full` to include all cohorts in the second command.

```sh
sha256sum --quiet -c SHA256SUMS
PYTHONPATH=src:. python -B research/response/portable.py
```

### Historical hybrid and controlled comparisons

The complete replay also requires the earlier CPU environment with DOLFINx 0.11.0, PETSc 3.25.6, mpi4py 4.1.2 and PyTorch 2.14.1+cu132. Use one real MPI rank. The historical control weights are private. The scripts read `.local/s11-{poisson,heat,transport}-01/selected.pt` and `.local/accuracy-02/models/.operators/runs/bb2141cfba0b9335526ba9078bd4ba77/weights-80.npz`. The new operator and the native test above do not require these four controls. For a hybrid example without the controls use `PYTHONPATH=study:. python -B research/response/demo.py --method all` inside the extracted kit.

```sh
export REPLAY_CPU=2
bash research/response/reproduce.sh matched-replay
bash research/response/reference.sh matched-replay
bash research/response/extensions.sh matched-replay
PYTHONPATH=.local/matched-replay/src:. python -B -m pytest -q -o pythonpath=. research/response/test_audit.py
PYTHONPATH=src:. python -B -m pytest -q research/response/test_portable.py
```

The scripts pin each process to an available logical CPU, require GNU time, timeout and sha256sum, and retain every query and field under `.local/matched-replay/`. Results go to its `tables/` directory. The [first script](reproduce.sh) fits, calibrates, evaluates the primary comparison and repeats the spectral experiment. The [second](reference.sh) runs the full native comparison with both measurement methods. The [third](extensions.sh) runs perturbations, checks the recovery policy and produces the tables. The [review](review.py) cross-checks output digests, denominators, timings, repeated calls, reference ratios, outcomes and injected errors. Run the scripts in order. Never reuse an interrupted destination. To redraw the figure from the reported data use `MPLBACKEND=Agg python -B research/response/figure.py research/response/cells.csv new-figure.png` with Matplotlib 3.11.2.

## Scope of the decision

Codex accepted the algorithm changes for internal development. See the [technical handoff](../../docs/tasks/accuracy.md) for precise file identities, verification and outstanding gates. Existing workbench models and saved jobs retain their behavior. The proposed project criterion, the tighter numerical reference check and the optional transport recovery budget are different decisions. The hybrid result here depends on the archived partitioned solvers. No accuracy, timing or robustness claim extends to arbitrary PDEs, unresolved bandwidth, new coefficients, alternative geometries or a different implementation. A signed schedule, separate final-test access and a new controlled execution remain outstanding.
