# Reproducing the three-family comparison

**Internal engineering record • 14 December 2026 UTC**

Codex ran this check on the owner's existing Linux host. It tests the numerical results of a [frozen development study](../../research/rehearsal/freeze.json). The [English report](final-research.md), [PDF](final-research.pdf) and [offline explorer](study-explorer.html) use the original measurements. For the private kit follow the [restoration guide](../delivery/local-replay.md). The [execution record](../../research/rehearsal/README.md) contains the actual commands and incidents.

## What was held fixed

- The study has 768 independent physical groups, 64 per family and population. The original Stage 1 catalogue, earlier pilot and integration groups are disjoint from this draw. The [access checks](../../research/rehearsal/resources.json) covered all 12 reserved roles with no label reads.
- The [study protocol](../development/rehearsal-protocol.md) specifies how to choose the first warm query, grade each trajectory and count missing attempts. It fixes the tolerance for a replay and forbids replacing a missing result. The workload and analysis scripts were frozen with the model, configuration, policy, environment and run order.
- The source revision was `ed9c229c1fccf44ef06c703a3e8e5fd4606aedc8` with local changes. Use the individual digests in the freeze and wheel record to identify the actual executable code. The wheel packages the same 36 solver modules. Both builds yielded the same bytes. The import probe loaded zero optional frameworks.
- A separate numerical check measured the same archived fields with element mass integrals and analytic Fourier loads. Across all 6,154 available primary fields the [maximum primary error difference](../../research/rehearsal/results/independent.json) was 2.182e-13 with zero changed grades. [Independent statistics](../../research/rehearsal/crosscheck.json) checked all 96 cells, 864 estimates and 1,296 contrasts.

## Which environment was exercised

Both runs used CPU 6 on the same Intel Core i7-11800H WSL2 host, real float64, one MPI rank and a single computational thread. The host exposed 15.49 GiB and retained the OS page cache. Physical host exclusivity was uncontrolled. The proposed 16 GiB target remains unqualified.

| Component | Original measurement | Numerical replay |
|---|---|---|
| Software | Working sources | Extracted wheel at `/package/scientific_solvers` |
| CPython, NumPy | 3.14.8, 2.5.4 | 3.14.8, 2.5.4 |
| DOLFINx, UFL | 0.11.0, 2026.1.0 | 0.11.0, 2026.1.0 |
| PETSc | Real double, petsc4py 3.25.6 | Real double, PETSc 3.25.6 |
| PyTorch | 2.14.1+cu132 on CPU | 2.14.1+cpu |
| Process lifetime | One process per assignment. One cold and three warm executions per nominal assignment | Shared workers. One execution per available primary |
| Timing purpose | Per-query and lifecycle comparisons | Diagnostics for numerical reproduction |

The wheel build used local sources, offline tools and a read-only prefix. The replay used the [previously reconstructed CPU prefix](../development/reconstruction.md) mounted read-only. The Python binaries have distinct digests. No package or environment was installed or changed during this check. The replay tests use extracted wheel bytes for both the import path and source paths used in subprocess fixtures. A fresh installation, target-host reconstruction and independent witnessing remain open.

## Inputs, examples and recovery

The core suite passed 183 tests. The numerical suite passed 83 and **skipped one** check requiring actual CUDA in the CPU prefix. All 12 public examples returned successful complete fields and passed independent measurement. The following percentages are relative errors for one example per family, rounded after grading. They have no role in the population estimates.

| Example | Classical | Neural | Corrected | Hybrid | Hybrid action |
|---|---:|---:|---:|---:|---|
| Poisson | 0.27538% | 0.31324% | 0.27538% | 0.31324% | ACCEPT |
| Heat | 0.21699% | 0.24100% | 0.21699% | 0.20818% | ACCEPT |
| Transport | 0.55355% | 1.26496% | 0.37783% | 0.40800% | ACCEPT |

The [24-query demonstration](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage2-demo.md) included 18 successful requests and six expected exhaustions. Its independent trace check passed. The demonstration uses separate fixtures from the 36 injected events in the study.

For each family the reference worker regenerated 128 training, 32 validation and 64 calibration fields from the input descriptors. Comparison happened after generation. All 672 development fields were identical. The largest field, scalar and saved model probe differences were zero. Reload included the selected checkpoint, optimizer state, training specification and validation criterion. This checks checkpoint reuse. No additional training or model selection was performed.

## How to interpret a match

The [replay launcher](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tools/study/replay.py) isolates the classical and trained routes in six workers. Each sees only the permitted runtime, inputs, small manifests and its model when required. An outer process reads original development observations, checks identity and request digests, and measures the detached result offline. It compares field hashes first. Any changed field must have identical geometry and observation times and each value must differ by at most 1e-10 + 1e-8 times the original magnitude. A primary error may differ by at most 1e-8. Execution, action sequence, runtime and reference grades, acceptance and fallback must match exactly. A changed grade always fails the check.

The [reconciliation utility](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tools/study/reconcile.py) reads the ordered differences, checks the original receipts and reconstructs the scheduled count, measured count, grades, mean, median, 95th percentile and maximum error for every cell. An accuracy miss that recurs is a reproduced limitation. An intervention can correctly yield a timeout, cancellation or exhausted recovery.

### Discrepancy register

| Observation | Count | Treatment |
|---|---:|---|
| Worker interruption at [unit 892](../../research/rehearsal/README.md#14-december-2026-utc--dispatch-interruption) | 4 attempts | Poisson parameter shift with direct acceptance disabled. No primary returned. Retain the original receipt and skip its numerical comparison. |
| Worker interruption at [unit 1070](../../research/rehearsal/README.md#second-dispatch-interruption) | 4 attempts | Heat ID with a cold correction seed. Preserve the partial cold start and skip its missing primary. |
| Standalone neural misses | 156 | All are measured outcomes, including 37 Poisson and 119 transport misses. No threshold adjustment. |
| Forced events without complete solutions | 24 | Twelve failures, six timeouts and six cancellations. Keep them separate from nominal frequencies. Each has unverified solution accuracy. |
| CPU-only prefix | 1 skipped test | The CUDA test requires actual hardware and was skipped in this prefix. |

All 3,072 primary route assignments returned results. The two missing ablation primaries remain in pass denominators. Each affected ablation cell has 63 measured errors among 64 scheduled inputs. The [cost table](../../research/rehearsal/results/cost.csv) withholds both projections. Neither the 36 controlled interventions nor the new replay timings enter the original cost model.

### Exploratory checks after the primary analysis

The [descriptive follow-up](../../research/rehearsal/diagnostics.json) uses the original observations without refitting. Of the 156 neural misses, 152 coincided with correction in the paired hybrid and four corresponded to direct accepts on different transport fields. The hybrid updates conservative fluxes and checks energy even on the direct path. For transport the supplementary weighted error ratio would hide 19 standalone misses against the worst positive checkpoint, including four ID, seven speed and eight third-mode cases.

The Poisson ID hybrid medians at successive warm positions were 38.37, 39.14 and 120.10 ms. The across-group median of the three-run medians was 39.62 ms. The mean warm time used for cost was 67.94 ms. These summaries answer different questions. No time was discarded and no cause is assigned to the order dependence.

For Heat ID the median of paired warm-median differences was −0.981 ms with a 95% bootstrap interval of [−1.718, −0.350] ms. The mean paired saving was 1.641 ms with endpoints 0.203 and 3.650 ms. With a fixed 71.816 s first-query premium, the projected crossover is 43,754 queries. Inserting the two saving endpoints instead yields 353,328 or 19,677. This sensitivity calculation omits uncertainty in the premium and model lifetime. It provides no joint confidence interval for the crossover.

## Comparison result

The [complete replay](../../research/rehearsal/reproduction.json) took 545.08 s including tests, examples, the demonstration and reference checks. All 6,180 assignment records reconciled. The 6,178 executions comprised 6,142 nominal requests and 36 injected events. The two missing original primaries were explicitly skipped. No returned query changed its action sequence, execution or grade. The nominal outcomes included 5,986 passes and 156 measured accuracy misses.

| Comparison | Result |
|---|---:|
| Complete primary fields with equal bytes | 6,154 / 6,154 |
| Largest per-value change | 0 |
| Largest primary error change per query | 0 |
| Reconciled nominal cells | 96 / 96 |
| Largest change in a cell statistic | 2.22045e-16 |
| Outstanding comparison mismatches | 0 |

The [per-cell record](../../research/rehearsal/reconciliation.json) locates the largest discrepancy in the transport condition-shift neural 95th percentile. The independent reductions evaluate the same linear quantile with slightly different floating-point arithmetic. The difference is below 1e-8. Both calculations retain all 48 misses in that cell. The [full example report](../../research/rehearsal/reproduction.json) also contains the runtime, probes, per-batch hashes, timing scope and skipped receipts. The private development workspace retains the raw replay and ordered differences under `.local/study-replay-main-01/`. The kit supports regenerating them from the original observations.

## Identities and limits

| Object | SHA256 |
|---|---|
| Development freeze | `9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704` |
| Solver source | `f3207f062211f033599b174c036d5302df95eb35b9e8bfb883768305f1a24d23` |
| Wheel | `f8097e90c04dad804af2873545f83fb0efbee20ee1901c1ba3689df4c341742d` |
| Original observations | `6aeb0401307b0302860281248b923ece8ad079e78fcd77a826d65dfb0a476332` |
| Original [export](../../research/rehearsal/results/index.json) | `b82370f7411222c9f78b885e3dd7f1679fefe37c1cab754a9613c450e81f21bb` |
| Ordered replay differences | `959cb8ea75ed639453812a8094d5d2e704891b89149f04cf12692a69ee0185d1` |
| Numerical replay | `e9f2ce42b87c85bc324edbecaedee6214edfbe56dffe20c8ca66d207fba39586` |
| Cell reconciliation | `bbc14d6bb88d291bd9b4a4b05d45292b872471e551c0ae41485f5f75264eec55` |

This result supports same-host development reproduction. No client witness or external run was recorded. No reserved label, external server or new installation participated. The [deviation register](../delivery/review.md#deviations-and-external-dependencies) and [technical review](../delivery/development-review.md) distinguish this record from the unsigned schedule, target approval, receipt and acceptance.
