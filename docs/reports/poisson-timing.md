# Why do Poisson warm times vary by position?

**Exploratory follow-up • 14 December 2026 UTC**

The [independent study](final-research.md) found a strong dependence on the order of the three warm calls. This follow-up was planned **after** the original analysis and private archive. It inspects the existing observations and uses four different integration fixtures to check one possible explanation. No model, tolerance, execution record or cost projection changed.

## Position in the original experiment

All three warm calls within each primary assignment used the same physical input, worker, checkpoint and solver. For each hybrid population, choose the position with the largest observed median wall time. Compare its exclusive stage time with the average of that stage on the other two calls within the same physical group. Then take the median of those paired differences. This descriptive comparison uses all 64 inputs. Its choice of position is retrospective.

| Population | Warm 1 ms | Warm 2 ms | Warm 3 ms | Slowest position | Groups with that same slowest call | Largest stage excess |
|---|---:|---:|---:|---|---:|---|
| ID | 38.37 | 39.14 | 120.10 | Third | 64/64 | Diagnostic, 81.65 ms |
| Parameter | 150.17 | 68.99 | 67.76 | First | 64/64 | Correction, 81.33 ms |
| Condition | 147.98 | 65.85 | 65.05 | First | 64/64 | Correction, 80.42 ms |
| Geometry | 146.99 | 65.39 | 65.03 | First | 64/64 | Correction, 81.35 ms |

The alignment differs by route even on the same inputs. With the parameter shift, global correction peaked on the third warm call, full hybrid on the first and cold correction on the second. One unusually slow call can strongly affect the mean even when a three-run median changes little. The [cost projections](../../research/rehearsal/results/cost.csv) keep every measured repetition. The original measurements contain no timestamps for garbage collection.

## Instrumented check on separate fixtures

The [follow-up program](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/inspect_poisson_repeats.py) used the four Poisson ID and conductivity fixtures from the S23 integration set. These physical identities are separate from the 768 comparison inputs. It paired an ordinary process and an observed process for classical, neural, corrected, full hybrid and cold correction. Process order reversed with the fixture index. Each of the 40 processes used one cold and three successive warm calls. Outputs and actions were compared before interpreting times. Offline scoring checked each field separately from the runtime diagnostic.

In an isolated process, a callback recorded start and stop times of generation-2 Python garbage collection. It left collection enabled with the original thresholds. No collection was requested, suppressed or moved. The ordinary controls used the unchanged worker. The observed processes loaded the worker as a module and installed the callback before running it. This difference can affect allocation timing.

The worker brackets each solve with a pair of process-local markers. Their interval includes small file and timer setup costs. Let W be the duration of this window, T the recorded query duration and C the sum of generation-2 collection intervals inside the window. The time in collection during the query must lie between max(0, C − (W − T)) and min(C, T). The bounds measure overlap. The recoverable time remains unknown. The script rejects invalid or overlapping clock intervals and checks its input and result digests.

## Results of the probe

All 160 calls completed. For each of the 20 pairs the eight calls agreed on the returned field hash, actions, execution state, runtime check and offline grade. One neural prediction under the conductivity shift missed the proposed limit in both processes and all their repeats. It accounts for the eight failing grades. The other 19 pairs passed the offline check. The observed processes reported identical collector thresholds of (2000, 10, 10) before and after the run.

Define the warm excess within each process as its longest warm time minus the mean of the other two. The ranges below include all observations. A *pair* represents one integration fixture and one solver route.

| Routes | Pairs | Ordinary excess, median [range] ms | Observed excess, median [range] ms | Observed warm calls with positive overlap |
|---|---:|---:|---:|---:|
| Global correction, full hybrid, cold correction | 12 | 82.91 [74.49, 581.18] | 91.01 [78.74, 104.15] | 12/36 |
| Classical, neural | 8 | 0.91 [0.20, 4.64] | 0.59 [0.21, 4.02] | 0/24 |

For each of the twelve pairs in the first row, both processes peaked at the same warm position as the corresponding original population and method. Every observed process in that row overlapped generation-2 collection on its slowest warm call alone. Across these twelve calls the median lower bound was 86.29 ms and the median upper bound was 86.58 ms. Individual lower bounds ranged from 79.82 to 100.47 ms. Even the upper bound was zero on all 48 other observed warm calls.

The outlier in the ordinary group was an ID hybrid with warm times 568.17, 354.59 and 1,042.56 ms. This worker had no collection timestamps. The wide range and the small fixture count preclude a precise causal estimate. These observations support investigating memory management alongside the numerical work in a future experiment. In particular, a stage where a collection occurs need not be the stage that allocated the objects. No cost was subtracted from any method.

The [machine record](../../research/rehearsal/poisson-clock.json) has the 20 original cell summaries, pairs, timing bounds, thresholds and input digests. The [run log](../../research/rehearsal/README.md) includes synthetic interval checks and the commands. A read-only check on this host uses the original study and private worker directories.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/inspect_poisson_repeats.py study-poisson-clock-01
```
