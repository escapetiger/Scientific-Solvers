# Stage 1 paired validation and forced correction

14 December 2026 · S13 · [Per-case manifest](../../research/contracts/validation-results.json) · [Data](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage1-datasets.md) · [Models](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage1-models.md)

## Result

One neural transport trajectory missed the 5% development target. The worst checkpoint error was 9.201% at t=0.25, following 0.383%, 0.388% and 0.421% at the earlier checkpoints. Its trapezoidal ratio of 4.614% conceals the late excursion. Keep the positive-time maximum as the primary diagnostic. Preserve the case when developing recovery. Validation supplied model selection and therefore gives an optimistic picture of in-distribution performance. Calibration and final ID/OOD cases remain unused here.

| Family | Route | At most 5% | Mean error | Worst error | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Poisson | Classical | 32/32 | 0.280% | 0.297% | 33.36 | 138.21 |
| Poisson | Neural | 32/32 | 0.408% | 3.698% | 1.65 | 2.76 |
| Heat | Classical | 32/32 | 0.211% | 0.236% | 49.33 | 75.54 |
| Heat | Neural | 32/32 | 0.230% | 0.248% | 2.23 | 3.90 |
| Transport | Classical | 32/32 | 0.569% | 0.846% | 7.31 | 13.75 |
| Transport | Neural | 31/32 | 1.848% | 9.201% | 1.38 | 2.21 |

Each row covers 32 physical groups and one measured attempt per group. No execution failures or unverified outputs occurred. A two-sided 95% Wilson interval for the pass fraction is 89.28–100% for 32/32 and 84.26–99.45% for 31/32. Treat these intervals as descriptive. They ignore selection and assume independent common-risk cases despite the balanced transport signs. No OOD population, repeated timing distribution on a single query or guarantee of generalisation follows.

## Forced intervention

On the first Poisson validation input the runtime deliberately refused its neural field regardless of its measured residual. It assembled the same 32-subdivision P1 problem and started CG/Jacobi with the predicted field. The solve used 91 of 256 allowed iterations. Total intervention time was 96.65 ms including assembly, prediction, both indicator evaluations and correction. The relative algebraic residual fell from 0.001904 to 9.27e-13 with zero boundary discrepancy before and after. Continuous relative error **increased from 0.190% to 0.285%**. Both fields met the proposed threshold. Enforcing the discrete equations can move a good prediction farther from the continuous solution. Keep diagnostics and accuracy distinct. This single injected event tests execution only. It is excluded from all six rows, does not measure nominal rejection frequency and provides no fitted acceptance rule.

## Protocol and reconstruction

The [query worker](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/stage1_execute.py) runs in a separate namespace with only the validation parameters, selected checkpoints, software and an empty private output directory. It has no reference store or offline evaluation step. Checkpoint loading uses the selected weights and verified metadata. The [launcher](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/stage1_compare.py) waits for process exit and hashes the unscored outputs. The [offline assessment](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/src/scientific_solvers/validation.py) checks for matching job and output inventories before integrating the analytic solution. Use the existing scientific environment from the repository root with Bubblewrap and a fresh destination.

```sh
PYTHONPATH=src /usr/bin/time -v timeout 600s python -B scripts/stage1_compare.py execute .local/s13-replay
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python -B scripts/stage1_compare.py score .local/s13-replay
```

All validation domains are unit size. Poisson uses serial FEniCSx CG/Jacobi and heat uses backward Euler with 64 steps and direct linear solves. All rectangle outputs are detached P1 fields on 32 subdivisions per axis. Transport compares periodic upwind at CFL at most 0.5 with a spectral prediction on the same 512 uniform cells. Score physical continuous relative spatial L2 with degree 8 and 12 triangle rules or 8- and 12-point cell quadrature. Require agreement within 1e-10 and verified norm above 1e-12. For trajectories log absolute, norm and relative measurements at all four times, the worst positive-time error and weighted ratio. Hash-bound private scores retain the individual measurements. The per-case manifest lists the primary scores and costs only.

The CPU run alternates order by group. Wall times include geometry construction, assembly when needed, solves or model prediction and detached export. They exclude scoring, rollout file writes, process startup, preloading and shared imports. Model load took 10.83, 6.27 and 6.11 ms for Poisson, heat and transport. First-use native compilation may affect the classical timing. Worker wall including startup and serialization was 11.86 s. The separate [training record](../../research/evidence/S11/check-01.md) gives preparation costs. These implementations were not tuned for equivalent quality. The observed timings cannot establish amortized acceleration or a production speedup. No endpoint, client or hardware condition is finalized here.
