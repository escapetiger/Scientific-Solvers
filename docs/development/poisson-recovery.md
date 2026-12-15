# Bounded Poisson recovery

The [recovery function](../../src/scientific_solvers/poisson_recovery.py) accepts a zero-argument prediction provider, physical input and assembled criterion. The [example](../../scripts/poisson_recovery.py) loads the selected CPU weights and checks model, dataset and assembly identities against the [S17 calibration](../reports/poisson-diagnostics.md). Use a trusted calibration record. The provider is caller-owned and must use the matching model. Scope is the unshifted unit square with 32 subdivisions per axis. Recalibrate when changing the model, representation, mesh or diagnostic.

One call produces a detached field or no field and an outcome with execution status, runtime assessment, reference assessment and trace. Each attempt records a clock, provider status and any available diagnostic. The measured query begins before parameter validation and ends after native cleanup. The process loads weights separately.

1. Predict and check the assembled relative residual and boundary discrepancy. A usable proposal within the criterion returns immediately.
2. On refusal with a usable field, apply one CG/Jacobi solve from that estimate, capped at 256 iterations. Reassess the output. A missing proposal skips correction.
3. When needed, make one classical attempt from zero, capped at 1000 iterations. Share the assembled matrix and right-hand side. Recheck the candidate and preserve the failed attempt. Never return an accepted field after a failed final solve.
4. Cancellation and timeout are cooperative around calls. The default query budget is 30 s. Use a supervisor for hard termination. In the [recorded exercise](../../research/contracts/poisson-recovery.json) the stop cases halt before prediction. All reference assessments remain UNVERIFIED.

## Controlled exercise

The first validation query ran once without modification. The first call includes cold native initialization. Three separate cases scaled its proposal by one half. With full correction budget CG converged in 91 iterations. Limiting correction to one step forced a zero-start fallback, which converged in 91 iterations. Capping both attempts at one led to terminal failure without a field. The independent solver calls agreed on status, iteration count and convergence reason. Cancellation and an intentionally exhausted wall budget returned no field.

The full record contains all attempts and measured times. This checks bounded control and cost visibility. These injected cases cannot estimate production failure frequency, speed or true error. The [paired validation](../reports/stage1-comparison.md) already illustrates that small residual and small continuous error are distinct.

For local replay in the verified environment use a fresh destination. The recorded evidence additionally isolates the worker with Bubblewrap.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python -B scripts/poisson_recovery.py --model .local/s11-poisson-01/selected.pt --output .local/s18-replay.json
```
