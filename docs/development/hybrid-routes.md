# Comparing the Poisson routes and extending them in time

[Implementation](../../src/scientific_solvers/coordinated_poisson.py) · [Validation example](../../scripts/poisson_comparison.py) · [Development results](../../research/contracts/poisson-routes.json) · [Calibration](../../research/contracts/poisson-calibration.json)

## Query contract

Use `solve_poisson(p, method, predict=..., criterion=...)` on CPU, one MPI rank. Supply the five physical parameters in [the benchmark](../benchmarks/poisson.md). The optional provider receives a strip index and an owned tuple of physical coordinate pairs. It returns an equally long tuple of detached Python floats in the supplied order. The returned P1 field owns copied scalar values, reference nodes and connectivity. Recover physical points by multiplying the first coordinate by L. N=32 throughout. The classical route requires no model. The neural route requires no FEM backend.

For the hybrid, load the selected double-precision model with the dataset and model identities from the [model manifest](../../research/contracts/stage1-models.json) and bind the S17 criterion to that checkpoint and the measured assembly source. The validation script shows these checks before the first query. Passing an arbitrary provider directly tests integration only. Calibrated coverage applies solely to the bound provider and its input support.

| Method | Executed work |
|---|---|
| classical | Monolithic CG/Jacobi from zero, at most 1,000 iterations |
| neural | Global prediction on the canonical P1 grid |
| corrected | Global prediction followed by one unconditional warm CG/Jacobi solve, at most 256 iterations |
| hybrid | Two predictions, interface exchange, assembled residual test, bounded Schwarz on demand, one cold global recovery on failure |

The hybrid joins two overlapping strips with four mesh intervals on either side of the midpoint. It discards both proposals on an invalid trace or a jump above 1e-10. An admissible prediction can finish directly within the calibration support if its assembled residual ratio is at most 0.047434668758532195 and its external boundary defect at most 1e-10. Calibration is empirical. Shifted inputs require a numerical solve even with a small indicator. A failed join switches to the constant boundary lift. Numerical correction uses the [two-strip method](../reports/poisson-strips.md) with at most 40 sweeps, a 15 s local budget and an exchange tolerance of 1e-8. Recheck numerical outputs including any fallback at residual 1e-9 and boundary tolerance 1e-10. A finite failed diagnostic retains its separate runtime status. Solver exhaustion returns no field. The default 30 s query budget and cancellation checks are cooperative around native calls.

Ablations remove partitioning (global prediction and CG correction), disable direct acceptance, bypass correction to recovery, remove the warm correction seed or disable recovery. Preserve the same input, model, diagnostic criteria and other stages. Keep induced failures in separate records.

## Development exercise

Run the sandbox and offline checks in `research/evidence/S20/check-01.md`. Use fresh private outputs for new executions. Only the scorer imports the continuous evaluator. Rotate method order across eight validation groups. Assess every successful P1 field at degrees 8 and 12. The two results must agree within 1e-10 in relative error. Compare replays by field hashes, errors, ordered actions, solver work and status, allowing wall times to vary.

All 32 nominal fields met the proposed 5% ID threshold in the initial run. The maximum relative errors were 0.289% for both CG routes and 1.773% for both learning routes without a CG solve. All eight nominal hybrids accepted their proposals. Single-run median query times in method order were 25.8, 1.69, 38.2 and 38.2 ms. Loading is separate. This small validation exercise includes first-call effects and gives no speed guarantee. A separate half-amplitude intervention triggered correction, an overlap corruption discarded both guesses, a failed right block triggered 91 cold CG iterations, and a one-iteration rescue exhausted its budget.

## Transient requirements

Use a trajectory as the unit of allocation, calibration and resampling. Give the provider physical points or cell edges and requested times. Retain the supplied initial state, all required checkpoints, the last committed time and any failed prefix. Test the maximum post-initial error separately from the time-weighted ratio. A provisional advance writes into separate storage. On rejection roll back including interface data, recompute the same interval from the latest trusted state and commit exactly once. Discard a failed recovery without advancing the clock.

Record window indices, physical times, actual stage costs and policy decisions. Heat requires a shared conforming trace, weak equation defect, boundary and energy checks. Transport requires a signed conservative shared flux, periodic closure, CFL and total mass checks using the same old state on both sides. Shift detection uses physical query inputs only. Store the calibration identity, criterion and observed diagnostics separately from the offline validation result. The exclusive stage totals plus residual overhead equal query wall time. Nested solver and exchange times describe components and must never be added again.
