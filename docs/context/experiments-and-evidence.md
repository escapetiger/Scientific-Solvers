# Context: data, experiments and scientific evidence

Read the task's benchmark specification when it exists and [requirements](../project/requirements.md). Future specifications live at `docs/benchmarks/<id>.md`; T004 creates them. A missing specification must be reported or authored, not imagined.

## Information separation
Training references supervise training. Validation supports model selection. A separate calibration partition (possibly an explicitly disjoint part of validation) supports reliability/threshold fitting. Final ID/OOD inputs may be run through a frozen method, but their reference labels/errors are restricted to offline evaluation. Split by independent PDE instance/trajectory before extracting patches or time windows. Do not leak neighboring samples, fitted normalization or tuned thresholds across splits.

Define OOD shifts before final evaluation: parameter extrapolation, coefficient/boundary shifts and agreed same-topology geometry changes. Any OOD development/calibration data must be separated from final OOD data. Report changed protocols as new experiments, not unchanged tests.

## Numerical and statistical protocol
Declare equations, domains, parameter ranges, solver/reference tolerances, quadrature, metric/norm, near-zero denominator convention, transient checkpoints, aggregation, failures and repetitions. Report reference uncertainty and method limitations. Predeclare quality targets, random seeds/sample counts and analyses before confirmatory runs.

## Cost and provenance
Record commit/dirty state, configurations/hashes, environment/hardware identity, data/model/split IDs, status, metrics, decisions and artifact hashes. Report data generation, training, load/compile, inference, diagnostics, transfers, adaptation, correction, fallback and end-to-end cost; avoid double-counting overlapping timers. Separate cold and warm timing and synchronize GPU workloads. Report variability, failures and memory, not only the best run.

Compare equivalent problems and quality thresholds with a credible tuned classical baseline. Give amortized cost versus query count; do not claim a break-even point when hybrid online cost is not lower. Plot/table scripts must trace back to actual recorded runs. A document review, a local smoke test and a reproducible benchmark are different evidence.
