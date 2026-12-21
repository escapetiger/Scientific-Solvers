# ADR-0013 · Learn and check spectral responses on the three smooth families

**Accepted** on 21 December 2026 in Asia/Shanghai by Codex under [internal delegation](../../development/workflow.md#codex-delegation). The owner requested optimization against the project error targets. Codex selected these internal methods, the additional validation draws and the recovery experiment. This extends [ADR-0009](ADR-0009-operator-experiments.md) and [ADR-0010](ADR-0010-workspaces.md) for a separate Python use case. Existing trial schemas, supported workbench configurations, study populations, test authority and the single-language interface remain unchanged.

## Decision and rationale

The three [parameterized cards](../../project/benchmark-cards.md) have constant coefficients and separable spatial modes. A fixed-configuration network performed poorly on some changed frequencies, coefficients and initial data. Fit a small scalar or complex function of a dimensionless frequency and share it across modes. Keep the network, checkpoint and spatial transforms independently callable. Positive-frequency Fourier coefficients and real sine coefficients have different conventions. Keep the channel axis explicit. Use a digest-checked data-only checkpoint and detached CPU float64 arrays. The implementation uses NumPy and SciPy.

Keep physical representation separate from the learned map. Give the 512-cell P0 transport benchmark and the continuous periodic P1 exercise different functions and scores. The P1 planner uses only initial slope jumps, a model-specific bound on multiplier error and a user-supplied budget. The P0 estimator needs a declared continuous bandwidth. It checks all frames against an independent numerical evolution with a truncation bound. Orchestration makes at most one recovery call, checks it too and returns evidence with the selected field. Missing or invalid information cannot turn into a reported reference pass.

Use the frozen partition implementations solely in a separate study process. Evaluate the original comparisons and the additional DG recovery budget independently. Preserve old decisions, results, charged work and failures. None of these algorithms changes the default method for a user job or the local model library. No archived package or training framework becomes a product dependency.

## Consequences and review

The product can fit and reload new responses, map data on uniform grids, estimate the resolution of continuous P1 transport and check a P0 proposal without future labels. The public [example](../../../examples/parameterized.py) supplies an independent recovery solve. Access to the full historical demonstration still requires its numerical runtime. The estimates use declared bandwidth or a specific weight enclosure and real arithmetic. Unknown spectra, nonuniform geometry and finite precision limit extrapolation.

Codex reviewed the input and reference boundaries, validation and calibration keys, mathematical assumptions, policy limits, failure paths and replay under the standing delegation. See the [experiment](../../../research/response/README.md), [user guide](../../response.md) and [technical handoff](../../tasks/accuracy.md). The [draft test conditions](../../project/test-schedule-v2.md) and controlled S25 release remain separate from this internal decision.
