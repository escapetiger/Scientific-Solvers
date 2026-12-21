# Hybrid recovery under faulty predictions

Supplement declared on 21 December 2026 after the native reference comparison. Retain the five-method study as recorded. Use the same frozen weights, support check, policy, mesh, time steps, iteration bounds and output test. None of these cases selects a model. Reuse the 384 distinct development inputs in `reference-1`. They have been seen for the native comparison. This is a paired perturbation experiment with 32 inputs per cell, including both signs and the two conductivity tails. Keep it separate from the two main cohorts.

Execute the complete partitioned hybrid five times on each query, in rotating order. All changes below occur at the provider boundary. Never supply scored errors or cohort membership to a solver.

| Intervention | Operation |
| --- | --- |
| Clean | Run the chosen response unchanged. |
| Bias | Multiply the prediction relative to the prescribed ambient trace by 0.75. Scale the signed transport field by 0.75. |
| Interface | Apply the same perturbation only on the second region. For time-dependent problems start strictly after t = 1/8, including all later proposals. |
| Unavailable | Fail the neural provider. Keep correction available. |
| Recovery | Fail the neural provider and the first attempt at numerical correction, forcing the original classical fallback. |

Require every scheduled case to return a complete valid field, preserve the bounded action sequence and pass the project target at the worst positive checkpoint or the steady solve. Require the recovery injection to reach the fallback. Record the direct, corrected and fallback counts and all misses. Assess both quadrature rules and the separate P1/P0 integration implementation on saved fields. Do not retry a difficult case or use this comparison as evidence for arbitrary corruption. Retain the original budget and allocate at most 25 CPU minutes and 256 MiB of outputs for this supplement.
