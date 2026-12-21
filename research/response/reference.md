# Additional numerical reference experiment

Declared by Codex on 21 December 2026 after the primary comparison. The first-order P0 control for transport cleared the proposed system error limits. Some of its errors exceeded the tighter reference-quality limits. The primary comparison uses a continuous analytic reference throughout. Keep that reference, the learned weights, original baseline and complete hybrid unchanged.

## Independent classical computation

Test the current product's finite element library without a neural operator, forecast or reference in the execution path. Use the same physical groups, assumptions and output sizes as in the [protocol](plan.md).

- On the rectangle, use continuous P1 on the same triangles for the elliptic and parabolic cases. Use the full forcing, a constant boundary lift and 64 backward Euler steps for heat.
- On the periodic line, project the specified input into discontinuous P1 with degree-eight integration. Advance with upwind flux, fourth-order Taylor stepping and the library's step limit. Export the exact mean of the computed linear polynomial on every cell. This uses twice as many spatial coefficients and more time steps than first-order P0. Keep the 512-cell P0 representation for physical scoring. Require drift in the conserved mass at most 1e-10.
- Independently verify the exported field against the [continuous reference](independent.py) and physical quadrature. Require every initial and positive observation as well as an execution success. Record initial error separately and use the worst positive time. Require relative error at most 0.005 on ID groups and at most 0.01 on shifted groups for **each** reference candidate. This is a more demanding criterion than system attainment. Retain all rejections and the original control.
- On the same queries check an independently assembled public example of the product neural path against the previously saved results, with absolute tolerance 1e-10. Do not select or refit the network.

Run the 96 pilot cases first. Then use both 768-case cohorts and 1,836 stress cases for paired checks, including combinations of shifts. For an independent check, add 32 fresh cases per cell using the key `response-20261221:reference-1` with the same sampler and exclusion rules. Use no cases for fitting. Keep the confirmatory cohorts distinct from stress points and the fresh check. Retain 30 s per query and the existing [computational budget](../../docs/tasks/accuracy.md). Allocate up to 45 CPU minutes and 512 MiB of outputs for this supplement. On rejection diagnose before any new candidate. A new candidate must use fresh independent cases for verification.
