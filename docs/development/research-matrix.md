# Three-family comparison design

The [proposal](../../research/contracts/matrix-draft.json) records the current interpretation of the [unsigned schedule](../project/test-schedule-v2.md) and the [runtime binding](../../research/contracts/hybrid-policy.json). The official Stage 1 roster stays sealed. The independent development exercises below have separate memberships and intended uses. They carry no client testing authority.

## Independent design

Generate physical inputs before solving via [development.py](../../src/scientific_solvers/development.py). Use seed 20261217, separate namespaces for integration and rehearsal, millionth-precision draws, and the original parameter ranges. Each trajectory, all model requests within it and all repetitions form one group. Exclude the complete Stage 1 allocation including all proposed tests, the earlier development roster and known pilots. Enforce the expected physical identity before offline scoring. Do not select, replace or reorder samples on outcomes.

| Family | In distribution | Parameter change | Data change | Geometry change |
|---|---|---|---|---|
| Poisson | Standard | Equal low and high κ counts | Constant nonzero boundary | Rectangle |
| Heat | Standard | High κ | Shifted ambient and initial state | Rectangle |
| Transport | Both directions | Larger speed magnitudes | Additive third harmonic | Longer period |

Use exactly one shift per group. Balance both transport signs within each population. The integration exercise uses two groups per cell, 24 independent queries in all. The larger rehearsal uses 64, yielding 768 groups. Both differ from the unsigned proposal's Stage 1 test identities. Use 32 P1 intervals per axis, heat with 64 backward Euler steps and transport with 512 P0 cells and checkpoint-aligned CFL ≤ 0.5. Physical parameters, mesh, numerical limits and checkpoints agree within each comparison. [The toolbox guide](toolbox.md) gives input and output contracts.

## Methods and paired perturbations

Measure four primary methods on each group. They are classical, neural, unconditional global numerical correction and full hybrid. The last is named `hybrid` in code. The resulting 48 primary cells cover 3,072 group-method pairs for the full design. The four additional variants below have the same membership and operator weights. Pair each against the original hybrid, never across problem families. All forward computations are deterministic. Training used the previously selected seed and checkpoints. Route rotation balances all eight positions within each family, population and transport sign.

| Variant | Only mechanism changed | Interpretation |
|---|---|---|
| no_partition | Replace the two regions by one global domain | Includes the corresponding monolithic correction and no joining |
| no_gate | Disable direct neural acceptance | Always take the bounded numerical correction |
| no_correction | Bypass the correction after rejection | Proceed directly to the safety solve |
| cold_correction | Remove the neural guess or remainder from correction | Retain prediction, gating and numerical coupling |

The naive operator and corrected global route are separate controls. For transport the global corrected flux still uses the trained forecast. A cold correction removes the neural remainder. Report total attempted cost, continuous error, direct coverage, corrections, recoveries, local solves, exchanges, transport steps and conservation. A mechanism with no invocation on a set cannot establish a benefit there. Report ambiguous and adverse results.

Stress tests reuse the first two ID groups of each family in a separate accounting stream. Exercise unavailable proposals, loss during correction, exhausted restoration, cancellation and timeout. Pair the loss with recovery disabled using `no_fallback`. This yields 36 distinct interventions per exercise. S19–S22 additionally cover finite interface corruption and late failures. A controlled intervention never estimates a nominal failure rate.

## Budgets and evaluation

The S23 short run is a single process per rehearsal attempt, up to 600 s and 512 MiB private outputs. It checks wiring and failure accounting. For the larger development rehearsal, plan 6,144 group-method units with four executions per unit, 24,576 nominal attempts, plus 36 stress probes. Run on a named serial CPU worker with one thread and an isolated source and checkpoint view. Target a fresh process per unit with its first query cold, then three consecutive warm queries. Account separately for process startup, provider construction, whole-query latency, materialization and serialization. A cold query can include native imports and first-time assembly. Disclose cache scope. Use 30 s per query and 2 GiB peak worker RSS as proposed limits. Plan at most 16 serial hours for the main matrix and 16 GiB private output. Measure feasibility first. Document any resource deviation before starting a full development run. The current WSL host exposes about 15.5 GiB and cannot independently establish the proposed host condition.

Persist every attempt with its order and hash. Catch solver failures without making them disappear from the schedule. Never replace a failed group. Retain interrupted outputs, stop on a changed identity or input-access breach and keep an explicit incident record. Any permitted recovery should resume previously unattempted work. Do not tune methods on a comparison. The proposed official run needs separate written conditions, access authority and source, environment and analysis freeze.

Keep references outside the query process. Use [the physical evaluator](../../src/scientific_solvers/physical_metrics.py) on exported warm-1 fields. For P1 use the physical rectangle determinant L and the two physical frequencies. For transport use cell quadrature weights h/2 and the phase ct/L. Include the cross term of the ambient offset with the first sine. Verify closed-form norms and quadrature degrees 8 and 12 within 1e-10 in relative error. Report absolute errors, norms, relative errors by time, weighted ratios and fluctuation errors for ambient cases. Relative measurements at or below the norm floor 1e-12 are absent. Primary error is steady or the largest post-initial value. An error exceeding the unrounded 0.05 ID or 0.10 shifted reference threshold fails. Otherwise missing measurements remain unverified. Only a complete successful output within threshold passes. Retain all scheduled groups in denominators. Describe direct accepts and any recorded ACCEPT separately from reference compliance. Compare cold and warm outputs and statuses, listing every discrepancy.

Use descriptive Wilson 95% intervals per cell, conditional false acceptance and per-query counts with explicit denominators. A zero denominator gives no estimate. Use 2,000 paired group bootstrap draws, seed 20261218, resampling whole groups within sign or balanced conductivity strata where applicable. Compare group-level medians of warm latencies, p95, error and coverage. Timing repetitions, individual mesh nodes and checkpoints do not increase sample size. Keep failure costs and show measurable-pair counts. Report amortization over query counts with explicit one-time charges and break-even only for lower online cost. Separate client-specific eligibility and precision from development results.

## Short integration check

[Results](../../research/contracts/integration-evidence.json) and `research/evidence/S23/check-01.md` preserve the short run. All 12 primary combinations executed. All 24 hybrid fields met the proposed limits. The purely neural route missed one Poisson and two transport cases. For each family, twelve stress attempts yielded four measurable successes and eight unverified failures including timeouts and cancellations. The demonstration table uses twelve scheduled attempts in each such block. These checks cover no official test results.
