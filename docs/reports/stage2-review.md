# Stage 2 technical review record

14 December 2026 UTC · Internal self-review · External review open

Review scope covers [the second interim report](interim-2.md), [demonstrator](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/stage2-demo.md), [design](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/research-matrix.md) and [evidence index](../../research/contracts/interim-2.json). The supplied [brief and schedule record](../references/sources.md) and [requirements](../project/requirements.md) govern the technical checks. The status below records work completed locally. No client representative participated.

| Review topic | Technical disposition | Further evidence required |
|---|---|---|
| Three coordinated solvers | P1 strip correction and recovery for Poisson and heat, signed P0 shared flux for transport | Results under the agreed conditions and target platform |
| Reliability | Three immutable calibration populations, trajectories counted once, post-solve checks and intervention records | Precision on independent populations and applicability outside known shifts |
| Interface consistency | Jump and residual tests, heat energy checks, signed transport conservation | Broader geometries or physics would need new specifications |
| Four-way comparison | Twelve primary combinations and four separate mechanism removals executed in development | Frozen repeated comparisons, group uncertainty and lifecycle analysis |
| Failure records | Cancellation, timeout, rejected forecast, lost subsolve and exhausted recovery visible | Independent replay from the agreed deployment environment |
| Reporting | Three numerical tables linked to checks, including negative timing and extrapolation findings | External technical comments, minutes, date and disposition |

## Open items and controls

The [written proposal](../project/test-schedule-v2.md) is unsigned. No recorded bilateral Stage 1 schedule or distinct authorization permits final-label access. Hold the formal freeze and final experiment. Local experiments may proceed with separately seeded development groups. Preserve any subsequent written changes and reconcile their scope before modifying accepted conditions. No unilateral alteration to the targets, benchmark classes, schedule or delivery terms is adopted here.

The current Linux development host exposes less than the proposed 16 GiB. Workloads were CPU-only on one real float64 rank. Local timing evidence cannot qualify a client host or establish a universal speed advantage. The technical scope is low-dimensional smooth manufactured data with a known support boundary. Actual client software, installation authority, agreed replay tolerance, signatories, certificate dates, IP and component review, recipient identity, transfer route and any service cleanup remain open in the [decision register](../project/decision-log.md).

The calibration study has limited risk precision. Four-way short comparisons use two groups per cell. Forced interventions cannot estimate nominal failure rates. Stage 1 already recorded one neural transport validation miss. Stage 2 also saw large pure-operator errors under parameter shifts and extra cost on the numerical safety path. Retain all of these findings in subsequent comparisons. A double rounding in the earlier transport timing guide is corrected in Table 3 of the interim report. No underlying numerical record changed.

Any client findings, departures, material change requests or remediation decisions should be appended as separate dated evidence. No external acceptance, signature, publication or transfer is asserted by this review.
