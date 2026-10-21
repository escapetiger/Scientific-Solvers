# T007: Domain-decomposition hybrid methods and transient extension

- Progress: Not started
- Requirement IDs: R02, R07, R08, R10, R12
- Entry: global correction/fallback baseline and vetted benchmark/reference paths

## Goal / read set
Investigate the source plan's local classical/neural coupling without mistaking local quality for global validity. Read [architecture](../architecture/overview.md), [hybrid](../context/hybrid-solving.md), [numerical](../context/numerical-methods.md), [evidence](../context/experiments-and-evidence.md) and relevant benchmark specifications.

## Scope and steps
Begin with a fixed small partition of the elliptic pilot. Declare subdomain data, interface values/fluxes, overlap or variational coupling, boundary treatment, field transfer, stopping rule, and local/global failure recovery. Choose Schwarz-style or variational coupling through a documented task decision; do not claim both are implemented.

Separate numerical consistency, iterative convergence, neural approximation and global reliability. A small local residual or disconnected reliability mask does not define a valid decomposition by itself. Compare with a matching all-classical decomposed solve and a global classical reference. Measure interface residuals and total iterations/cost; include bad local predictors and failed subsolves.

Then define bounded heat/transport extensions with explicit time stepping/windows, initial/interface state transfer, accumulation of error, conservation/stability checks, and fallback across time. Classical references remain class-appropriate. No claim of long-time reliability from short-rollout examples.

Only after fixed-partition evidence should automatic partitioning or learned interface policies be proposed. Region adaptation costs belong in end-to-end timings. Baseline method and model versions remain identifiable throughout local reuse.

## Acceptance
Explicit coupling protocol; demonstrable interface correctness on small cases; classical/global comparison; negative tests; failure propagation; bounded iterations/time; evidence for every supported transient capability. Performance and convergence limitations remain visible.

## Stop
Undefined boundary/interface conservation, unreliable global error assessment, excessive coupling overhead, or an empirical method presented as a proven convergence theorem. Report negative findings rather than disguising them with fallback-only success rates.

## Evidence and handoff
- Base revision / branch / dirty state: not yet recorded
- Changed files: not yet recorded
- Commands, return codes and artifact paths: not yet recorded
- Review findings and disposition: not yet recorded
- Limits/blockers: not yet recorded
- Next safe action: execute only after entry conditions and owner assignment
- Owner completion acceptance: not yet recorded
