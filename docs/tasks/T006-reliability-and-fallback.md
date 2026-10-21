# T006: Calibrated evidence and bounded hybrid control

- Progress: Not started
- Requirement IDs: R06, R07, R10, R12
- Entry: reference and neural baselines; isolated calibration data

## Goal / read set
A verifiable query-time policy for accept/adapt/correct/fallback. Read [hybrid](../context/hybrid-solving.md), [evidence](../context/experiments-and-evidence.md), [ADR-0001](../architecture/decisions/ADR-0001-baseline-decisions.md) and the actual solver interfaces.

## Work
Define residual/constraint/uncertainty/distribution signals with units, normalization, validity and cost. Start with the smallest useful set; do not sum incomparable signals into a magic reliability number. Fit criteria using designated calibration reference errors; freeze threshold/policy version before final testing. Explicitly disclose any mathematical error estimate assumptions.

Implement a small numerical-correction path and full classical fallback with budgets for iterations, time and retries. Policies see query-time evidence only. Check correction/fallback convergence and rerun the available runtime criterion. Allow a direct-classical choice when prediction/diagnosis would be wasteful, recording that path separately from failed-neural fallback.

Test action sequences and terminal outcomes: acceptance, adaptation limit, successful/failed correction, successful/failed fallback, non-finite/missing diagnostics, timeout and cancellation. Cap loops and propagate failures; do not label unknown true error as numerical failure or as certified success.

Record timings and all attempts. Report false acceptance, coverage, correction cost and fallback frequency offline; changing final-test labels must not change runtime actions. Compare against a correction-without-policy baseline for later ablation.

## Acceptance
Calibrated and versioned evidence; guard test forbidding runtime reference access; complete branch/failure coverage; bounded termination; traceable cost/status records. No universal error guarantee or speedup claim without the corresponding evidence.

## Stop
Diagnostics secretly solve the full problem without accounting, reference oracle access, nonterminating action cycles, or insufficient separation of calibration/test data.

## Evidence and handoff
- Base revision / branch / dirty state: not yet recorded
- Changed files: not yet recorded
- Commands, return codes and artifact paths: not yet recorded
- Review findings and disposition: not yet recorded
- Limits/blockers: not yet recorded
- Next safe action: execute only after entry conditions and owner assignment
- Owner completion acceptance: not yet recorded
