# T006: Calibrated evidence and bounded hybrid control

- Progress: Done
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

Completion: bounded engineering acceptance evaluated under the owner's autonomous
mission; independent/final owner review is not claimed. Base main
ba39981a7b1670abb5b742af7b6b07194c3e9286, existing dirty T005 work preserved.

| Acceptance criterion | Actual evidence |
|---|---|
| Calibrated/versioned evidence | Four separate ID calibration groups, fixed selected-model hash, n=32 residual/boundary protocol and threshold .19288785416378873; criterion.json and selection freeze in .local/t006-autonomous-03 |
| Reference guard | tests/test_hybrid_numerical.py patches label reader/reference evaluator to raise during native runtime; core test perturbs mock hidden label and checks unchanged action sequence |
| Branch/failure coverage | tests/test_hybrid.py accept/adapt/correct/fallback/direct-classical, failed providers/candidates/costs, missing/nonfinite diagnostics, cancelled provider and cooperative timeout; native tests force one-iteration CG failure and successful fallback |
| Bounded termination | <=3 adaptations/corrections, one fallback, per-provider iteration limits; cooperative query deadline plus external 60 s process caps |
| Traceable cost/status | Native assembly separately measured, each action/provider/diagnostic timed, reference validation remains UNVERIFIED at runtime; example outcome.json and frozen comparison raw traces |

New source: hybrid.py, poisson_runtime.py; opt-in numerical correction and full
fallback reuse native FEniCSx, not hand-coded FEM. Native index-map ownership was
fixed after an initial exit-59 PETSc crash; a GC/lifetime regression passes.
Core/non-finite/status tests and actual native tests pass. No continuous error
bound is inferred from algebraic residuals.

Three failed calibration commands are retained: -01 cap mismatch (included four
validation rows), -02 expanded catalog rows rather than bare plan, -03 completed
calibration but final JSON rejected tuples. All exit 1. No schema/threshold was
weakened; first two fail before generation. -03's data/criterion are complete.
Recovery uses that frozen criterion/data and reruns only lost outcome measurements,
not labels or fitting. Exact commands:

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/autonomous_pipeline.py calibrate --output .local/t006-autonomous-03 > .local/t006-autonomous-03.stdout.txt 2> .local/t006-autonomous-03.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/autonomous_pipeline.py recover-calibration --output .local/t006-autonomous-03 > .local/t006-autonomous-03.recovery.stdout.txt 2> .local/t006-autonomous-03.recovery.time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion .local/t006-autonomous-03/criterion.json --output .local/t006-example-01
```

First command exit 1 after calibration publication, 8.31 s / 988904 KiB; recovery
exit 0, 6.41 s / 982960 KiB; example exit 0, SUCCESS/PASS/UNVERIFIED. Existing paths
must not be reused. Four new qualified calibration labels and original eight
train labels reused, original normalization preserved. Empirical false accepts 0,
coverage 50%; recovered actions two direct accepts/two successful corrections.
Corrected calibration errors .00294788 and .00298901; accepted prediction errors
.02736772 and .03771515. Four samples give no population-risk guarantee.

Frozen final comparison (T008): 7 independent groups, zero observed false accepts,
2/7 corrections, zero nominal fallbacks or unnecessary corrections/fallbacks.
Real failed-subsolve/fallback paths are in tests, not erased by nominal success.
No universal bound, native adaptive-mesh algorithm or speedup is claimed.
Final regression: 126 core/32 numerical pass, Ruff/mypy pass (33 files).
Next: final owner review and clean-reconstruction gates in T008. No source policy
or model retuning after final labels; accepted ADRs/environment preserved.
