# T007: Domain-decomposition hybrid methods and transient extension

- Progress: Done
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

Completion: bounded investigation criteria evaluated under delegated mission,
not an independent owner/client acceptance review. Same dirty base as T006.
Task decision: fixed overlapping multiplicative algebraic Schwarz on the native
conforming P1 system, strips x<=.625/x>=.375. Local principal systems use LU;
shared global DOFs impose one trace; weak flux consistency is measured by global
residual, not asserted zero elementwise flux jumps. Stop at 1e-9 residual, 40
sweeps or deadline. No automatic partitioning/learned interface policy.

| Acceptance | Actual evidence |
|---|---|
| Explicit coupling/interface correctness | schwarz.py with documented overlap/trace/residual; native test matches full global solve to <1e-8 |
| Classical/neural comparison | Frozen T008 classical and neural-initial Schwarz, 7 cases/3 repeats; all discrete solves converge, no speedup |
| Bad local predictors/failure propagation | TEST_STUB conservative proposal acceptance, negative proposal rejection, actual frozen NN local-proposal study, failed local LU injection, insufficient sweeps/timeouts and explicit global recovery |
| Bounded transient capabilities | Native heat/global BE agreement, energy decay and failed-step recovery; periodic transport both velocity signs, identical global upwind update, mass and shared-flux checks |

Optional local proposal reuses the global frozen network restricted to each strip,
accepting only strict global residual reduction before classical correction. It
is not a separately trained local operator. In the two validation-only queries,
all four genuine local NN proposals and all four bad proposals were rejected;
classical corrections produced the final solutions. This negative result is
retained; it does not demonstrate useful neural local coupling or acceleration.
The frozen final table is not retrospectively extended with this new diagnostic.

Exact additional evidence commands (new output paths; do not overwrite):

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/local_proposal_study.py --output .local/t007-local-02 > .local/t007-local-02.stdout.txt 2> .local/t007-local-02.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/partition_study.py --output .local/t007-transient-02 > .local/t007-transient-02.stdout.txt 2> .local/t007-transient-02.time.txt)
```

Both exit 0: local 6.41 s / 984124 KiB, transient 2.40 s / 195168 KiB. Raw plans,
attempts, metrics and negative traces remain private. Earlier transient -01 exit 1
is preserved: 32-step accumulated BE mismatch 2.26765e-8 exceeded 1e-8 agreement.
Tightened only transient subsolve residual to 1e-12; elliptic default unchanged.

Heat n=8/16 and 32 steps continuous errors ~3.38–4.18% are coarse coupling
observations, NOT qualified .5%-accuracy labels. No temporal convergence order is
claimed from mixed errors. Transport n=128 errors .01496466 initially/.02803965
at T=.25 for both signs; conservative coupling is separate from these accuracy
limits. Transient routes are classical only: no trained transient neural model,
calibrated transient policy or long-time claim. T004 references remain unchanged.

Source: schwarz.py, transient_partition.py; tests/test_schwarz.py and
tests/test_transient_partition.py. Whole regression 126 core/32 numerical pass,
Ruff/mypy pass. Next: T008 final scientific/reproduction review; all broader
performance and unsupported-capability limits remain visible in the report.
