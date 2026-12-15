# S12 · Paired development runner

14 December 2026 · main ed9c229 with local changes · scientific-solvers Python 3.14.8 · pre-check `9c21b018f1474bbd8a2b50c8ae91a7c8cb8fd3cfddc44dd0a2fc48e1cd91ec9d`. The [measurement procedure](../../../docs/development/paired-comparisons.md) applies to synthetic and development workloads. No timing claims follow from these simulated delays.

```sh
set -e
python -m pytest -q -p no:cacheprovider
ruff format --check .
ruff check .
python -m mypy
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands returned 0. Core passed 146 tests in 1.84 s with 43 numerical cases deselected. Formatting, lint, strict typing, context links, tracked whitespace and OS validation passed.

- C1 · Two cases, two routes, two repetitions, eight observations. The mock asynchronous route requires a flush at stage and provider exit. Two timeout attempts retain their retry costs. Offline scoring adds 1000 simulated seconds but contributes zero query cost. The unmeasured peak remains absent. Overlap and cancellation yield distinct unsuccessful records. Nested timers cannot produce a positive result.
- C2 · Four classical queries cost 24 simulated seconds, plus 7 tuning seconds once for 31. Four neural queries cost 18, including two timeouts. The neural error of 0.5 fails the 0.05 tolerance. The runner preserved successful but unverified outcomes too. Duplicate attempts, dropped rows, a dropped complete pair and missing tuning time all failed summary construction.

A real workload still needs model and hardware identities, a declared cache policy and scoped allocator probes.
