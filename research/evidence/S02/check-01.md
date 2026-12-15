# S02 · Three-family benchmark checks

14 December 2026 · main `ed9c229` · uncommitted with prior planning and tooling edits. Local scientific-solvers Python 3.14.8, one process, CPU float64 for benchmark checks. The current [three cards](../../../docs/project/benchmark-cards.md) specify the populations and [tests](../../../tests/test_benchmark_design.py) contain the independent calculations.

## Defect reproduction

Before correction `python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_benchmark_design.py -k transport --tb=line` exited 1. Both velocity signs failed the additive harmonic check on all 32 cells, maximum absolute difference 0.24521479732942242. Both period-length controls passed. The previous implementations shared the same scaling error. After correcting both paths the command exited 0 with four passes. A separate initial core run failed on the expected message for a correctly rejected rectangle. The test now checks the coordinate rejection without assuming whether a nonuniform node or an out-of-square point is seen first.

## Checks of the submitted scope

```sh
set -e
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
ruff format --check .
ruff check .
ruff check scripts/t004_reference_solvers.py
python -m mypy
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0 after `tools/ss-os begin S02` returned `c9ab3ba65b29347beb1bf1a51c019e778cb0e99b63a4b1375418545a92774993`. The core suite passed 136 tests in 2.02 s, with 38 deselected. The numerical suite passed 38 in 16.45 s, with 136 deselected. Formatting, lint and strict typing passed. The context check counted 43 documents, 208 links and 32 tasks.

- **C1** · Checked the nondimensional coordinate change on paper. Only the x derivative acquires the inverse length. Integration acquires L. At width 1.5 the two rectangular solvers met the independent sine norm check to relative tolerance 1e-11 and PDE residual bounds. Signed translation matched primitive-based P0 errors to absolute tolerance 1e-12 at all four times. A 5e-13 reference norm leaves the relative assessment unverified and retains an absolute error.
- **C2** · Checked 80 development parameter records per family for uniqueness, single-axis shifts, bounds, role counts, speed signs and conductivity branches. The square-only grid validator rejected a stretched rectangle. The cards flag geometry outside the tested scope. No final groups were released.

No training, production data or client evidence. Regenerate any previously affected third-mode data before using it. Method-specific refinement belongs in S05–S07.
