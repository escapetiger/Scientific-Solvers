# S03 · Recheck after the S04 import test change

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · begin digest `e28d699db55c1919f04640ac7b7f890a51f65670aff8422aa4d70e816c00c00c`. The isolated import fixture changed in S04, withdrawing the earlier S03 result. Kept the entire original scope, including the updated test as an input.

```sh
set -e
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
ruff format --check .
ruff check .
python -m mypy
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. Core passed 137 cases in 2.10 s with 39 deselected. Numerical passed 39 in 13.08 s with 137 deselected. Local documentation, types, lint, formatting, whitespace and journal checks passed.

- C1 · Both subprocess cases and the original ownership, dtype, candidate validity, cancellation and offline assessment tests passed. The added negative test preserves the distinction between an unavailable optional method and core functionality.
- C2 · The shared Poisson query repeated its two identical PREDICT, CORRECT, ACCEPT traces with conflicting offline scores. No production labels were accessed. The limits of the [initial evidence](check-01.md) still apply.

Next verify the new subject and recheck queue eligibility.
