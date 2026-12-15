# S03 · Interchange and offline isolation

14 December 2026 · main ed9c229, dirty worktree with previous edits · scientific-solvers Python 3.14.8. Begin digest `b5934e7ed0beb3af4fbcee652de5868e27f546020bddb77337f158755ef794e6`. The [boundaries](../../../docs/architecture/solver-boundaries.md) and [fixture](../../../tests/test_deeponet_torch.py) are the only deliverables.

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

All commands returned 0. Core passed 136 in 5.91 s with 39 deselected. Numerical passed 39 in 25.06 s with 136 deselected. No skips. Lint, formatting, strict typing and local context passed (44 documents and 218 links).

- C1 · Serial P1 grid with 16 cells per axis. The classical and seeded CPU float64 DeepONet producers independently returned valid fields on identical geometry. Both gave SUCCESS paired with UNVERIFIED for missing reference. Exports remained byte-identical after native cleanup and model modification. Existing tests exercised fresh imports without site packages, rejected malformed fields, cancellation, timeout, invalid dtype and manifest consistency.
- C2 · A synthetic runtime threshold of 1e-9 and seed 20261021 yielded PREDICT, CORRECT, ACCEPT twice. Dataset label access was denied by the fixture. The offline-only amplitude change from 1 to 3 reversed the measured validation outcome without changing actions. These are development labels and an untrained network. There is no calibration or accuracy claim.

Continue with runtime inventory and missing-backend validation.
