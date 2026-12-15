# S15 · Demonstration checks

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `3578a2f5224ab5dcd72175c98013f8363166745ced5231737b667cb6b49d8e29`. The [guide](../../../docs/development/stage1-demo.md) uses the source checkout. Each invocation starts a new process.

```sh
set -e
for family in poisson heat transport; do
    PYTHONPATH=src python -B examples/stage1.py "$family" train-field
    PYTHONPATH=src OMP_NUM_THREADS=1 python -B examples/stage1.py "$family" infer
done
if message=$(PYTHONPATH=src python -B examples/stage1.py heat bad-time 2>&1); then
    exit 1
else
    test "$?" -eq 2
    printf '%s\n' "$message" | grep -F 'Expected increasing physical times'
fi
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

The overall command exited 0. C1 read one verified training field each with dimensions 1 by 4225, 4 by 1089 and 4 by 512. Reversed heat times exited 2 with the expected increasing physical times message. All six positive examples exited 0. C2 reproduced the three saved predictions with zero maximum absolute drift at absolute tolerance 1e-12. This is inference reproducibility only. The demonstrations use the current Linux host and private artifacts. A new install, alternate device and witnessed replay are NOT RUN. The environment and exception links are present. Passed 158 core, 57 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Next collate the report and external review status.
