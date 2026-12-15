# S17 · Poisson diagnostic audit

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `95e424d25d9a60183b5764ff953693da08bf300f6a9c692bbfb494859cc8b793`. The [report](../../../docs/reports/poisson-diagnostics.md) describes the predeclared rule and limits. Query timing precedes all reference computations. The threshold fit uses designated calibration cases alone. This is the original local preparation command using an exclusive output directory.

```sh
set -e
mkdir -m 700 .local/s17-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_diagnostics.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s17-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py query /out/records.json --model /model.pt
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s python -B scripts/poisson_diagnostics.py assess .local/s17-01/records.json --output .local/s17-01/summary.json
```

Exited 0. Saved a pretty-printed JSON copy of the same offline summary under research/contracts. The tests initially passed with an overly narrow inferred fixture type. Corrected the test annotation to satisfy strict mypy. No scientific inputs changed.

```sh
set -eo pipefail
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 120s python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.poisson_indicators import eligible
from poisson_diagnostics import evaluate
model=ds.decode(Path("research/contracts/stage1-models.json").read_bytes())
path=Path(".local/s17-01/records.json")
expected=ds.decode(Path("research/contracts/poisson-calibration.json").read_bytes())
assert evaluate(path,model,None)==expected
rows=ds.decode(path.read_bytes())["rows"]
for name,method in expected["methods"].items():
    assert sum(eligible(r["diagnostics"][name],method["cutoff"]) for r in rows)==96
    for role in ["calibration","validation"]:
        cell=method[role]
        assert cell["accepted"]==cell["n"] and cell["boundary_failures"]==cell["false_accepts"]==0
        assert cell["diagnostic_seconds"]>0
    print(name,sum(r["diagnostics"][name]["seconds"] for r in rows))
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_diagnostics.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_diagnostics.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. C1 reproduced the thresholds, counts and intervals exactly. All 64 calibration and 32 validation proposals met the target. Each method accepted all of them. Zero false accepts cannot establish sensitivity when no inaccurate case was present. The five-point check took 0.861 s versus 5.384 s for assembly including first use. C2 covered invalid and missing residuals, altered boundary trace, order statistic and roster rejection, and frozen decisions with altered hidden errors. Passed 167 core, 57 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Next exercise recovery with controlled faults.
