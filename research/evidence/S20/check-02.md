# S20 · Combined command rerun

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `8cf958ca35270e5748817612a54c3a9f40c4b26b0a75d60c65efd0bb8d539d63`.

Repeated the originally failed combined check after the link repair, using a fresh third private path for exclusive writes. Added that run to the same audit. Prior findings and first pair in [check-01](check-01.md). The OS required the original command pair to be resolved in addition to the standalone audit.

```sh
set -e
mkdir -m 700 .local/s20-03
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s20-03" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scripts.poisson_comparison import score,summarize
c=Path("research/contracts")
manifest=ds.decode((c/'poisson-routes.json').read_bytes())
for name in ['poisson-calibration','stage1-models']:
    assert manifest[name+'_sha256']==ds.digest((c/(name+'.json')).read_bytes())
for i in [1,2,3]:
    path=Path(f'.local/s20-{i:02}/records.json')
    r=ds.decode(path.read_bytes())
    assert r['model_sha256']==ds.decode((c/'stage1-models.json').read_bytes())['trials']['poisson']['model_sha256']
    assert r['calibration_sha256']==manifest['poisson-calibration_sha256']
    m=score(path)
    assert ds.digest(ds.encode([{k:v for k,v in row.items() if k not in ('seconds','stages')} for row in m]))==manifest['replay_sha256']
    summary=summarize(path,m)
    if i==1:
        assert all(summary[k]==manifest[k] for k in summary)
    assert len(m)==36 and summary['nominal']['corrected']['corrected']==8
    for route,facts in summary['nominal'].items():
        assert facts['pass_005']==8 and facts['queries']==8
    print(i,summary["record_sha256"],manifest["replay_sha256"],summary['nominal']['hybrid'])
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

Exit 0. C1–C3. Third record `e20ea0c1ede99af4ae5ab0fa2a558da8ee72e7905aafd18da0fd7fedfee16a64` matches the first two signatures on all 32 paired nominal and four injected outcomes. All hybrid direct accepts met the continuous 5% ID threshold. The one-iteration fallback failed as required. Third median hybrid cost 47.54 ms. Core 173, numerical integration 67, OS 14 passed. Formatting, lint, types, links, Git whitespace and ledger passed. This remains development-only evidence. Next verify heat trajectories.
