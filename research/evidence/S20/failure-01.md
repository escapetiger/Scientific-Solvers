# S20 · First combined check

14 December 2026 UTC · pre-check `22b4cc388e5a5958d0386f917272118ee073f2ade174e83551f9490d2d3b44b7` · exit 1.

Replayed in the second private namespace. The two field/action/error signatures agreed at `c9cbdd7f3d4dcfb0c74ae5d66059c83f9938264facf493dc4fb06a77d38cfc2e`. Core 173, numerical integration 67, OS 14 passed. The local link validator found a forward link to the as-yet unwritten S20 evidence in `docs/development/hybrid-routes.md`. The two trailing commands were NOT RUN. Replace that link with a literal path, keep both private runs and repeat the entire record audit and test suite.

```sh
set -e
mkdir -m 700 .local/s20-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s20-02" /out \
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
for i in [1,2]:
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
