# S20 · Paired Poisson route validation

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `8cf958ca35270e5748817612a54c3a9f40c4b26b0a75d60c65efd0bb8d539d63`.

The first combined check retained a documentation link failure in [failure-01.md](failure-01.md). Only the premature document link changed before this recheck. An isolated mypy invocation on just one test module could not resolve the local source package. The configured repository-wide invocation below checked the source and tests together.

## Preparation

The private directory allocation per execution covers output storage (2.9 MiB observed for the first), separate from transient process memory. No reference data, private client files or network were mounted in the solver namespace. Provider loading precedes the measured query.

```sh
set -e
ruff format tests/test_coordinated_poisson.py
ruff check --fix tests/test_coordinated_poisson.py
python -m mypy
python -m pytest -q -p no:cacheprovider tests/test_coordinated_poisson.py -m ''
set -e
mkdir -m 700 .local/s20-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s20-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
PYTHONPATH=src python -B scripts/poisson_comparison.py --score .local/s20-01/records.json
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
import json
from scientific_solvers import dataset as ds
from scientific_solvers.validation import _verified
from scientific_solvers.splits import proposed_groups
from scripts.poisson_comparison import score,summarize
path=Path('.local/s20-01/records.json')
m=score(path)
report=summarize(path,m)
for name in ['poisson-calibration','stage1-models']:
    report[name+'_sha256']=ds.digest(Path('research/contracts',name+'.json').read_bytes())
report['replay_sha256']=ds.digest(ds.encode([{k:v for k,v in row.items() if k not in ('seconds','stages')} for row in m]))
report['members_sha256']=ds.digest(ds.encode([g['group_id'] for g in proposed_groups('poisson') if g['role']=='validation'][:8]))
report.update(scope='development validation only. First eight Poisson IDs in roster order with four separate interventions.',mesh=32, methods=['classical','neural','corrected','hybrid'],primary='continuous relative L2, degree 12 checked against 8',timing='synchronous CPU query after provider load. First call includes JIT. Single repeat, no speed claim.')
with Path('research/contracts/poisson-routes.json').open('x') as out:
    print(json.dumps(report,indent=2,sort_keys=True),file=out)
PY
```

The second execution used the fresh namespace in the first combined check. Both raw records remain private. The manifest binds the initial run. The same field and trace signature must match on both runs.

## Recheck

```sh
set -eo pipefail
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

Exit 0. Core 173, numerical integration 67 and OS 14 passed. Formatting, lint, mypy, link check, Git whitespace and OS validation passed.

C1. Eight paired validation groups, four rotating methods per group and four extra controlled probes per run. All 32 nominal measurements met 5% on each run. Maximum continuous relative errors were 0.002889563 for both CG routes and 0.017723728 for pure neural and hybrid. Eight hybrid direct accepts, eight unconditional corrections and zero nominal fallbacks. Only development inputs used.

C2. The audit scores detached candidate fields at degree 12 and checks degree 8 within 1e-10. Exclusive stages and residual overhead reconcile to wall time within 1e-12. First median seconds by route were 0.0258015, 0.00169124, 0.0382056 and 0.0381630. The repeated hybrid median was 0.0494831. First-call and run variability preclude speed claims.

C3. A half-scale proposal and a rejected 0.25 jump each took 22 strip subsolves. Failed right-block correction attempted two subsolves before 91 rescue iterations. The one-iteration variant returned FAILED with no field. Both ordered executions agreed on fields, actions, status, iterations and unrounded errors. Replay digest `c9cbdd7f3d4dcfb0c74ae5d66059c83f9938264facf493dc4fb06a77d38cfc2e`. Second record `08e85454a1f1d13689b4a22875af61d081bb136c8c16fd5eb94e5fad27d49cbb`. The transient requirements cover time, calibration unit, commit and rollback, energy and shared flux.
