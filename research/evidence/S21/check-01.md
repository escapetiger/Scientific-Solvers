# S21 · Time-aware heat

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `3c0a455bd2cae13c6b043b80a2f25343b2fa7462adb2e40d9ee61eac95be1b00`.

## Preparation

The package-wide mypy invocation initially found a callback typing issue, PETSc communicator stub mismatches and an untyped exchange list. These were fixed before generation. A preliminary real-PETSc step on 1,089 nodes and the following single-case exercise established the two work paths. The actual calibration followed in a separate process. No test cases were used for threshold selection.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds, _spectral_torch as op
from scientific_solvers.trajectory import TrajectoryGate
from scientific_solvers.coordinated_heat import probe_heat,solve_heat
p=dict(A=1.,beta=.1,L=1.,kappa=.03,b=0.)
b=ds.decode(Path('research/contracts/stage1-models.json').read_bytes())
model,_=op.load_model(Path('.local/s11-heat-01/selected.pt'),b['trials']['heat']['model_sha256'],'heat',b['dataset_sha256'])
def pred(j,xy,t):
    return op.predict('heat',model,p,op._tensor(xy),list(t)).numpy().copy(order='C')
for method in ['probe','classical','neural','hybrid','no_gate','corrected']:
    f,r=probe_heat(p,pred) if method=='probe' else solve_heat(p,method,predict=pred,gate=TrajectoryGate('heat',0.04))
    a=r['details']
    print(method,r["status"],r["message"],a["actions"],a['evidence'].get('score'),r['elapsed_seconds'])
    if f is None: print(a['evidence'].get('attempts',[-1])[-1])
    ds.encode(r)
PY
set -e
mkdir -m 700 .local/s21-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/heat_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /model.pt --bind "$PWD/.local/s21-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py probe /model.pt /out/probe.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/heat_comparison.py fit .local/s21-01/probe.json research/contracts/heat-calibration.json
set -e
test -d .local/s21-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/heat_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /model.pt --bind "$PWD/.local/s21-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py validate /model.pt /out/validate.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/heat_comparison.py report .local/s21-01/validate.json research/contracts/heat-routes.json
set -e
ruff format tests/test_trajectory.py tests/test_coordinated_heat.py
ruff check --fix tests/test_trajectory.py tests/test_coordinated_heat.py
python -m mypy
python -m pytest -q -p no:cacheprovider -m '' tests/test_trajectory.py tests/test_coordinated_heat.py
```

## Pre-bound repeat and verification

```sh
set -e
mkdir -m 700 .local/s21-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/heat_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /model.pt --bind "$PWD/.local/s21-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py probe /model.pt /out/probe.json
set -e
test -d .local/s21-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/heat_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /model.pt --bind "$PWD/.local/s21-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py validate /model.pt /out/validate.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scripts.heat_comparison import fit,summarize
c=Path("research/contracts")
cal=ds.decode((c/"heat-calibration.json").read_bytes())
routes=ds.decode((c/"heat-routes.json").read_bytes())
for idx in (1,2):
    root=Path(f".local/s21-{idx:02}")
    x=fit(root/"probe.json")
    y=summarize(root/"validate.json")
    for k in x:
        if k not in ("query_seconds","offline_seconds") and (k!="record_sha256" or idx==1):
            assert x[k]==cal[k],k
    assert y["signature_sha256"]==routes["signature_sha256"]
    assert x["accepted"]==64 and x["false_accepts"]==0
    assert all(v["pass_005"]==8 and v["groups"]==8 for v in y["nominal"].values())
    assert max(y["nominal"]["no_gate"]["nodal_max_vs_global"])<1e-9
    assert y["faults"]["exhausted"]["committed"]==32
    assert y["largest_balance"]<=1e-10
    if idx==1: assert y==routes
    print(idx,x["record_sha256"],y["record_sha256"],y["signature_sha256"],y["nominal"]["hybrid"])
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

Exit 0. The independent namespace had probe SHA-256 `4b5536bd3c7e953ed251f1ec066830e556b9297ad2c4c670af0196ce24dc4a8d` and validation `bf0fde0dca665ac7dc1a5bb5bca6da48283d0e5d20f3562cbf6520c0974ccfcb`. Both runs agreed on the complete error, field and step signature `c8bc134f63af4ff38cb515853081223399bbce9150da1889ad9a2ea5c485c279`. Core 176, numerical integration 72, OS 14 passed. Ruff, mypy, local links, whitespace and ledger passed.

C1. Eight paired validation trajectories for classical, neural, corrected, hybrid and direct acceptance disabled. P1 continuous comparison at all four times, quadrature 12 checked against 8. Full strip integration and global CG differed by at most 7.35e-12 at observation nodes. Maximum hybrid differences by time were 0, 0.0002411, 0.0002550 and 0.0004077. Worst post-initial hybrid relative error 0.0022241. Initial run median query times 27.43, 2.59, 30.01, 24.43 and 44.31 ms respectively. Repeated hybrid median 27.17 ms. Finite small validation exercise only.

C2. On 64 distinct calibration trajectories, rank 62 yielded 0.0481000119441168, with 64 accepted and no apparent calibration misses. Every committed numerical or projected step met boundary, energy nonincrease and balance checks. Largest absolute balance defect 1.111e-13 or less. Separate half-scale and 0.25 jump interventions provoked rejection at step 33. A right-block loss after a left update forced the same step from trusted step 32, converging with 11 CG iterations. The one-iteration fallback yielded reason −3, no complete field and a retained three-checkpoint prefix. Tests also compare three individual physical shifts. No population guarantees or final-label reads. Next exercise signed periodic flux.
