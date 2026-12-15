# S22 · Conservative transport

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `0f13c33dad042f8941aa190b0197bc56acac42cebc25b6dbe060497868f8f821`.

## Preparation

Typed array ownership and an optional forecast branch were clarified after an initial type check. The signed smoke exercise used a non-calibrated cutoff to exercise provider wiring. Only the subsequent 64 independent trajectories entered the calibration.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds, _spectral_torch as op
from scientific_solvers._transport_torch import transport_provider
from scientific_solvers.trajectory import TrajectoryGate
from scientific_solvers.coordinated_transport import probe_transport,solve_transport
b=ds.decode(Path('research/contracts/stage1-models.json').read_bytes())
model,_=op.load_model(Path('.local/s11-transport-01/selected.pt'),b['trials']['transport']['model_sha256'],'transport',b['dataset_sha256'])
for c in (-1.25,1.25):
    p=dict(A=1.,beta=.1,L=1.,c=c,phase=.125,gamma=0.)
    pred=transport_provider(model,p)
    for method in ['probe','classical','neural','hybrid','no_gate','corrected']:
        f,r=probe_transport(p,pred) if method=='probe' else solve_transport(p,method,predict=pred,gate=TrajectoryGate('transport',0.05))
        a=r['details']['evidence']
        print(c,method,r["status"],'score',a.get('score'),'mass',a.get('max_mass_drift'),'weight',a.get('mean_proposal_weight'),r['elapsed_seconds'])
        assert f is not None,r['message']
        ds.encode(r)
PY
set -e
ruff format scripts/transport_comparison.py
ruff check --fix scripts/transport_comparison.py
set -e
mkdir -m 700 .local/s22-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/transport_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /model.pt --bind "$PWD/.local/s22-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py probe /model.pt /out/probe.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/transport_comparison.py fit .local/s22-01/probe.json research/contracts/transport-calibration.json
set -e
test -d .local/s22-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/transport_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /model.pt --bind "$PWD/.local/s22-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py validate /model.pt /out/validate.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/transport_comparison.py report .local/s22-01/validate.json research/contracts/transport-routes.json
set -e
ruff format tests/test_coordinated_transport.py
ruff check --fix tests/test_coordinated_transport.py
python -m mypy
python -m pytest -q -p no:cacheprovider -m '' tests/test_coordinated_transport.py tests/test_transport.py
```

## Independent execution and verification

```sh
set -e
mkdir -m 700 .local/s22-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/transport_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /model.pt --bind "$PWD/.local/s22-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py probe /model.pt /out/probe.json
set -e
test -d .local/s22-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/transport_comparison.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /model.pt --bind "$PWD/.local/s22-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py validate /model.pt /out/validate.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scripts.transport_comparison import fit,summarize
c=Path("research/contracts")
cal=ds.decode((c/"transport-calibration.json").read_bytes())
routes=ds.decode((c/"transport-routes.json").read_bytes())
for idx in (1,2):
    root=Path(f".local/s22-{idx:02}")
    x=fit(root/"probe.json")
    y=summarize(root/"validate.json")
    for k in x:
        if k not in ("query_seconds","offline_seconds") and (k!="record_sha256" or idx==1):
            assert x[k]==cal[k],k
    assert y["signature_sha256"]==routes["signature_sha256"]
    assert x["accepted"]==63 and x["false_accepts"]==0 and x["count"]==64
    for v in y["nominal"].values():
        assert v["positive"]["groups"]==4 and v["negative"]["groups"]==4
        assert v["all"]["pass_005"]==8 and v["all"]["groups"]==8
    for sign,step in [("positive",113),("negative",71)]:
        assert y["faults"][sign+"_exhausted"]["committed"]==step-1
        assert y["faults"][sign+"_recover"]["at"]==step
    if idx==1: assert y==routes
    print(idx,x["record_sha256"],y["record_sha256"],y["signature_sha256"],y["nominal"]["hybrid"]["all"])
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

Exit 0. Core 177, numerical integration 77 and OS 14 passed. Ruff, mypy, documentation, Git whitespace and ledger passed. Second probe `21c8952607d6638339031aa17532e3dbc72f9636c8207d6725e7e19173ed77f7` and validation `1f15e065cb30e888202eb871dcc90120d7293f23c34a904b61ed99082c22c6d6`. Both validations matched signature `50a01f8b09fbe38b80e97e12c114065854c4e6370ed175ebc42efabd237a74f9`.

C1. Both velocity signs, four validation groups per sign, six routes and four separate interventions per sign. The independent calibration retained 63 of 64 at 0.05, with zero measured calibration false accepts. No label store in the solver namespace. All paired observation fields were measured in physical P0 space at 8 and 12 quadrature points per cell. All nominal hybrid fields met 5%, worst error 0.012981 for positive speeds and 0.004974 for negative. Corresponding single-region computation returned the same fields. Maximum mass drift 1.67e-16 or less, integrated cell imbalance at most 3.61e-16, block imbalance at most 3.91e-18 and maximum CFL below 0.500. Larger time steps and incompatible grids rejected. Median hybrid cost 18.29 then 15.76 ms against 7.48 ms first-run classical. On this set unconditional correction had smaller worst error than hybrid.

At step 71/140 or 113/224 an injected 0.25 halo corruption gave the expected absolute flux mismatch |c|/8. Seam and interior cases recovered. Correction corruption triggered a pure upwind retry on the same step. A second corruption in fallback retained exactly the trusted prefix at 70 or 112, no final field. No shock, nonperiodic or long-time claim. Next integrate the family-specific routes and verify offline measurement isolation.
