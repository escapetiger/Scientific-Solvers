# S24 · Second interim report and technical review

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `5e71907995deba2a8ffc6c687d52026bd910f5410b1e999c7c7d0d6ccffd1675`.

Preparation below used a dedicated network-isolated worker with the operator files, package and binding manifests. The first demonstration preceded the additional offline table and replay checks. The unmodified query path was rerun on the submitted source. Comparing original seconds directly found a double rounding of the transport corrected median in the older route guide. Table 3 explicitly corrects it to 18.11 ms and now checks every timing cell.

```sh
set -e
mkdir -m 700 .local/s24-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 600s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/stage2_review.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/research/contracts/hybrid-policy.json" /research/contracts/hybrid-policy.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /models/poisson.pt \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /models/heat.pt \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /models/transport.pt \
 --bind "$PWD/.local/s24-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py demo /out/demo.json --models /models
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/stage2_review.py index .local/s24-01/demo.json
```

## Verification

```sh
set -e
mkdir -m 700 .local/stage2-local-demo
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 600s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/stage2_review.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/research/contracts/hybrid-policy.json" /research/contracts/hybrid-policy.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /models/poisson.pt \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /models/heat.pt \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /models/transport.pt \
 --bind "$PWD/.local/stage2-local-demo" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py demo /out/demo.json --models /models
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/stage2_review.py replay .local/stage2-local-demo/demo.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/stage2_review.py check .local/s24-01/demo.json --replay .local/stage2-local-demo/demo.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from scripts.compare_routes import assess
from pathlib import Path
from scientific_solvers import dataset as ds
assert assess(Path('.local/s23-01/records.json'))==ds.decode(Path('research/contracts/integration-evidence.json').read_bytes())
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

Exit 0. First demo `f88846e02461d34b22b1ab19f7dbbd20d98241f48569c370ca8b448c1a2ef239`, second `76e25e9d7cf47630e0031523ee2a7cc8ed10b77631d29c860abacbec58115f91`, matching field, action, error and status digest `1da8598c65c3def23c3752800300cc308dba317778eeb1bc827408818507e459`. Verified 46 report inputs plus earlier Stage 1 index members. All three report tables checked against their manifests. Rebuilt S23 assessment from 228 observations. Core 183, numerical integration 84 and OS 14 passed. Ruff, mypy, local links, Git whitespace and ledger passed.

C1. Six disjoint development inputs, two per family. For each, the nominal path, rejected prediction with correction and successful fallback returned measured passing fields. Exhausing both safety paths returned a failed execution, no accepted field and unknown reference error. Total 18 measured and 6 failed of 24. No injected probe frequency is a nominal reliability statistic.

C2. Compared both interim reports, decision register, Stage 1 unsigned conditions and the review evidence against R06–08, R11 and R12. Documented adverse extrapolation, extra costs, calibration and sample limits, shared CPU host limitations, unconfirmed reproduction and delivery conditions. This constitutes internal technical review only. No signed conditions, final-label permission, client witness, transfer or external acceptance. Proceed to S25 authorization check and keep any full development rehearsal on its independent allocation.
