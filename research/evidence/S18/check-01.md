# S18 · Bounded recovery checks

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `1acba7c4ac8986f8a3dea974eaab612da95543376ced3017c37537117e92cebc`. The [implementation guide](../../../docs/development/poisson-recovery.md) explains the ID scope and cost trace. No offline labels or test data enter execution. First run exited 0 and the complete trace was retained as [formatted JSON](../../contracts/poisson-recovery.json). Corrected a test lambda typing issue before the full checks.

```sh
set -e
mkdir -m 700 .local/s18-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 180s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_recovery.py" /query.py \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s18-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
```

Repeated in a fresh namespace after binding the source, trusted model and calibration, original trace and tests.

```sh
set -eo pipefail
set -e
mkdir -m 700 .local/s18-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 180s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_recovery.py" /query.py \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s18-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
python -B - <<'PY'
from pathlib import Path
import json
frozen=json.loads(Path("research/contracts/poisson-recovery.json").read_bytes())
again=json.loads(Path(".local/s18-02/records.json").read_bytes())
assert again["native"]==frozen["native"]
for run in (frozen,again):
    for name,status,actions in [
        ("nominal","SUCCESS","PREDICT ACCEPT"),
        ("correction","SUCCESS","PREDICT CORRECT ACCEPT"),
        ("fallback","SUCCESS","PREDICT CORRECT FALLBACK ACCEPT"),
        ("failed","FAILED","PREDICT CORRECT FALLBACK"),
        ("timeout","TIMED_OUT",""),("cancel","CANCELLED","")]:
        r=run["records"][name]
        assert [x["action"] for x in r["trace"]]==actions.split()
        assert r["execution"]==status
        assert r["accepted"]==r["has_field"]==(status=="SUCCESS")
        assert r["reference_validation"]=="UNVERIFIED"
        assert r["runtime_validation"]==("PASS" if r["accepted"] else "UNVERIFIED")
        assert r["elapsed_seconds"]>=sum(x.get("seconds",0) for x in r["trace"])
        for t in r["trace"]:
            if t["action"] in ("CORRECT","FALLBACK"):
                e=t["execution"]
                d=e["details"]
                assert [e["status"],d["iterations"],d["ksp_reason"]]==run["native"][t["action"]+"-"+str(d["max_iterations"])]
print("Both traces and independent solves",again["native"])
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. C1 observed direct acceptance, successful one-shot correction, exhausted correction with successful fallback, both solves exhausted, pre-query timeout and cancellation. The last three had no fields. Every reference status was UNVERIFIED. C2 confirmed success in 91 iterations with reason 2 and injected exhaustion in one with reason -3, independently for correction and fallback in both runs. Query time covered disjoint attempt clocks. Passed 170 core, 58 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Limits include cooperative termination, one controlled validation query, current hardware only and no production recovery rate estimate. Continue with S19.
