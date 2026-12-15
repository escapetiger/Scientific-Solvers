# S19 · Two-strip execution evidence

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `04860c87f276ace16ee44bee211f68b6eb6877b498ae0291b2a251f8200d9f65`. The [report](../../../docs/reports/poisson-strips.md) describes the scope. The first preparation used the following isolation command with destination s19-01. Execution returned 0, but its intended fault was invalid. A center-point lookup raised ValueError due to native mesh roundoff. The first focused test run failed both coordinate checks. Replaced the lookup with a grid index, verified the realized jump and reran the tests successfully. Preserve the earlier directory separately.

```sh
python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_strip_exchange.py
set -e
mkdir -m 700 .local/s19-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_strips.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s19-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
python -B - <<'PY'
from pathlib import Path
import json,hashlib
raw=Path(".local/s19-02/records.json").read_bytes()
result=json.loads(raw)
cases=result["records"]
report={"model_sha256":result["model_sha256"],"sha256":hashlib.sha256(raw).hexdigest(),
"scope":"First three validation queries. Each cell has three runs.","max_difference":max(r["max_difference"] for r in cases),
"cases":sorted({r["case"] for r in cases}),"runs":[]}
for method in ("classical","neural","corrupt"):
 for layers in (1,2,4):
    for eps in (1e-8,1e-12):
        rows=[r for r in cases if (r["method"],r["layers"],r["tolerance"])==(method,layers,eps)]
        report["runs"].append({"method":method,"layers":layers,"tolerance":eps,
            "sweeps":[r["iterations"] for r in rows],
            "rejected_pairs":sum(r["restarted_from_classical"] for r in rows),
            "classical_subsolves":sum(sum(r["local_solves"]) for r in rows),
            "full_fallbacks":sum(r["fallback"] is not None for r in rows),
            "worst_update":max(r["last_exchange"] for r in rows),
            "max_initial_jump":max((r["pair"]["jump"] for r in rows if r["pair"]),default=None),
            "max_final_residual":max(r["final_relative_residual"] for r in rows),
            "seconds":sum(r["seconds"] for r in rows)})
with Path("research/contracts/poisson-strips.json").open("x") as f:
    json.dump(report,f,indent=2,allow_nan=False)
    f.write("\n")
PY
```

All corrected preparatory commands exited 0. After the pre-check, repeated with a fresh process, directory and PETSc objects.

```sh
set -eo pipefail
set -e
mkdir -m 700 .local/s19-03
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 300s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/poisson_strips.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /model.pt --bind "$PWD/.local/s19-03" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py --output /out/records.json --model /model.pt
python -B - <<'PY'
from pathlib import Path
import math,hashlib,json
contract=json.loads(Path("research/contracts/poisson-strips.json").read_bytes())
original=Path(".local/s19-02/records.json").read_bytes()
assert hashlib.sha256(original).hexdigest()==contract["sha256"]
for raw in (original,Path(".local/s19-03/records.json").read_bytes()):
 run=json.loads(raw)
 assert run["model_sha256"]==contract["model_sha256"]
 rows=run["records"]
 assert len(rows)==len({(r["case"],r["method"],r["layers"],r["tolerance"]) for r in rows})==54
 for c in contract["runs"]:
    group=[r for r in rows if all(r[k]==c[k] for k in ("method","layers","tolerance"))]
    assert [r["iterations"] for r in group]==c["sweeps"]
    assert sum(r["restarted_from_classical"] for r in group)==c["rejected_pairs"]==(3 if c["method"]=="corrupt" else 0)
 for r in rows:
    assert r["fallback"] is None and r["schwarz_status"]=="SUCCESS"
    assert r["max_difference"]<1e-8 and r["last_exchange"]<=r["tolerance"]
    assert r["weak_overlap"]<=1e-9 and r["final_relative_residual"]<=1e-9
    assert r["attempts"]==r["local_solves"]==[r["iterations"]]*2
    assert r["shared_nodes"]==33*(2*r["layers"]+1)
    if r["pair"]:
        assert all(s["valid"] for s in r["pair"]["strips"])
        assert abs(r["pair"]["jump"]-(0.25 if r["method"]=="corrupt" else 0))<=1e-12
 print("54 matched, maximum difference",max(r["max_difference"] for r in rows))
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All exited 0. C1 matched the six settings on all three paired queries. C2 confirmed the largest nodal difference of 7.081e-10 or less and identical iteration counts on replay. C3 measured 18 corrupt pairs rejected, 18 restarts, 758 local solves after rejection and no global fallback. The unmodified predictions reduced local solves to 588 from 758 but increased elapsed cost. The monolithic comparison measures algebraic agreement only. Passed 170 core, 60 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Next integrate the S18 control path with this exchange.
