# S13 · Validation comparison audit

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `2792bed4b2830f263e3ce5db40960909e7ea3ebd6fa25f9172f21e443761e155`. The [report](../../../docs/reports/stage1-comparison.md) and [per-case ledger](../../contracts/validation-results.json) cover only the validation populations. No final evaluation or fitted threshold.

## Preparatory execution

An isolated Poisson smoke check first exited 1 when the environment was remapped. PETSc expected its original prefix. A repeat with the existing prefix and selected read-only topology directories succeeded. No environment changes. The worker now uses those mount locations.

```sh
PYTHONPATH=src /usr/bin/time -v timeout 600s python -B scripts/stage1_compare.py execute .local/s13-01
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python -B scripts/stage1_compare.py score .local/s13-01
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
import json
from scientific_solvers import dataset as ds
root=Path(".local/s13-01")
raw=(root/"scores.json").read_bytes()
scores=ds.decode(raw)
record={"scope":"Stage 1 ID validation only, one pair per group, no final labels","threshold":0.05,
        "score_sha256":ds.digest(raw),"job_sha256":ds.digest((root/"job.json").read_bytes()),
        "execution":scores["execution"],"models":scores["models"],"families":{}}
for f,d in scores["families"].items():
    result={"summary":d["summary"],"load_seconds":d["load_seconds"],
            "pairs":[{k:r[k] for k in ("case","route","execution","position","validation","relative_error","wall_seconds")} for r in d["pairs"]]}
    if "forced" in d:
        result["forced"]=d["forced"]
    record["families"][f]=result
with Path("research/contracts/validation-results.json").open("x") as stream:
    json.dump(record,stream,indent=2,allow_nan=False)
    stream.write("\n")
PY
```

All three commands exited 0. External wall for execution was 12.05 s including launcher. The private directory before scoring was about 16 MiB. Whole-worker peak memory was not measured.

## Subject verification

```sh
set -eo pipefail
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python -B - <<'PY'
import json,shutil,tempfile,subprocess,sys
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups
root=Path(".local/s13-01")
manifest=ds.decode(Path("research/contracts/validation-results.json").read_bytes())
original=(root/"scores.json").read_bytes()
assert ds.digest(original)==manifest["score_sha256"]
assert ds.digest((root/"job.json").read_bytes())==manifest["job_sha256"]
scores=ds.decode(original)
assert manifest["models"]==scores["models"]
for f,group in scores["families"].items():
    expected={g["group_id"] for g in proposed_groups(f) if g["role"]=="validation"}
    reviewed=manifest["families"][f]
    assert group["summary"]==reviewed["summary"]
    assert group["load_seconds"]==reviewed["load_seconds"]
    for result,brief in zip(group["pairs"],reviewed["pairs"],strict=True):
        assert all(result[k]==v for k,v in brief.items())
        assert result["execution"]=="SUCCESS" and result["wall_seconds"]>0
        assert result["metrics"]["quadrature_difference"]<1e-10
        errors=result["metrics"]["relative"]
        assert result["relative_error"]==max(errors[1:] if f!="poisson" else errors)
    for route in ("classical","neural"):
        records=[r for r in group["pairs"] if r["route"]==route]
        assert len(records)==32 and {r["case"] for r in records}==expected
        assert sum(r["position"]==0 for r in records)==16
        assert sum(r["relative_error"]<=0.05 for r in records)==(31 if f=="transport" and route=="neural" else 32)
    raw=ds.decode((root/"outputs"/(f+".json")).read_bytes())
    assert all(r["trial"]["relative_error"] is None and r["trial"]["validation"]=="UNVERIFIED" for r in raw["records"])
    if f=="poisson":
        forced=group["forced"]
        assert reviewed["forced"]==forced and forced["forced"] and forced["action"]=="CORRECT"
        assert forced["execution"]["status"]=="SUCCESS" and forced["execution"]["details"]["iterations"]<=256
        assert forced["before"]["relative_residual"]>forced["after"]["relative_residual"]
        assert forced["corrected"]["primary"]>forced["proposal"]["primary"]
with tempfile.TemporaryDirectory() as tmp:
    replay=Path(tmp)/"s13"
    shutil.copytree(root,replay,ignore=shutil.ignore_patterns("scores.json"))
    cmd=[sys.executable,"-B","scripts/stage1_compare.py","score",str(replay)]
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
    assert (replay/"scores.json").read_bytes()==original
    (replay/"outputs/heat.json").write_bytes(b"{}")
    failed=subprocess.run(cmd,capture_output=True)
    assert failed.returncode!=0 and b"altered execution record" in failed.stderr
print("192 attempts, forced refusal separate, offline replay exact, tamper denied")
PY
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

All commands exited 0. C1 matched the 96 validation groups by digest, both routes per group, equal first positions and positive wall time. The sole accuracy failure was neural transport at 9.201%. C2 kept the forced Poisson intervention outside the six cells. It converged in 91 iterations but increased the continuous error. Descriptive 95% Wilson intervals cover 31/32 and 32/32 outcomes. C3 verified every nominal record was unscored at worker exit, no mounted references, byte-identical fresh offline scoring and rejection of an altered execution record. Passed 158 core, 57 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Next document the proposed test statistic and demonstrate the three local interfaces.
