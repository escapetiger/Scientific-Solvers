# S11 · Three learned spectral baselines

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `85f9329e18db5d3fa0b28b4ad40f1f32df552da92e1b164492eaffe52d7d8b2a`. The [trial plan](../../../docs/development/stage1-models.md) applies [S09](../../../docs/project/sampling-plan.md) with the model and criterion recorded in event 67 before training. The [manifest](../../contracts/stage1-models.json) lists source and artifact hashes. Local CPU, float64, one intra-op thread, no external jobs.

## C1 and C4 · All three trials

Each row is one seeded trial, 2000 Adam updates including the first measured minibatch, no search or restarts. Weights selected from steps 0 through 2000 in increments of 100 using the 32 validation groups. Scores are mean and maximum of case relative spatial L2 against the numerical field, taking the worst positive time. No calibration or final roles were mounted. The earlier smoke experiment in S08 remains separate.

| Family | First update ms | Process wall s | Worker peak KiB | Chosen step | Initial mean | Chosen mean | Worst | Above 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Poisson | 9.395 | 14.27 | 737248 | 1800 | 0.809579 | 0.00346485 | 0.03522422 | 0/32 |
| Heat | 1.992 | 7.54 | 729956 | 1900 | 0.410162 | 0.00036312 | 0.00052485 | 0/32 |
| Transport | 1.980 | 5.04 | 723016 | 2000 | 1.129928 | 0.01748629 | 0.09193407 | 1/32 |

Use worker RSS because the namespace launcher has a separate process peak. Full training wall includes imports, input, validation and storage. The three first-update forecasts were under 29 s, permitting continuation. Each trial stayed inside 1800 s and 2 GiB and retained under 1 MiB. A private same-disk copy was verified for each. The single above-target transport error is material. No unreported retry or revised threshold. Data are smooth manufactured cases used for model selection. No claim about final accuracy, OOD or speedup.

```sh
set -e
PYTHONPATH=src /usr/bin/time -v timeout 1800s python -B scripts/stage1_train.py poisson --output .local/s11-poisson-01
for family in heat transport; do
    PYTHONPATH=src /usr/bin/time -v timeout 1800s python -B scripts/stage1_train.py "$family" --output ".local/s11-$family-01"
done
PYTHONPATH=src python -B - <<'PY'
import json,shutil
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups
contract=ds.decode(Path("research/contracts/stage1-datasets.json").read_bytes())
root=Path(".local/s11-backup-01")
root.mkdir(mode=0o700)
bundle={"dataset_sha256":contract["complete_sha256"],"version":"spectral-response-v1",
         "scope":"private CPU validation selection, no calibration or final evaluation",
         "sources":{name:ds.digest(Path(name).read_bytes()) for name in (
             "scripts/stage1_trial.py","scripts/stage1_train.py","src/scientific_solvers/_spectral_torch.py",
             "src/scientific_solvers/_deeponet_torch.py","src/scientific_solvers/stage1.py")},
         "training_module_sha256_before_loader_fix":"9585ea688bbb174536d46e6ddeca3100e14a451d07fce9a399498de419d47945",
         "trials":{}}
for f in ds.BENCHMARKS:
    folder=Path(f".local/s11-{f}-01")
    shutil.copytree(folder,root/f)
    files={p.name:ds.digest(p.read_bytes()) for p in folder.iterdir()}
    assert files=={p.name:ds.digest(p.read_bytes()) for p in (root/f).iterdir()}
    cfg=ds.decode((folder/"configuration.json").read_bytes())
    choice=ds.decode((folder/"result.json").read_bytes())
    log=ds.decode((folder/"selection.json").read_bytes())
    selected=min(log,key=lambda x:x["score"])
    assert selected["step"]==choice["step"] and files["selected.pt"]==choice["model_sha256"]
    print(f,"step, initial, best, worst, above 5%, seconds",choice["step"],log[0]["score"],selected["score"],max(selected["per_case"]),sum(v>0.05 for v in selected["per_case"]),ds.decode((folder/"wall.json").read_bytes()))
    bundle["trials"][f]={"id":folder.name,"files":files,"seed":cfg["seed"],"step":choice["step"],
                         "validation_score":choice["score"],"model_sha256":files["selected.pt"],
                         "criterion":cfg["criterion"],"criterion_sha256":cfg["criterion_sha256"],
                         "train_normalization_sha256":ds.digest(ds.encode(cfg["normalization"]))}
with Path("research/contracts/stage1-models.json").open("x") as stream:
    json.dump(bundle,stream,indent=2,allow_nan=False)
    stream.write("\n")
PY
```

All training and replica commands exited 0. The optional module at training time is identified by its pre-fix hash. A preparatory checkpoint test exposed an OrderedDict rejected by the strict JSON helper (3 passed, 1 failed, exit 1). The PyTorch loader now checks dict subclasses and finite binary64 tensors directly. Added an inference guard against using a different family's model. Corrected the resulting type annotation check. Neither change altered the training arithmetic. The same saved checkpoints were used throughout.

## C2 and C3 · Post-generation verification

Each selected model and optimizer reloaded in a new isolated process with the trial directory read-only and no data mount. Maximum difference on its example was exactly 0 in all three families at absolute tolerance 1e-12 and zero relative tolerance. Reload wall times were 3.50, 2.75 and 2.79 seconds including interpreter, imports and launcher. Negative checks cover unsupported models, incompatible dataset and family, corrupt hashes and nonfinite weights, time order, physical boundary, dtype, outside coordinates, nonuniform cell averages and opposite signs.

```sh
set -eo pipefail
for family in poisson heat transport; do
    PYTHONPATH=src /usr/bin/time -f 'Reload wall %e s' python -B scripts/stage1_train.py "$family" --output ".local/s11-$family-01" --reload
done
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 120s python -B - <<'PY'
from pathlib import Path
import math,torch
from scientific_solvers import dataset as ds
from scientific_solvers.stage1 import read_fields
from scientific_solvers.splits import proposed_groups
from scientific_solvers import _spectral_torch as op
data=ds.decode(Path("research/contracts/stage1-datasets.json").read_bytes())
bundle=ds.decode(Path("research/contracts/stage1-models.json").read_bytes())
sha=data["complete_sha256"]
assert sha==bundle["dataset_sha256"]
for name,h in bundle["sources"].items():
    assert ds.digest(Path(name).read_bytes())==h
for f in ds.BENCHMARKS:
    trial=bundle["trials"][f]
    root=Path(".local")/trial["id"]
    for folder in (root,Path(".local/s11-backup-01")/f):
        assert {p.name:ds.digest(p.read_bytes()) for p in folder.iterdir()}==trial["files"]
    cfg=ds.decode((root/"configuration.json").read_bytes())
    for role in ("train","validation"):
        assert cfg[role+"_ids"]==[g["group_id"] for g in proposed_groups(f) if g["role"]==role]
    assert cfg["family"]==f and cfg["seed"]==20261215 and cfg["updates"]==2000
    assert cfg["dataset_sha256"]==sha and cfg["version"]==op.VERSION
    assert ds.digest(ds.encode(cfg["normalization"]))==data["families"][f]["roles"]["train"]["normalization_sha256"]
    assert ds.digest(cfg["criterion"].encode())==trial["criterion_sha256"]
    log=ds.decode((root/"selection.json").read_bytes())
    assert [r["step"] for r in log]==list(range(0,2001,100))
    for r in log:
        assert len(r["per_case"])==32 and math.isclose(sum(r["per_case"])/32,r["score"],abs_tol=1e-14)
    choice=min(log,key=lambda x:x["score"])
    assert choice["step"]==trial["step"] and choice["score"]==trial["validation_score"]
    model,state=op.load_model(root/"selected.pt",trial["model_sha256"],f,sha)
    assert state["step"]==choice["step"] and state["optimizer"]["state"]
    assert all(int(item["step"])==state["step"] for item in state["optimizer"]["state"].values())
    assert ds.decode((root/"probe.json").read_bytes())["forecast_seconds"]<1700
    assert ds.decode((root/"result.json").read_bytes())["rss_kib"]<2*1024**2
    assert ds.decode((root/"wall.json").read_bytes())["seconds"]<1800
    results=[]
    for group,field in read_fields(Path(".local/s10-01"),f,"validation",complete_sha256=sha):
        grid=op._tensor(field["edges"] if f=="transport" else field["coordinates"])
        y=op._tensor(field["values"])
        pred=op.predict(f,model,ds.parameters(group),grid,field["times"])
        # Direct quadrature of the squared field, independent of the reduced Gram computation.
        def norm2(v):
            if f=="transport": return (v.square()*grid.diff()).sum(-1)
            cells=torch.tensor(field["triangles"],dtype=torch.long)
            xy=grid[cells]
            a,b=(xy[:,1]-xy[:,0]).T
            c,d=(xy[:,2]-xy[:,0]).T
            area=(a*d-b*c).abs()/2
            nodal=v[...,cells]
            midpoint=(nodal+nodal.roll(1,dims=-1))/2
            return (area*midpoint.square().mean(-1)).sum(-1)
        error=(norm2(pred-y)/norm2(y)).sqrt()
        results.append(float(error if f=="poisson" else error[1:].max()))
    diff=max(abs(a-b) for a,b in zip(results,choice["per_case"],strict=True))
    assert diff<1e-9
    print(f,len(results),sum(results)/32,max(results),sum(x>0.05 for x in results),diff)
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. Direct P1 midpoint quadrature and P0 volume sums independently reproduced all 96 validation scores. Maximum disagreement across families was 2.44e-12 versus the reduced mass computation. Membership and selection histories, step counters, resource records, hashes and replica inventories matched. Passed 156 core, 54 numerical integration and 14 OS tests, Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks. Next compare against the continuous references after execution under S13.
