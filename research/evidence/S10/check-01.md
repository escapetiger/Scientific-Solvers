# S10 · Offline reference data checks

14 December 2026 · main ed9c229 with existing uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `8bed942bc6119d9b709d8d40f1a6608cf9b5597f07da34cffd3556a2eacecfab`. The [runtime checklist](../../../docs/development/runtime-checklist.md) describes the host. One local CPU process, one rank and one requested OpenMP and OpenBLAS thread. See the [data guide](../../../docs/development/stage1-datasets.md) and [manifest](../../contracts/stage1-datasets.json).

## Preparatory runs

All exited 0. First pilot 5.39 s, 204900 KiB and 4679225 family bytes. The second pilot repeated the same eight training groups per family with the final query-only schema, source hashes and budget checks. It reproduced all three training index digests in 5.33 s, 204124 KiB. No additional independent groups. First estimate with 25% contingency and two copies was 404.25 s of generation and 701883750 family bytes. The S08 rejected upwind attempt remains a failure. The independently tested analytic projection of that input has maximum error about 0.00358217.

```sh
python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_transport_reference.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v timeout 120s python -B scripts/stage1_datasets.py --output .local/s10-pilot-01
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v timeout 120s python -B scripts/stage1_datasets.py --output .local/s10-pilot-02
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /usr/bin/time -v timeout 7050s python -B scripts/stage1_datasets.py --output .local/s10-01 --full-from .local/s10-pilot-02
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
import json, shutil
from scientific_solvers import dataset as ds
from scientific_solvers.splits import PROTOCOL, proposed_groups
root=Path(".local/s10-01")
replica=Path(".local/s10-backup-01")
complete=ds.decode((root/"complete.json").read_bytes())
assert complete["scope"]=="stage1"
def inventory(folder):
    assert not any(p.is_symlink() for p in folder.rglob("*"))
    return {str(p.relative_to(folder)):ds.digest(p.read_bytes()) for p in folder.rglob("*") if p.is_file()}
def size(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
files=inventory(root)
assert 2*size(root)+sum(size(p) for p in Path(".local").glob("s10-pilot-*")) < 4*1024**3
shutil.copytree(root,replica)
assert inventory(replica)==files
manifest={
    "protocol":PROTOCOL,"version":1,"scope":"private Stage 1 reference data, no final evaluation",
    "files":len(files),"bytes":size(root),"tree_sha256":ds.digest(ds.encode(files)),
    "complete_sha256":files["complete.json"],"sources_sha256":files["sources.json"],
    "references":{family:ds.digest(Path(f"research/contracts/{family}-v1.json").read_bytes()) for family in ds.BENCHMARKS},
    "producer":ds.decode((root/"producers.json").read_bytes()),
    "qualification":{"id":0.005,"ood":0.01,"metric":"continuous relative L2, maximum over positive transient times","floor":1e-12},
    "families":{f:{"groups_sha256":ds.digest(ds.encode(proposed_groups(f))), "queries_sha256":files[f+"/queries/inputs.json"],"roles":entry["roles"]} for f,entry in complete["families"].items()}
}
with Path("research/contracts/stage1-datasets.json").open("x") as stream:
    json.dump(manifest,stream,indent=2,allow_nan=False)
    stream.write("\n")
print(len(files), size(root), manifest["tree_sha256"],manifest["complete_sha256"])
PY
```

Full generation including three train replays took 154.15 s external wall, 150.66 s user and 1.87 s system. Process maximum RSS 207272 KiB. Internal generation took 153.786 s. Per-family totals below include train-only normalization, hashing and file writes. Attempt timers include producer, assessment and field validation. Import/JIT, sampling, solver, hashing and storage components were not independently measured across all producers. Physical disk traffic and process peak per group were not measured. The replica and integrity audit are separate. One store contains 2911 files, 280693000 bytes. Both copies are ignored by Git and share a disk.

## C1 · Reconciliation

All seven columns count independent groups. In each cell attempted equals qualified. Each cell has zero rejected, failed, unverified, retried or replaced groups. The independent replays are reproducibility checks. The cost and accuracy failures on earlier pilots remain outside this roster.

| Family | Train | Validation | Calibration | ID | Parameter OOD | Condition OOD | Geometry OOD | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Poisson | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 97.015 |
| Heat | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 53.438 |
| Transport | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 3.264 |

## C2 · Integrity and separation

After the pre-check, the offline command below verified the trusted sources and both full byte inventories, replayed the first training group per family, checked every assessment against its declared threshold, refit equal-weight training statistics and compared them exactly. It inspected reference production quality only. All three live query processes saw their verified input file and no mounted label store. The development reader rejected each final role and unfrozen calibration. No final model evaluation, performance guarantee or release. The reader and namespace do not prevent arbitrary host-side file access by the local owner.

```sh
set -eo pipefail
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 180s python -B - <<'PY'
from collections import Counter
from pathlib import Path
import subprocess
from scientific_solvers import dataset as ds
from scientific_solvers.stage1 import read_fields, normalization
from scientific_solvers.splits import COUNTS, PROTOCOL, proposed_groups
from stage1_datasets import solve, PRODUCERS, check_pilot
from runtime_isolation import query_inputs, runtime_command, check_isolation
root=Path(".local/s10-01")
contract=ds.decode(Path("research/contracts/stage1-datasets.json").read_bytes())
assert contract["protocol"]==PROTOCOL and contract["producer"]==PRODUCERS
sha=contract["complete_sha256"]
for folder in (root,Path(".local/s10-backup-01")):
    files={}
    for path in folder.rglob("*"):
        assert not path.is_symlink()
        if path.is_file():
            files[str(path.relative_to(folder))]=ds.digest(path.read_bytes())
        else:
            assert path.stat().st_mode & 0o077 == 0
    assert len(files)==contract["files"] and ds.digest(ds.encode(files))==contract["tree_sha256"]
    assert files["complete.json"]==sha and files["sources.json"]==contract["sources_sha256"]
complete=ds.decode((root/"complete.json").read_bytes())
assert complete["sources_sha256"]==contract["sources_sha256"]
for name,h in ds.decode((root/"sources.json").read_bytes()).items():
    assert ds.digest(Path(name).read_bytes())==h
groups={f:proposed_groups(f) for f in ds.BENCHMARKS}
assert check_pilot(Path(".local/s10-pilot-02"),groups)==complete["pilot_sha256"]
assert ds.decode((root/"groups.json").read_bytes())==groups
check_isolation()
for f,rows in groups.items():
    production=contract["families"][f]
    assert contract["references"][f]==ds.digest(Path(f"research/contracts/{f}-v1.json").read_bytes())
    assert production["groups_sha256"]==ds.digest(ds.encode(rows))
    assert production["roles"]==complete["families"][f]["roles"]
    q=root/f/"queries"
    assert production["queries_sha256"]==ds.digest(ds.encode(query_inputs(rows)))
    code=f"""
from pathlib import Path
from scientific_solvers import dataset as ds
assert ds.digest(Path('/queries/inputs.json').read_bytes())=={production['queries_sha256']!r}
for name in [{str((root/f/"final_id/index.json").resolve())!r},'/queries/../final_id/index.json','/offline','/home']:
    assert not Path(name).exists()
"""
    subprocess.run(runtime_command(q,code),timeout=15,check=True)
    for role, count in COUNTS.items():
        directory=root/f/role
        summary=production["roles"][role]
        raw=(directory/"index.json").read_bytes()
        assert ds.digest(raw)==summary["index_sha256"]
        index=ds.decode(raw)
        assert index["protocol"]==PROTOCOL
        assert index["groups"]==[g for g in rows if g["role"]==role]
        assert len(index["groups"])==count
        counts=Counter()
        for g,field in zip(index["groups"],index["fields"],strict=True):
            gid=g["group_id"]
            assert field["id"]==gid and field["uri"]==gid+".json"
            assert files[f+"/"+role+"/"+field["uri"]]==field["sha256"]
            assert field["bytes"]==(directory/field["uri"]).stat().st_size
            attempts=sorted(directory.glob(gid+"-attempt-*.json"))
            assert 1<=len(attempts)<=(2 if f=="heat" else 1)
            for i,path in enumerate(attempts,1):
                a=ds.decode(path.read_bytes())
                assert a["group_id"]==gid and a["attempt"]==i and a["producer"]==PRODUCERS[f]
                assert a["seconds"]>=0 and a["execution"]["status"]=="SUCCESS"
                check=ds._assessment(a["execution"],f,role)
                assert a["assessment"]==check and ds._quality(check,"SUCCESS")==a["disposition"]
                assert a["disposition"]==("QUALIFIED" if i==len(attempts) else "ACCURACY_FAILED")
                assert check["threshold"]==(0.01 if role.startswith("final_ood") else 0.005)
                if i==len(attempts):
                    assert max(check["values"][1:] if check["times"] else check["values"])<=check["threshold"]
                counts[a["disposition"]]+=1
        assert len(list(directory.glob("*-attempt-*.json")))==sum(counts.values())
        assert counts==summary["counts"] and counts["QUALIFIED"]==count
        if role=="train":
            catalog={"instances":[dict(g,canonical=True,label_status="QUALIFIED",qualified_attempt=g["group_id"]) for g in index["groups"]],
                     "attempts":[{"attempt_id":d["id"],"field":d} for d in index["fields"]]}
            norm=normalization(root,f,complete_sha256=sha)
            assert ds.fit_normalization(catalog,directory,f)==norm
            group,sample=next(read_fields(root,f,role,complete_sha256=sha))
            report,replay=solve(f,ds.parameters(group),0)
            assert ds._assessment(report,f,role)["status"]=="PASS" and ds.encode(replay)==ds.encode(sample)
        elif role=="validation":
            assert next(read_fields(root,f,role,complete_sha256=sha))[0]==index["groups"][0]
        else:
            try: next(read_fields(root,f,role,complete_sha256=sha))
            except PermissionError: pass
            else: raise AssertionError("Unexpected reader access")
        print(f,role,sum(counts.values()),"attempted",count,"qualified",flush=True)
print("Both stores verified. Replays matched. No model evaluation.")
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. All 21 role counts, byte inventories, replays, normalization and denial checks passed. Core 156, numerical integration 50, OS 14 passed. Ruff, configured mypy, scoped OS mypy, documentation, diff and SS-OS checks passed. Next use train and validation only for the S11 CPU trials.
