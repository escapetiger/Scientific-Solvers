# S23 · Codex self-review

Subject: 1260f1bdc9220d3579c7c84334676a3fccdba49c04230cbe9e06db1784f37277

14 December 2026 · Separate review under the internal delegation.

Inspected the bound implementation, manifests, example, tests and guides. Performed this review on the submitted subject.

```sh
set -e
python -m pytest -q -p no:cacheprovider -m '' tests/test_benchmark.py tests/test_development.py tests/test_physical_metrics.py
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.physical_metrics import measure_physical
from scientific_solvers.development import groups
from scientific_solvers.benchmark import verify_binding
policy=verify_binding(Path('research/contracts'))
r=ds.decode(Path('.local/s23-02/records.json').read_bytes())
assert r["policy"]==policy
g={v["group_id"]:v for v in groups("integration")}
for family in ds.BENCHMARKS:
    cases=[row for row in r['records'] if row["query"]["family"]==family and row["query"]["method"]=="hybrid" and row["query"]["intervention"] is None]
    assert len(cases)==8
    for case in cases:
        row=case["query"]
        group=g[case["group"]]
        actions=[a["action"] for a in row["execution"]["details"]["actions"]]
        assert actions==(["ACCEPT"] if group["profile"]=="id" else ["CORRECT","ACCEPT"])
        assert measure_physical(family,ds.parameters(group),row["field"])["primary"]<=.05
PY
tools/ss-os overlap model_bundle
git diff --check
```

Thirteen focused tests and direct recomputation of the 24 hybrid action paths and errors passed. The overlap command returned 1 with PENDING S23 and S25, as S23 was under review and S25 has no active release. The trailing Git check was run with the independent identity comparison below.

```sh
set -e
python -B - <<'PY'
from pathlib import Path
import json,hashlib
m=Path('research/contracts/stage1-models.json')
d=hashlib.sha256(m.read_bytes()).hexdigest()
for i in [11,17,20,21,22,23]:
 p=Path(json.loads(Path(f'research/interfaces/S{i}.json').read_bytes())['model_bundle'])
 assert hashlib.sha256(p.read_bytes()).hexdigest()==d
print(d)
PY
git diff --check
tools/ss-os validate
```

Exit 0. The six available manifests bind the same model digest. No S25 credit or future compatibility assumed. C1 covers independent provider loading, all 12 primary routes and four paired controls, denied references, shift-specific units and repeatable recovery. C2 keeps all failed intervention attempts in the stress denominator. The private proposal is a separate allocation. Neither the two-sample cells nor the execution timings imply a population result.

Verdict: accept
