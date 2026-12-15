# S09 · Metadata and budget audit

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `a3afee51fc4b73c07ad28dc1eb859163e0533a1d6ace4f567b0c293391b0a010`. The [design](../../../docs/project/sampling-plan.md) uses [S08 costs](../S08/check-01.md). This is an allocation check only. No scientific labels are created here.

```sh
set -eo pipefail
PYTHONPATH=src python -B - <<'PY'
import json, math
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups
exposed = {r["group_id"] for family in ds.BENCHMARKS for r in ds.sample_pool(family)}
for pattern in ("t004-*/**/inputs.json","t005-cpu-01/data/inputs.json","t006-autonomous-03/data/inputs.json","t008-comparison-01/*/inputs.json","s08-01/*/inputs.json"):
    for file in Path(".local").glob(pattern):
        exposed.update(r["group_id"] for r in ds.read_inputs(file.parent))
for file in Path(".local").glob("t004-final-*/catalog*/catalog.json"):
    for g in json.loads(file.read_bytes())["groups"]:
        exposed.add(ds.physical_id(g["benchmark"],g["parameters"]))
for file in Path(".local").glob("t004-readiness-*/dataset*/input-*.json"):
    r=json.loads(file.read_bytes())
    p={"b":0.0,"gamma":0.0,**r["parameters"]}
    exposed.add(ds.physical_id(r["benchmark"],p))
print("exclusions",len(exposed))
all_groups=set()
for f in ds.BENCHMARKS:
    rows=proposed_groups(f,excluded=frozenset(exposed))
    hashes={r["group_id"] for r in rows}
    assert not hashes.intersection(exposed|all_groups)
    all_groups.update(hashes)
    print(f,len(hashes),ds.digest(ds.encode(rows)))
assert len(all_groups)==1440
for workload in (480,600):
    print(workload,sum([650258,417054,311727])*workload, math.fsum([2.77,2.54,.20])*workload)
for n in (32,64):
    print(n,1-.05**(1/n),.98/math.sqrt(n+1.96**2))
for ratio in (20/17,5):
    print(math.pi*math.sqrt(ratio/3)/512)
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands exited 0. Core passed 144 tests in 2.40 s, numerical passed 43 in 12.63 s and 14 OS tests passed in 2.79 s. Formatting, lint, strict types, context, whitespace and SS-OS validation passed. The history check used local historical input descriptors and group metadata. No final label values were loaded.

- C1 · The 480-case allocation per family scales observed costs to 661938720 bytes and 2644.8 s. The 25% retry scenario gives 827423400 bytes and 3306 s. Heat already includes a failed attempt and retry. The transport attempt was rejected. Variability and sustained throughput remain unknown.
- C2 · 257 distinct exclusions covering the entire development roster plus available earlier groups. All 1440 candidate physical IDs were distinct, with zero observed overlap. Repeated generation and injected exclusions were tested. The digest identifies a proposed population only.
- C3 · The Wilson 95% half-width at a 50% rate is 0.11898 for 64 and 0.16369 for 32. The corresponding exact one-sided upper limits after zero events are 0.04573 and 0.08937. The stated iid caveat and sign-specific limits apply. The analytic transport projection bound is 0.0038425 for two modes and at most 0.0079215 with the third mode. Empirical validation remains required.

| Family | Groups | SHA-256 over ordered descriptors |
|---|---:|---|
| Poisson | 480 | `a2abf14a53a02f0ac3328188f21c0acc314c1dc631e630ba255d270fb611fcdb` |
| Heat | 480 | `a24b12fc36c72d65dcd2cc95b489bfbe31e085f9b7d337bd3ae01d1f86adc244` |
| Transport | 480 | `e52c75e8c3cb147cf12351019664dd78e73a3023ee86b54af12349ee1efbe0f1` |

Before generation recheck any new exposure, the transport implementation, budget and final-store isolation.
