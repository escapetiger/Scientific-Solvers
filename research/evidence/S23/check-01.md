# S23 · Three-family integration

14 December 2026 UTC · uncommitted main ed9c229 with prior planning edits · scientific-solvers Python 3.14.8 · serial real float64 CPU · pre-check `124c9b4c03e3eaa6fcd0ebc2c3700bfe6e4c0553a4787608eddb60399b3a2fe6`.

## Preparation

The optional model variable was typed explicitly after the first mypy check. A preliminary scope request included the historical S09 evidence as an input. The OS reserves evidence paths, so the actual scope uses the sampling specification and directly repeats the historical metadata audit. No simulated test authority was provided. The private root is excluded from Git. The source and manifest binding command uses exclusive writes and is only needed in an unbound copy.

```sh
set -e
ruff format scripts/compare_routes.py examples/solve.py
ruff check --fix scripts/compare_routes.py examples/solve.py
python -m mypy
PYTHONPATH=src python -B scripts/compare_routes.py bind
set -e
mkdir -m 700 .local/s23-01
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 600s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/compare_routes.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/research/contracts/hybrid-policy.json" /research/contracts/hybrid-policy.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /models/poisson.pt \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /models/heat.pt \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /models/transport.pt \
 --bind "$PWD/.local/s23-01" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py query /models /out/records.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B scripts/compare_routes.py score .local/s23-01/records.json research/contracts/integration-evidence.json
python -B - <<'PY'
import json
r=json.load(open('research/contracts/integration-evidence.json'))
for family,s in r['nominal'].items():
 for m,data in s.items():
    cells=list(data.values())
    print(family,m,'pass',sum(v['pass'] for v in cells),'fail',sum(v['execution_failures'] for v in cells),'max',round(max(v['max_relative_error'] or 0 for v in cells),6),'cor',sum(v['corrections'] for v in cells),'fb',sum(v['fallbacks'] for v in cells))
 print('stress:',{k:v for k,v in r['stress_dry_run'][family].items() if k in ('pass','execution_failures','unverified','measured','fallbacks')})
PY
set -e
for family in poisson heat transport; do
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B examples/solve.py "$family" classical
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B examples/solve.py "$family" hybrid --weights ".local/s11-$family-01/selected.pt"
done
set -e
ruff format tests/test_benchmark.py tests/test_development.py tests/test_physical_metrics.py
ruff check --fix tests/test_benchmark.py tests/test_development.py tests/test_physical_metrics.py
python -m mypy
python -m pytest -q -p no:cacheprovider -m '' tests/test_benchmark.py tests/test_development.py tests/test_physical_metrics.py
set -e
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -m 700 .local/example-query
python -B examples/solve.py transport hybrid \
  --parameters '{"A":1.0,"beta":0.1,"L":1.4,"phase":0.125,"gamma":0.0,"c":-1.0}' \
  --weights .local/s11-transport-01/selected.pt \
  --output .local/example-query/transport.json
```


## Combined check

The second independent namespace uses the exact same policy files and no reference mounts. Only Stage 1 and historical group metadata enter the disjointness audit. The 132 fields in the evaluator cross-check are development outputs from S20–22. Scoring takes place after execution.

```sh
set -e
mkdir -m 700 .local/s23-02
prefix=$(python -B -c 'import sys; print(sys.prefix)')
timeout 600s bwrap --unshare-all --die-with-parent --clearenv \
 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
 --ro-bind "$prefix" "$prefix" --ro-bind /sys/devices/system /sys/devices/system \
 --ro-bind /sys/class/net /sys/class/net --ro-bind /sys/devices/virtual/net /sys/devices/virtual/net \
 --ro-bind "$PWD/src" /src --ro-bind "$PWD/scripts/compare_routes.py" /query.py \
 --ro-bind "$PWD/research/contracts/stage1-models.json" /research/contracts/stage1-models.json \
 --ro-bind "$PWD/research/contracts/poisson-calibration.json" /research/contracts/poisson-calibration.json \
 --ro-bind "$PWD/research/contracts/heat-calibration.json" /research/contracts/heat-calibration.json \
 --ro-bind "$PWD/research/contracts/transport-calibration.json" /research/contracts/transport-calibration.json \
 --ro-bind "$PWD/research/contracts/hybrid-policy.json" /research/contracts/hybrid-policy.json \
 --ro-bind "$PWD/.local/s11-poisson-01/selected.pt" /models/poisson.pt \
 --ro-bind "$PWD/.local/s11-heat-01/selected.pt" /models/heat.pt \
 --ro-bind "$PWD/.local/s11-transport-01/selected.pt" /models/transport.pt \
 --bind "$PWD/.local/s23-02" /out \
 --setenv PYTHONPATH /src --setenv HOME /tmp --setenv PATH "$prefix/bin:/usr/bin" \
 --setenv OMP_NUM_THREADS 1 --setenv OPENBLAS_NUM_THREADS 1 --chdir / \
 "$prefix/bin/python" -B /query.py query /models /out/records.json
PYTHONPATH=src python -B - <<'PY'
import json
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.development import groups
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
prior={g['group_id'] for f in ds.BENCHMARKS for g in proposed_groups(f)}
audit=groups('integration',excluded=frozenset(exposed))+groups('rehearsal',excluded=frozenset(exposed))
actual={row['group_id'] for row in audit}
assert len(exposed)==257 and len(prior)==1440 and len(actual)==792 and not actual & (prior|exposed)
print('Excluded',len(exposed),len(prior),'unique new groups',len(actual))
PY
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups
from scientific_solvers.physical_metrics import measure_physical
from scientific_solvers.validation import measure
from pathlib import Path
for family,task,file in [('poisson',20,'records'),('heat',21,'validate'),('transport',22,'validate')]:
    rows=ds.decode(Path(f'.local/s{task}-01/{file}.json').read_bytes())['records']
    params={g['group_id']:ds.parameters(g) for g in proposed_groups(family) if g['role']=='validation'}
    largest=0.
    for r in rows:
        if r['field'] is None:continue
        field=r['field']
        p=params[r['group']]
        if family=='poisson':field['times']=[]
        low=measure(family,p,field)
        new=measure_physical(family,p,field)
        largest=max(largest,max(abs(x-y) for x,y in zip(low['relative'],new['relative'],strict=True)))
    assert largest<=1e-12
    print(family,len(rows)-sum(r['field'] is None for r in rows),largest)
PY
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scripts.compare_routes import assess,matrix
c=Path("research/contracts")
initial=ds.decode((c/"integration-evidence.json").read_bytes())
assert matrix()==ds.decode((c/"matrix-draft.json").read_bytes())
for idx in (1,2):
    root=Path(f".local/s23-{idx:02}")
    x=assess(root/"records.json")
    assert x["signature_sha256"]==initial["signature_sha256"] and x["records"]==228 and x["denied"]==12
    if idx==1: assert x==initial
    for family,methods in x['nominal'].items():
        assert len(methods)==8
        assert all(cell["execution_failures"]==0 for cases in methods.values() for cell in cases.values())
        assert sum(cell['pass'] for cell in methods['hybrid'].values())==8
        dry=x["stress_dry_run"][family]
        assert dry["scheduled"]==12 and dry["unverified"]==8 and dry["fraction"]==4/12
    print(idx,x["record_sha256"],x["signature_sha256"])
PY
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

Exit 0. Core 183, numerical integration 84 and OS 14 passed. Ruff, mypy, local links, Git whitespace and ledger passed. First raw SHA-256 `c5e319e3a6cae90bd89621e6a5042690ad744663508baa38ff5a408a656d9c8a`, second `8a46d95f887dbc9f6aabd7e2177be2e455a586e2ddc203259140651c65fb2a01`. The two independent signatures agree at `f68317076ce10f763e710fa39b5886e0562ed6a1b6de1cb2b8c1a494d2e37d2f`.

C1. All 12 primary combinations and four ablations executed across 24 groups. P1 uses the physical Jacobian and b cross term. P0 uses physical edges, signed displacement and additive gamma. Independent closed-form checks passed. The largest ID evaluator disagreement was 6.94e-18 or less. All 24 hybrid queries met the reference targets, with six direct accepts and eighteen numerical corrections. Pure neural missed one Poisson and two transport parameter shifts. All twelve held-out role requests denied in each query worker. The 24+768 newly proposed development groups have no intersection with the 257 historical or 1,440 Stage 1 groups. No full-size study or official result is claimed here.

C2. For each family, a separate dry table has twelve scheduled stress trials, four measured successes and eight unverified failed, cancelled or timed-out attempts. The denominator remains twelve. Status, ordered decisions, clocks and field presence were rechecked. This artificial fraction has no nominal interpretation. Commands for the user examples passed for all three families, including a saved length-1.4 negative-velocity case. Next compile the Stage 2 technical review.
