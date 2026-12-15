# S22 · Codex self-review

Subject: 74df94807d25fd47f9f2d40612f8d562882207867bfb2d6a37868abf28cc0d56

14 December 2026 · Separate review under the internal delegation.

Read all seven outputs and checked signed recovery after submission.

```sh
set -e
python -m pytest -q -p no:cacheprovider -m '' tests/test_coordinated_transport.py tests/test_transport.py
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from scientific_solvers.transport import advance_upwind
for i in [1,2]:
    records=ds.decode(Path(f'.local/s22-{i:02}/validate.json').read_bytes())['records']
    rescued=[r for r in records if r['fault']=='recover']
    assert len(rescued)==2
    for r in rescued:
        v=r['field']['values']
        f=r['report']['details']['evidence']
        target,_=advance_upwind(tuple(v[2]),speed=f['velocity'],cell_width=1./512,dt=f['dt'],steps=f['steps']//2)
        delta=max(abs(x-y) for x,y in zip(target,v[3],strict=True))
        assert delta<1e-12
        print(i,f['velocity'],delta)
PY
git diff --check
```

Exit 0. Thirteen focused tests passed. C1 covers independent old-state finite-volume checks, balanced speed signs, midpoint and seam corruption, flux and mass identities, CFL rejection, exhausted prefixes and same-step retries. Directly integrating the rescued second half with the independent scalar implementation differed from each retained final field by at most 5.56e-16. Time-weighted proposal usage and the cost of the low-order update remain explicit. No claim beyond the declared smooth short-time benchmark.

Verdict: accept
