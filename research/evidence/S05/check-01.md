# S05 · Poisson reference requalification

14 December 2026 · main ed9c229 with prior edits · Python 3.14.8, serial real float64 PETSc and DOLFINx 0.11.0 · pre-check `055897ce2be04782595212d0bb7d3ec1caeebc281d61b1440b0550e830dac6e1`. The [manifest](../../contracts/poisson-v1.json) records the source, specification and physical measurement contract.

```sh
set -eo pipefail
PYTHONPATH=src timeout 60s python scripts/t004_final_numerics.py poisson | python -c '
import json,sys
d=json.load(sys.stdin)
r=d["results"]
assert d["status"]=="PASS" and len(r["refinements"])==5
for s in r["refinements"]:
    print(s["parameters"]["b"],s["parameters"]["L"],s["rates"],s["errors"][-1])
print(len(r["cases"]), r["max_boundary_error"],r["max_quadrature_difference"],r["max_reference_identity_error"],d["seconds"])
print(r["expected_failure"])'
PYTHONPATH=src:scripts timeout 60s python -B - <<'PY'
from scientific_solvers import dataset as ds
from t004_reference_solvers import poisson_case
p=dict(A=1.,beta=.25,kappa=1.,b=0.,L=1.)
for n,limit,expected in [(32,1,"EXECUTION_FAILED"),(8,1000,"ACCURACY_FAILED"),(64,1000,"QUALIFIED")]:
    r,field=poisson_case(p,n=n,max_iterations=limit)
    a=ds._assessment(r,"poisson","train")
    assert ds._quality(a,r["status"])==expected
    assert (field is None)==(expected=="EXECUTION_FAILED")
    print(n, r["status"], a["status"], expected)
again=poisson_case(p,n=64)[1]
assert field is not None and ds.encode(field)==ds.encode(again)
print(ds.digest(ds.encode(field)))
PY
tools/ss-os validate
```

All commands exited 0. Internal diagnostic timer 3.68 s for the parameter study. Both processes finished within 60 s each.

- C1 · 35 cases covered the ID corners, shifted conductivity, nonzero trace and rectangles. On grids 8, 16, 32, 64 the last two rates across all five sequences lay between 1.99174 and 1.99798. Final relative errors ranged from 0.00040359 to 0.00076036. Maximum boundary error 1.166e-15, quadrature disagreement 1.036e-12 and relative PDE identity residual 1.615e-16 or less. Two n=64 fields for the same query had identical SHA-256 `1a816872c5080a74ff6e54365f8fae7a83513ab687b474da29ae64a90f164596`.
- C2 · A one-iteration budget produced reason -3, no field, UNVERIFIED accuracy and EXECUTION_FAILED admission. A converged n=8 solve gave ACCURACY_FAILED. A converged n=64 field for this fixture was QUALIFIED. No labels were persisted.

Evidence covers the listed development fixtures only. S08 still measures end-to-end catalog costs.
