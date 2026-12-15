# S07 · Conservative windows

14 December 2026 · main ed9c229 with prior edits · Python 3.14.8 and NumPy 2.5.4 · begin `791ca196b4b3c5eede9f842727dbbdb5b65d2e86805f26ac9352469e26d41141`. The [flux kernel](../../../src/scientific_solvers/transport.py) returns signed right-face time integrals. The [manifest](../../contracts/transport-v1.json) keeps these separate from the generator's cell averages.

```sh
set -eo pipefail
PYTHONPATH=src timeout 30s python scripts/t004_final_numerics.py transport | python -c '
import json,sys
d=json.load(sys.stdin)
r=d["results"]
assert d["status"]=="PASS" and r["invalid_cfl_rejected"]
rows=list(r["ood_cases"])
for key in ("spatial","temporal"):
    rates=[x for s in r[key] for t in s["rates"] for x in t[-2:]]
    print(key,len(rates),min(rates),max(rates))
    rows.extend(c for s in r[key] for c in s["cases"])
print("cases",len(rows),"max drift",max(c["max_mass_drift"] for c in rows), "seconds",d["seconds"])'
python -m pytest -q -p no:cacheprovider -m 'core or numerical' tests/test_transport.py tests/test_benchmark_design.py
ruff format --check .
ruff check .
python -m mypy
git diff --check
tools/ss-os validate
```

All commands returned 0. The independent refinement and shift diagnostic covered 28 cases in 0.075 s on its internal timer. The combined benchmark and transport tests passed 17 in 2.35 s. Formatting, lint and strict typing passed.

C1 · Both signs and three positive times gave last-two semi-discrete space rates from 0.96907 to 0.99812 and Euler time rates from 1.00266 to 1.01608. The largest observed mass drift was 1.666e-16 or less. Excessive CFL was rejected. The new tests compared each window against exact translated cell integrals on four grids for periods 1 and 1.5. The local mass change plus net face transport was below 1e-13 in every cell. Wrong directions, non-finite inputs, overflows and invalid windows are covered by explicit tests.

The numerical upwind field is a sampled approximation. These tests cover smooth periodic profiles through time 0.25 only.
