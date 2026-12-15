# S06 · Serial heat verification

14 December 2026 · main ed9c229, dirty worktree · Python 3.14.8, DOLFINx 0.11.0, single rank, real float64 PETSc · begin digest `b2509d563cc0ea856cb87bb44aedb06bd772ca581ea3e40d6e4e63a7382d5e0c`. The [interface](../../contracts/heat-v1.json) references the existing generator and the approved physical-domain specification.

```sh
set -eo pipefail
timeout 60s python scripts/t004_heat_refinement.py | python -c '
import json,sys
d=json.load(sys.stdin)
assert d["status"]=="PASS" and len(d["spatial"])==4
print(d["spatial_rates_by_time"])
print("worst time contribution", max(c["dominance_ratio"] for s in d["spatial"] for c in s["checkpoints"]))
for c in d["temporal"]["checkpoints"]:
    print(c["time"],c["rates"],c["reference_uncertainty"])
print("seconds",d["seconds_excluding_imports"])'
PYTHONPATH=src timeout 60s python scripts/t004_final_numerics.py heat | python -c '
import json,sys
d=json.load(sys.stdin)
r=d["results"]
fixtures=r["cases"]+[case["report"] for case in r["reference_resolution_checks"]]
for f in fixtures:
    assert [c["time"] for c in f["checkpoints"]]==[0,0.0625,0.125,0.25]
print("trajectories",len(fixtures),"identity",r["max_identity_error"],"boundary",r["max_boundary"])
print("max energy imbalance",max(f["max_energy_balance"] for f in fixtures))
print("fine errors", [max(m["relative_l2"] for m in c["report"]["checkpoints"][1:]) for c in r["reference_resolution_checks"]])
for f in r["expected_failures"]:
    assert f["status"]=="FAILED" and f["failed_step"]==65 and f["partial_checkpoints"]==3
    print(f["failed_step"],f["partial_checkpoints"],f["ksp_reason"])
print("seconds",d["seconds"])'
ruff format --check scripts/t004_heat_refinement.py
ruff check scripts/t004_heat_refinement.py
git diff --check
tools/ss-os validate
```

All commands returned 0. The refinement timer reported 6.16 s excluding imports. The parameter and failure checks took 3.23 s on their internal timer.

| Time | Last two space rates | Last two fixed-grid time rates | Extrapolate discrepancy |
|---|---|---|---|
| 0.0625 | 1.99779, 2.01455 | 0.98735, 0.99361 | 1.064e-8 |
| 0.125 | 1.99934, 2.02569 | 0.98942, 0.99466 | 1.602e-8 |
| 0.25 | 2.00153, 2.04062 | 0.99265, 0.99630 | 1.841e-8 |

- C1 · Four grids and three positive times met [1.7, 2.3] for space. The largest time-step difference divided by the fine continuous error was 0.045724, below 0.1. On n=64 the separate comparison with a same-mesh extrapolate met [0.8, 1.2] for time. No mixed error fit was used. The initial projection has no accumulated time error.
- C2 · 14 development trajectories plus 4 fine cases included the initial and all positive times. Coarse cases had maximum identity residual 3.163e-16 and zero boundary discrepancy. Across all 18 cases maximum energy imbalance was 3.765e-16 or less. Maximum positive-time relative errors on the four fine cases were 0.00308716, 0.00236695, 0.00339039 and 0.00300112. No population guarantee follows.
- C3 · Both injected failures stopped at step 65 with KSP reason -3, three completed checkpoints and no exported trajectory. A prefix cannot qualify as a label.

Retain the fixed-grid limitation. S08 must check the manifest against actual settings.
