# Heat trajectory integration

[Query](../../src/scientific_solvers/coordinated_heat.py) · [P1 kernel](../../src/scientific_solvers/_heat_fem.py) · [Offline fit and policy](../../src/scientific_solvers/trajectory.py) · [Reproducer](../../scripts/heat_comparison.py) · [Benchmark](../benchmarks/heat.md)

## Data and execution

Use `solve_heat(p, method, predict=..., gate=...)`. The callback receives the strip number, a tuple of physical coordinate pairs and physical times. Return an owned CPU float64 array of shape (time, node) in C order. The selected PyTorch operator runs in evaluation mode without gradients. The provider explicitly copies into NumPy storage. Inputs are absolute physical times. The independent forecasts use the prescribed initial data, with no future observations. A returned field owns lists of reference coordinates, triangles, times and nodal values at 0, 1/16, 1/8 and 1/4. The physical map is (Lx,y). Numerical and hybrid paths use the supplied nodal initial fluctuation and return the physical field including b. The pure network is measured at all four times, including its initial prediction.

One serial real double-precision DOLFINx P1 mesh with 32 subdivisions per axis supplies a consistent mass matrix M and physical stiffness K including conductivity. Advance the fluctuation w = u − b in 64 equal steps h = 1/256. Impose zero boundary fluctuation. Let B = M + hK, r = M w_old. The classical route computes B w = r using CG/Jacobi from zero. The corrected control predicts the 64 endpoints globally then uses each as an unconditional initial guess for a global CG step. Use relative and absolute tolerances 1e-12 and 1e-14 with limits 1,000 cold and 256 warm. Reuse matrices and solver setup throughout the trajectory. The pure network needs no FEM installation. The classical solver needs no PyTorch.

## Partition and recovery

Both strips receive all requested future times together. Each covers the middle quarter and its own outer portion of the reference square. At each step require finite values, external boundary defect at most 1e-10 and maximum shared nodal jump at most 1e-10. Blend in the overlap using a linear ramp. Evaluate the shared P1 direction v after subtracting the ambient offset and imposing the boundary. The inexpensive scalar Galerkin projection

```text
alpha = (vᵀ r) / (vᵀ B v)
w_trial = alpha v
```

imposes the discrete energy identity along the proposed direction. Reject degenerate or nonpositive projections. Compute the global relative defect d = ‖r − B w_trial‖₂ / ‖r‖₂. At every committed step check E = wᵀ M w for nonincrease to 1e-12, and require

```text
| E_new − E_old + ‖w_new − w_old‖²_M + 2 h w_newᵀ K w_new | ≤ 1e-10.
```

The projection and checks are charged to the hybrid. This scalar operation enforces one equation. It cannot alone certify a small full-system defect.

The indicator through step i is the maximum of the running sum of d and all |1 − alpha| seen so far. [Calibration](../../research/contracts/heat-calibration.json) uses the rank-62 excess of the worst post-initial continuous relative error over this trajectory indicator on all 64 designated calibration groups. Subtract the positive part of that excess from 0.05. A negative result disables direct acceptance. No test or validation cases enter this calculation. Gate the entire prefix using the resulting 0.0481000119441168 threshold. A change of physical support always triggers numerical integration. Calibration covers complete forecast trajectories empirically. It supplies no accuracy theorem for partial acceptance followed by recovery.

At the first rejection, recompute the current step and the remaining suffix by multiplicative Schwarz. Two principal systems share one evolving trace. Reuse their LU factorizations. A valid joined prediction can seed the solve, otherwise use the last committed fluctuation. Stop at a global relative defect of 1e-12 and an absolute overlap change of 1e-10, at most 12 sweeps. Recheck all numerical outputs at relative defect 1e-9, energy and boundary limits. On a failed correction discard temporary work and switch once to cold global CG for the uncommitted suffix. A failed fallback leaves the last trusted step and partial checkpoint values in the execution record, with no complete field. Cancellation and the wall budget are cooperative. The kernel uses separate old and trial PETSc vectors, registered for teardown ahead of their DOLFINx owners.

## Development validation

Use the preparation and replay commands in `research/evidence/S21/check-01.md` with private output directories. The isolated query worker loads the checkpoint and bound calibration only where needed. A separate offline process assesses the continuous error and quadrature agreement. In the [eight paired validation trajectories](../../research/contracts/heat-routes.json) the maxima were as follows.

| Method | Initial | t=1/16 | t=1/8 | t=1/4 | Median query ms |
|---|---:|---:|---:|---:|---:|
| Global classical | 0.002219 | 0.002244 | 0.002262 | 0.002293 | 27.43 |
| Neural | 0.002219 | 0.002067 | 0.002404 | 0.002477 | 2.59 |
| Global corrected | 0.002219 | 0.002244 | 0.002262 | 0.002293 | 30.01 |
| Hybrid | 0.002219 | 0.002224 | 0.002213 | 0.002167 | 24.43 |
| Direct acceptance disabled | 0.002219 | 0.002244 | 0.002262 | 0.002293 | 44.31 |

The last row integrates the entire trajectory with the strip correction. The largest checkpoint nodal deviation from the global solve was 7.35e-12. For the direct hybrid it was 4.08e-4. The largest observed absolute balance defect was 1.12e-13 or less. Medians include first calls but exclude model loading. These small samples offer no timing guarantee.

Separate interventions at step 33 tested a 0.25 jump, a halved prediction, a failure after the left block update and an exhausted rescue. The first two used correction. The third restarted the same interval from step 32, converging in 11 cold iterations. In the last run the one-iteration rescue returned PETSc reason −3. The trace retained three checkpoints through t=1/8 and no complete field. These interventions have no nominal frequency interpretation.
