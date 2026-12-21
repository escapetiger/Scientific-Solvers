# Two-strip Poisson comparison

S19 · Development only · [Results and run digest](../../research/contracts/poisson-strips.json)

## Coupling and measured work

The [serial Schwarz implementation](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/src/scientific_solvers/schwarz.py) uses two overlapping principal blocks of the same P1 matrix. At each half-sweep restrict the current residual, solve the local correction with PETSc LU and add it to the shared global iterate. The second block consumes the first update immediately. Enforce one shared trace by construction. Track the maximum pointwise change on shared nodes over both half-sweeps and the norm of the restricted residual relative to the global load. This is a weak discrete balance check. There are no independent normal flux unknowns or distributed-memory messages.

The local prediction callback receives the physical coordinates of its strip. The same trained model is evaluated independently on each set of nodes. Check shape, finiteness, external Dirichlet trace and the maximum disagreement at common nodes before any blending. Average matching fields with linear weights across the overlap. If the pair fails, discard both parts, record the reason and start from the classical boundary lift. Preserve every local solve, including the ones after rejection. A converged global solve cannot erase an incompatible interface.

## Three validation queries

Use the first three S10 Poisson validation inputs on 32 subdivisions per axis. The [study](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/poisson_strips.py) varies layers on each side of the midpoint, with the same absolute tolerance for the initial jump and the last exchange. Require relative global residual at most 1e-9, at most 80 sweeps and 15 s per solve. For each query the monolithic control runs after all interventions. Compare nodal fields on the same physical mesh. The largest absolute difference across 54 runs was 7.081e-10. No full-domain fallback was required.

| Overlap per side | Interface tolerance | Classical sweeps | Neural sweeps | Corrupted then restarted |
|---|---:|---|---|---|
| 1 | 1e-8 | 26, 26, 26 | 18, 20, 21 | 26, 26, 26 |
| 1 | 1e-12 | 33, 33, 34 | 25, 26, 29 | 33, 33, 34 |
| 2 | 1e-8 | 18, 18, 18 | 12, 13, 15 | 18, 18, 18 |
| 2 | 1e-12 | 23, 23, 24 | 17, 18, 20 | 23, 23, 24 |
| 4 | 1e-8 | 11, 11, 11 | 7, 8, 9 | 11, 11, 11 |
| 4 | 1e-12 | 15, 14, 15 | 11, 12, 13 | 15, 14, 15 |

All 18 nominal pairs joined. All 18 injected jumps of 0.25 were measured and rejected, resulting in 18 classical restarts. Classical, neural and restarted routes used 758, 588 and 758 local solves respectively. Their total wall times were 0.095, 0.463 and 0.140 s, excluding shared assembly, weight loading and monolithic comparison. Native-order grid validation, inference and joining can outweigh fewer iterations. These timings have fixed method order and three independent inputs. They cannot establish a speedup.

The first development attempt used exact float equality to locate a center point. It triggered a missing-point error instead of the planned perturbation. That run remains separate. The checked implementation identifies the point by grid index and verifies the actual jump. The [tests](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tests/test_strip_exchange.py) cover physical coordinates on a rectangle, changed tolerances, failed subsolves and malformed values.
