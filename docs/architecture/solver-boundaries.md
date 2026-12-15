# Solver and assessment boundaries

S03 · R01 and R07 · 14 December 2026. This is a working example of [ADR-0001](decisions/ADR-0001-baseline-decisions.md) and [ADR-0003](decisions/ADR-0003-poisson-pilot-api.md) for a steady scalar field. The [integration test](../../tests/test_deeponet_torch.py) runs a real serial FEniCSx solve and a seeded, untrained PyTorch operator on the same small Poisson query.

## Data flow

| Boundary | Contents | Checks and ownership |
|---|---|---|
| Query | Amplitude, mode ratio, positive conductivity, positive width, boundary value and requested discretization | Pass finite physical inputs. Supply geometry and frozen model state explicitly. Keep labels and observed errors outside the runtime. |
| Candidate | [Solution](../../src/scientific_solvers/poisson.py) with N coordinate pairs, N scalar values and M triangles of three node indices each | Here both producers export immutable CPU floats on the same reference square, with physical coordinates (Lξ, η). Validate connectivity, finiteness and coverage. Immutable geometry may be shared. Native vectors and tensors remain with their producer. |
| Execution | [Execution](../../src/scientific_solvers/contracts.py) with status, producer, elapsed seconds, scope, message and details | SUCCESS requires a usable field. FAILED, TIMED_OUT or CANCELLED has no final field. Invalid calls raise at their boundary. Preserve the native reason and measured costs. |
| Runtime | [Controller](../../src/scientific_solvers/hybrid.py) with action trace, validation and budgets | Diagnostics measure algebraic residual and boundary mismatch. The controller decides whether to accept, adapt, correct or fall back. Cancellation is cooperative. A failed runtime criterion can coexist with successful execution. |
| Offline assessment | [Physical error and boundary reports](../../src/scientific_solvers/deeponet_assessment.py) | Apply the Jacobian to the squared integrals and transform the norm floor. The relative ratio cancels the scale. An unavailable reference leaves error UNVERIFIED. A boundary pass is scoped to the boundary. |
| Persistence | [Version 1 manifest](../../src/scientific_solvers/manifest.py) | Keep the problem, configuration, source revision and dirty flag, versions, seed, artifact ID and digest, execution, assessments and actions. Validate before exclusive creation. Failed runs have no final artifact. Retain the full attempt trace separately from manifest actions. |

## Interchange check

Bind the problem and grid once. The existing `Producer` callable in the controller returns a candidate and execution record. Bind `PoissonSystem.solve` directly and use a local closure for `predict_field` with that grid. Each is callable alone. The evaluator takes the result after execution. No new package entry point or shared native base class is required.

- The classical path owns PETSc objects until the context closes. It exports detached float64 values and accounts for assembly separately from the solve.
- Neural inference creates explicit CPU float64 tensors and suppresses gradients inside inference. It copies the values into tuples. Export checks compare serialized bytes before and after closing the native system and modifying the model.
- A fixed diagnostic threshold exercises a correction in a development fixture. Changing only the offline reference amplitude must change the offline assessment while preserving the runtime action sequence. The test denies dataset label reads during both runs.

Run the core and numerical selections in the [command registry](../COMMANDS.md). The combined test requires both backends. Its network is synthetic and provides no training, reliability or speed evidence. Heat trajectories require checkpoint identity and transport requires cell edges and averages as described in the [benchmark cards](../project/benchmark-cards.md). Neither should be coerced into this steady P1 fixture.
