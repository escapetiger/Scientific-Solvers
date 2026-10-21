# Architecture baseline

This is a responsibility map, not a directory-creation checklist. The mathematical vocabulary from the architecture research report is retained; exact fields and package boundaries are validated by the first real slices.

## Logical layers

| Layer / concern | Owns | Must not own |
|---|---|---|
| Data/foundations | Native arrays and backend capabilities; geometry/mesh views; data schemas and persistence | PDE policy, automatic solver execution, hidden device conversion |
| Numerical | Approximation, discretization, quadrature/assembly, algebra/time algorithms, PDE solvers and external adapters | Neural training or hybrid policy |
| Neural | Operator models, training, inference, model state and checkpoint adapters | Classical fallback policy or numerical internals |
| Scheduling/orchestration | Evidence-based decisions, budgets, correction/fallback execution, workflow composition | Mathematical meaning of the problem or hidden solver implementations |
| Shared mathematical contracts | Function, Space, Ansatz, Operator, Problem, Scheme/Solver concepts and Solution | Concrete DOLFINx/PyTorch/JAX classes or a universal inheritance hierarchy |
| Cross-cutting analysis | Error metrics, diagnostic aggregation, calibration, statistical and cost evidence | Policy decisions |
| Optional presentation | Sampling and plots from result interfaces | A required import for solving |

Data/foundations are several responsibilities, not necessarily one `data` package. Experiment workflows compose layers; persistence functions do not invoke solvers. Numerical and neural implementations must each be usable without orchestration.

## Dependency rules that matter
The semantic core depends on small types/protocols, not concrete scientific frameworks. Carrying a domain or coefficient object does not require importing its implementation: use a protocol, type parameter or deliberately simple description. Avoid runtime `Any` as a substitute for a design.

Numerical and neural implementations use shared contracts and their own explicit optional dependencies; neither imports the other or orchestration. Composition bridges belong outside them. Analysis can consume public diagnostic providers and backend operations through explicit interfaces. A residual provider may be implemented by a numerical discretization and supplied to analysis; do not create a cycle or force analysis to assemble a matrix. A trainer may accept a supplied physics-loss callback without importing numerical internals.

Do not equate this rule with a blanket ban on all public numerical capabilities in diagnostics. Enforce meaningful import boundaries after those boundaries have actual implementations.

## Mathematical vocabulary
- `Function`: a concrete mapping from coordinates to values; declare shapes and domain behavior.
- `Space`: admissible mathematical objects and structure; `DiscreteSpace`, mesh and degree-of-freedom maps are distinct and not mandatory for every method.
- `Ansatz`: a construction rule from **parameters** to candidate functions. Keep `parameters` general; use `coefficients` only when coefficients are the particular representation. A function need not be parameterized by an Ansatz.
- `Operator`: a mapping; linearity, adjoints, differentiability, matrices and JVP/VJP are optional capabilities.
- `Problem`: mathematical task, coefficients/parameters, domain and boundary/initial constraints; not an already assembled FEM matrix.
- `Scheme`: a computational formulation or discretization. `Solver`: execution of a specific task. A linear solve, time step and neural inference need not share one signature.
- Array/Tensor: a numerical carrier, not a PDE solution. Prefer native arrays; structured low-rank representations are a later, concrete use-case-driven extension, not an initial universal wrapper.

The accepted result/action/status vocabulary is defined only in [ADR-0001](decisions/ADR-0001-baseline-decisions.md). Public result objects must not duplicate large arrays, conflate parameters with physical fields, or hide resource ownership.

## State and boundary contracts
Keep mathematical descriptions, evolving solver/time/training state, caches, mathematical results, and persisted run records separate. Describe cache invalidation and sharing rather than deep-copying everything. Backend/device conversions, native-object lifetime, MPI communicator ownership and failure semantics belong at adapter boundaries.

Specify coordinate axes, batch axes, scalar/vector field shapes, dtype policy and outside-domain behavior in the first API proposal. Do not blindly standardize a signature before exercising it with FEniCSx and a second producer. A mesh is not a universally meaningful neural input.

## First implementation boundary
After T001 establishes the actual import name, add only the files needed by a Poisson problem, a FEniCSx adapter, a result and an execution report. Reuse FEniCSx's mesh, space, assembly and solver capabilities instead of rebuilding FEM infrastructure. T003 tests shared output contracts with a deterministic stub. Later domain decomposition adds explicit subdomain/interface contracts and budgeted coupling; it does not justify a full framework now.

The standard core must import without DOLFINx, MPI, torch, JAX or visualization libraries. Optional integration tests run separately and must not convert a missing dependency into a falsely passing integration run.
