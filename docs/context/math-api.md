# Context: mathematics and public contracts

Read [architecture](../architecture/overview.md) and [ADR-0001](../architecture/decisions/ADR-0001-baseline-decisions.md). Inspect real producers/consumers before introducing an abstraction.

Distinguish Function, Space, Ansatz, Operator, Problem, Scheme and Solver. Keep `parameters` general; finite-element coefficients and neural weights are specific representations. Native arrays are carriers, not solutions; no speculative universal Tensor wrapper. Optional derivative/adjoint/JIT/GPU capabilities must be declared and tested separately.

Keep Solution, execution report, validation report and run record distinct. An execution success with unknown reference error is legitimate; an executed but inaccurate output fails its stated quality criterion, not necessarily the algorithm's execution status. No duplicate status ownership in Solution.

Specify coordinate/batch/field axes, dtype/device, boundary/out-of-domain behavior, array ownership, failure handling and serialization scope in the tested API proposal. Use protocols/generics or simple descriptions to avoid importing concrete meshes/frameworks into core contracts. Do not force algebraic solves, PDE solves, time steps and neural inference into one signature.

Verification: classical producer plus a second producer/stub through the relevant contract, invalid inputs, shape/dtype behavior, public imports, statuses, aliasing/lifetime where relevant. An abstraction only needed by one implementation can remain private; do not force every internal helper through two producers.
