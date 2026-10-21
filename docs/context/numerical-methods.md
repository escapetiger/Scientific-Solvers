# Context: classical numerical methods

Identify the continuous PDE, parameter domain, coefficients, boundary/initial conditions, target output and norm before implementation. Inspect the existing scheme/adapter, quadrature, constraints, time integration and solver tolerance. Use [the accepted scope](../project/scope-and-deliverables.md), not an obsolete two-class plan.

The first production-facing integration is FEniCSx. Reuse native mesh/space/assembly/solver facilities; do not rebuild FEM infrastructure for an adapter. An added hand-coded finite-difference baseline requires a task reason, not an automatic detour.

Separate reference error, spatial/time discretization error, algebraic tolerance and neural approximation error. A manufactured-solution convergence check integrates against the continuous analytical expression or a demonstrably more accurate reference, not only its interpolant in the same trial space. Declare quadrature and near-zero norm handling.

Check boundary conditions, non-finite data, convergence/failure status and relevant conservation/stability properties. For time-dependent problems, record observation times and time-step refinement; do not extrapolate a single Poisson success to all PDEs or long-time behavior.

An optional integration may skip in core-only tests, but its dedicated verification job must fail when the required backend is absent. Record the difference between a smoke check, convergence study and benchmark.
