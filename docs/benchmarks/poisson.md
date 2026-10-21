# Poisson Benchmark v1: parameterized Poisson

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- ID / revision: `poisson-two-mode` / 1
- Shared rules: [assessment and evidence](README.md), [splits/manifest](dataset-protocol.md)

## Owner approval and scope (2026-10-21)

The owner explicitly approved this v1 specification for the documented bounded
research and development scope: ACCEPT WITH EXPLICIT LIMITATIONS. Approval
preserves the reviewed equations, parameter ranges, OOD rules, thresholds and
split semantics; it does not authorize a full production dataset or training.
Earlier proposal/pending-approval wording below records pre-acceptance history;
this section governs the current v1 approval status.

Heat's fixed-mesh extrapolated reference establishes temporal-discretization
behavior, not the original continuous-reference temporal-dominance condition.
That condition remains unverified. Access controls provide workflow-role
isolation, not filesystem or hostile-process isolation. Population-wide label
accuracy, full-pool generation cost, sealed final-reference storage, learned
calibration, multi-rank MPI and GPU remain unverified or deferred. Remote CI
remains NOT RUN. Existing numerical evidence is local serial real-float64 only.

## Continuous problem

On Omega=(0,1)^2, solve -div(kappa*grad(u))=f with u=0 on the whole boundary.
Let phi_mn=sin(m*pi*x)*sin(n*pi*y). Prescribe
f=A*pi^2*(2*phi_11+5*beta*phi_21), with independent inputs
kappa in [0.5,2], A in [0.5,1.5], beta in [-0.25,0.25].
The continuous reference is u=(A/kappa)*(phi_11+beta*phi_21).
Forcing does not scale with kappa: changing conductivity changes the solution.
No initial condition applies. Positive bounded kappa and full Dirichlet data
give a coercive problem. The exact norm is
(A/kappa)*sqrt(1+beta^2)/2. Input forcing is legitimate query data;
reference solution values/errors are offline-only.

## Reference and numerical requirements

Poisson is the first formal benchmark candidate and the first implementation
increment after owner approval; this proposed parameterized protocol is not
already frozen by T002 acceptance. Verified scope is the original unit-square
A=kappa=1,beta=b=0 problem. The later work-package checks below add selected
parameter corners, nonzero boundaries and rectangle/OOD cases; they do not
establish uniform accuracy over the parameter domain. Heat/transport do not delay preserving
this existing regression baseline or justify weakening it.

Keep the analytic formula as primary reference and record its formula revision.
Check the PDE by symbolic differentiation of the two modes, zero boundary
trace, norm identity and independent integration. Runtime candidates should
use a new bounded parameterized adapter after approval; the current
PoissonProblem/solve_poisson signature and default behavior must stay intact.
No claim that the existing API already accepts A, beta or kappa is made.

Proposed native candidate: DOLFINx P1 triangles, four grids 8/16/32/64, CG/Jacobi
with existing rtol=1e-12, atol=1e-14, max_iterations=1000 and positive KSP reason.
Use continuous P1 L2 integration, degree 8 compared with 12; lower quadrature
must agree within 1e-10 absolute in relative error at every verification point.
Require decreasing errors and last two spatial rates in [1.7,2.3], boundary
max <=1e-10; inspect parameter-domain corners before freezing data resolution.
Keep T002's exact regression gate unchanged: at least four increasing meshes,
positive finite strictly decreasing errors and last two rates in [1.7,2.3];
the established grid sequence is 8/16/32/64. Single-solve boundary PASS remains
a boundary criterion, not a continuous-L2 or convergence certificate. Record
KSP reason/iterations and continuous absolute/relative L2 independently; the
norm and near-zero policy are defined in the common specification.
Algebraic-tolerance tightening must change reported relative error by less
than 1e-10 at the selected pilot resolution. This extra check is pending.
Non-convergence/non-finite fields yield FAILED and no final field; a finite
boundary-invalid field retains successful execution with failed validation.

## Proposed OOD and limits

Separate populations, one shift at a time: parameter extrapolation
kappa in [0.25,0.4] or [2.5,3]; boundary shift u=b on the whole boundary,
b in [0.25,0.5], reference b+u_base; same-topology rectangle (0,L)x(0,1),
L in [1.25,1.5]. For the rectangle replace x by x/L and the forcing coefficients
2,5 by L^-2+1,4*L^-2+1. Reference remains (A/kappa)*(phi_11+beta*phi_21).
The existing unit-square evaluator must not silently evaluate rectangle fields:
a separately tested physical-coordinate mapping/Jacobian is required.
Spatially varying kappa is not part of this first proposal.

## Actual feasibility and cost

The development diagnostic exercised only A=kappa=1, beta=0, L=1, b=0 using
the unchanged native generator. Relative L2 errors on 8/16/32/64 were
0.0422655469491, 0.0107548700200, 0.00270087249710, 0.000675984669674;
rates 1.97449203,1.99349265,1.99836310 pass. These are the T003 evaluator's
measurements; rounding differs slightly from legacy UFL values without changing
the legacy API/gate. Parameterized/OOD solves were NOT RUN at this initial
handoff; the subsequent work package below supplies actual selected-case evidence.

A 64-grid scalar float64 field has 4,225 nodes (33,800 value bytes), before
coordinates/connectivity and metadata. Analytic reference evaluation costs
O(N) per instance. One measured 64-grid solve plus assessment took 0.187217 s
after initial native setup. Propose an initial approved fixture batch of at
most eight parameter points, n<=64 and <=60 s total wall time; no automatic
resolution escalation. These are ceilings for a future run, not measured
eight-case throughput or authorization to generate a dataset now.

## Readiness audit: smallest outstanding checks

The proposed ranges are mathematically consistent: constant kappa is positive
through ID and both extrapolation branches; bounded smooth forcing and full
Dirichlet conditions remain coercive. Even A=0.5,kappa=3 gives reference norm
at least 1/12, well above the 1e-12 floor. This is an analytic range audit,
not native parameter/OOD evidence. The two-mode family is low rank.

Before freezing the expanded benchmark, the smallest explicit numerical matrix
is the eight ID corners of (A,kappa,beta) at n=32, with four-grid studies at
beta=-0.25/+0.25,A=kappa=1 in addition to the existing beta=0 baseline.
Then, in separate capped batches, check four kappa-OOD endpoints at n=32,
two boundary endpoints b=0.25/0.5 at n=32 (also refine b=0.5 on four grids),
and two geometry endpoints L=1.25/1.5 on four grids, otherwise fixing
A=1,kappa=1,beta=0.25. Reuse duplicate configurations rather than repeating
them. The existing convergence criterion applies to each refinement study.
This is a boundary/corner audit, not exhaustive uniform accuracy over a
continuous parameter domain.
Exploit amplitude/constant-conductivity scaling as an independent cross-check,
not as a substitute for assembling the intended parameter inputs correctly.

Check forcing/reference identities, continuous norm and degree-8/12 agreement.
For b!=0 the boundary criterion is max(abs(u_h-b))<=1e-10; do not pass b to
the legacy zero-boundary validator or reinterpret its report. For rectangles,
use physical area L and x/L modes: forcing coefficients L^-2+1 and 4*L^-2+1,
reference norm sqrt(L)*(A/kappa)*sqrt(1+beta^2)/2. A pullback implementation
must agree with direct physical-domain UFL assessment, including determinant L.
The current unit-square P1 validator/evaluator is not a rectangle API.

Tighten rtol/atol from 1e-12/1e-14 to 1e-13/1e-15 on two representative
extreme-scale cases and require relative-error change <1e-10; verify KSP status
and invalid conductivity handling. Preserve all T002 regression tests/gates.
The initial readiness pass only audited these definitions. The following native
work package executes the selected matrix; analytic-only fixtures are separate.

## Executed work package A (specification still Proposed)

`scripts/t004_final_numerics.py poisson` uses the isolated offline functions
in `scripts/t004_reference_solvers.py`, preserving the package's original API.
It verified 35 distinct nominal successful configurations: eight ID corners,
four conductivity-OOD endpoints, two boundary endpoints, five four-grid studies
(beta signs, b=0.5 and both rectangle widths), and extreme-scale base solves
for two tightened-tolerance comparisons, with duplicate configurations reused.
Two additional tightened solves changed relative error by at most 2.087e-16.

For each equation the independently written forcing coefficients are checked
against -div(kappa*grad(u_ref)) by UFL differentiation and continuous integration.
The normalized residual is <=1.615e-16. Analytic reference norm, including
boundary offset and rectangle area, agrees with physical-domain integration:
norm^2=L*(b^2+8*b*A/(kappa*pi^2)+(A/kappa)^2*(1+beta^2)/4).
Boundary max(abs(u_h-b)) <=1.166e-15; degree-8/12 relative-error difference
<=1.036e-12. All nominal KSP reasons are positive. These checks validate the
declared constant-coefficient parameterized equations, not only the old point.

| Four-grid case | Relative L2 at n=8 / n=64 | Last-two rates |
|---|---|---|
| beta=-0.25 | 0.04673064 / 0.0007514762 | 1.991945,1.997971 |
| beta=+0.25 | 0.04673064 / 0.0007514762 | 1.991945,1.997971 |
| b=0.5 | 0.02509734 / 0.0004035907 | 1.991945,1.997971 |
| L=1.25 | 0.04697990 / 0.0007556900 | 1.991872,1.997953 |
| L=1.5 | 0.04724950 / 0.0007603516 | 1.991749,1.997921 |

The existing decreasing-error/[1.7,2.3] gate passes all five studies. A real
one-iteration solve returns FAILED, reason -3, with no candidate; kappa=0
is rejected. Final report `.local/t004-final-02/poisson.json`, exit 0 under
90 s cap, 3.40 s process wall and 198,300 KiB external peak RSS. No pool was
generated. These are selected tests, not certified all-parameter error bounds,
variable-conductivity support or a shared rectangle API. Direct physical UFL
assessment is verified; a reusable mapped core evaluator remains unimplemented.
