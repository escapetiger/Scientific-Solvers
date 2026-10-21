# Heat Benchmark v1: heat conduction

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- ID / revision: `heat-two-mode` / 1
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

On Omega=(0,1)^2 and 0<=t<=T=0.25, solve u_t-kappa*Delta(u)=0,
u=0 on the boundary, u(x,y,0)=A*(phi_11+beta*phi_21), where
phi_mn=sin(m*pi*x)*sin(n*pi*y). Independent ID inputs:
kappa in [0.01,0.1], A in [0.5,1.5], beta in [-0.25,0.25].
Proposed output times are 0,0.0625,0.125,0.25. Reference:
u=A*(exp(-2*kappa*pi^2*t)*phi_11
+ beta*exp(-5*kappa*pi^2*t)*phi_21).
The initial data match the homogeneous boundary. The continuous L2 norm is
A/2*sqrt(exp(-4*kappa*pi^2*t)+beta^2*exp(-10*kappa*pi^2*t)).
Check the PDE/initial/boundary identities and decay of energy; references are
analytic, not a heat solution interpolated into the same trial space.

## Proposed numerical verification

Primary labels are continuous analytic references with explicitly declared
sampling/reconstruction. Proposed classical adapter after approval: DOLFINx
P1 with backward Euler, mass+dt*kappa*stiffness, exact output-time alignment,
positive PETSc reason at every step. Reuse matrices/preconditioner where valid;
record setup/step/assessment times and factorization reuse separately.
Candidate CG/Jacobi tolerances match Poisson initially, but must be verified
for transient accumulation rather than assumed sufficient.

Separate space and time error: four grids 8/16/32/64 with dt small enough that
halving it changes L2 error by less than 10% of spatial error; four time-step
counts 16/32/64/128 on a spatially resolved field (spatial contribution below
10% of temporal error). Require last-two spatial rates [1.7,2.3] and temporal
rates [0.8,1.2]; increase bounded diagnostic resolution or report an inconclusive
rate if the dominance condition fails. Do not claim an order from a mixed-error
plateau. Use continuous P1 L2 per checkpoint, degree-8/12 comparison <=1e-10,
boundary max <=1e-10, finite states and non-increasing discrete energy.
Mid-trajectory failure makes execution unsuccessful and final artifact absent;
partial diagnostic checkpoints are separately labelled, never final solutions.

Backward Euler is a proposed familiar initial method, not a claim that a heat
adapter already exists. See the author's [FEniCSx heat tutorial](https://jsdokken.com/dolfinx-tutorial/chapter2/heat_equation.html)
for the mass/stiffness formulation; current-version compatibility still needs
the bounded native test below and broader verification before freeze.

### Smallest native entry test, now executed

Use the existing serial real-float64 DOLFINx 0.11.0 environment, one parameter
point (kappa=0.1,A=1,beta=0.25), one 16x16 triangular P1 mesh and 32/64
backward-Euler steps to T=0.25. Initialize by nodal interpolation with zero
boundary DOFs. Assemble (M+dt*kappa*K)u_new=M*u_old, with CG/Jacobi,
rtol=1e-12,atol=1e-14,max_iterations=1000. Reassemble through LinearProblem
at each step; no matrix/preconditioner reuse acceleration is claimed.

Predeclared entry checks: finite fields, positive KSP reason on every step,
boundary max <=1e-10, all four requested checkpoints reached, continuous
relative L2 <0.03, degree-8/12 agreement <=1e-10, analytic reference squared
norm agreement <=1e-12, and dt-pair final field difference <0.01 relative to
the continuous reference norm. The 3%/1% bounds are diagnostic gates, not a
benchmark/reference accuracy certificate. Force max_iterations=1 for one
additional first step: require FAILED, negative reason and no final candidate.
The outer process cap is 60 s; this is not a timeout service.

Problem-specific check: E=integral(u_h^2) must not increase (slack 1e-12).
Check the discrete backward-Euler energy identity at every successful step:
E_new-E_old+integral((u_new-u_old)^2)
+2*dt*kappa*integral(abs(grad(u_new))^2)=0, absolute residual <=1e-10.
Homogeneous Dirichlet heat flow does not conserve total heat/mass; mass
constancy is not a valid acceptance gate here. For shifted ambient boundaries
apply energy diagnostics to u-b. A future balance tolerance must account for
algebraic error and units if the nondimensional scale changes.

Actual command (exit 0), after creating a new ignored output directory:

```sh
(set -C; timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_feasibility.py > .local/t004-heat-01/feasibility.json)
```

| Steps | e_rel at t=0 | t=0.0625 | t=0.125 | t=0.25 |
|---|---|---|---|---|
| 32 | 0.00887709002918 | 0.00903284758852 | 0.00915028699999 | 0.00939076491861 |
| 64 | 0.00887709002918 | 0.00960373344682 | 0.01019795819858 | 0.0112609502036 |

All steps converged (minimum reason 2; max iterations 13/11); boundary maxima
were zero. E fell from 0.261945201803 to 0.0930967946731 / 0.0927166499657;
maximum energy-identity residual was 1.687e-15. Quadrature differences were
below 6e-15. Final dt-pair discrepancy was 0.00233204689610. The forced failure
returned reason -3 after one iteration at step 1, with final_candidate=null.

Halving dt increased continuous-reference error on this fixed coarse mesh:
spatial and temporal errors can offset each other. Two mixed-error trajectories
cannot establish first-order time convergence or a spatial reference bound.
At the entry-test handoff the outstanding work was independent four-resolution
space/time studies, parameter corners, and checkpoint failure handling in any
eventual adapter; the readiness study below updates the first item. The successful native entry check supplements
the earlier modal and interpolation evidence; it does not replace either or
promote those earlier results to FEM convergence.

## OOD and actual feasibility

Separate shifts: kappa in [0.15,0.2]; nonzero constant boundary/ambient b in
[0.25,0.5] with both initial condition and reference shifted by b; rectangles
(0,L)x(0,1), L in [1.25,1.5], using x/L and decay exponents
kappa*pi^2*((m/L)^2+n^2). Energy/decay diagnostics apply to u-b for ambient
shifts; report fluctuation error as a secondary diagnostic so the offset does
not conceal dynamics. No variable-conductivity or nonsmooth-data claim.

The actual diagnostic used kappa=0.1,A=1,beta=0.25,T=0.25. Backward Euler
in the exactly closed two-mode sine subspace had temporal errors
0.00923504,0.00466428,0.00234406,0.00117504 and rates
0.985465,0.992646,0.996301. This is a spectral/modal experiment, not a native
heat FEM solve. P1 interpolation of the continuous reference on four grids
had errors 0.0321033,0.00810392,0.00203089,0.000508031 and last-two rates
1.996505,1.999126. This verifies representation error, not FEM spatial error.
The independent modal norm 0.307411836806 matched integrated normalization
within 1e-12; maximum degree-8/12 relative-error difference was 1.466e-11.

All heat diagnostics took 0.843662 s in one run. Four 64-grid float64 nodal
frames require 135,200 value bytes, before geometry/metadata. Exact two-mode
label evaluation is O(number of nodes * checkpoints); modal stepping is
O(2*steps). Neither predicts native heat-solver throughput. After approval,
limit initial native feasibility to two parameter points, n<=32, <=128 time
steps each, and <=60 s total wall time; reference-generation batch sizes await
that measurement. The owner subsequently authorized the native entry probe
above: it took 11.682855 s in total including lazy imports/JIT/checks and the
forced failure. The second 64-step trajectory took 0.768041 s: setup 0.662141 s,
evolution/checks 0.102736 s; timers are nested and must not be summed twice.
The first 32-step trajectory took 5.878493 s excluding its earlier imports.
These are n=16 timings, not n=64 costs or steady-state throughput. At that
entry-test handoff OOD, mid-trajectory failure, parameter corners and independent
native convergence were NOT RUN; the subsequent refinement below updates only
the last item at one parameter point. No dataset generation is approved by
these measurements.

## Capped native space-time readiness study

The owner subsequently authorized a bounded refinement study at the same
single parameter point. `scripts/t004_heat_refinement.py` assembles native
consistent P1 mass/stiffness matrices, applies zero Dirichlet constraints to
M+dt*kappa*K and the RHS, reuses the matrix/KSP within each trajectory, and
checks finite output, positive KSP reasons, boundary values and discrete energy
balance at every step. UFL continuous-reference measurements at all three
positive checkpoints agree between degree 8 and 12 within 1e-10. This matrix
reuse experiment is separate from the earlier reassembling entry script.

Spatial study: n=8/16/32/64 with M=2048 and 4096 on each mesh. Require the
L2 distance between time resolutions divided by continuous reference norm to
be <=10% of the M=4096 continuous error on each mesh; retain the last-two
[1.7,2.3] spatial rate gate. Results at T=0.25:

| n | Continuous relative L2, M=4096 | dt-pair difference / fine error |
|---|---|---|
| 8 | 0.0518607178985 | 0.0007233 |
| 16 | 0.0132654543145 | 0.0027888 |
| 32 | 0.00331284424285 | 0.0111245 |
| 64 | 0.000805218883928 | 0.0457240 |

Spatial rates 1.96696809,2.00153181,2.04061746 pass. Maximum measured
time-step contribution is 4.573%, below 10%. This is an empirical temporal
contamination check, not a rigorous error bound.

Temporal study: fixed n=64, M=16/32/64/128, comparing each native field to
2*u_4096-u_2048 at the same spatial discretization. Independent earlier
extrapolate 2*u_2048-u_1024 differs from this reference by relative L2
1.8410e-8, well below 10% of the smallest temporal error. Relative errors to
the extrapolated reference are 0.00924474357478,0.00466918418023,
0.00234652251297,0.00117627114602; rates
0.98546281,0.99264620,0.99630364 pass [0.8,1.2]. Extrapolation discrepancy
is an observed uncertainty estimate, not certified semigroup accuracy.

This explicitly isolates native time error on one fixed mesh. The original
alternative criterion (spatial error <10% of temporal error against the
continuous reference) was not established here; mixed continuous errors still
must not be fitted to a temporal order. The owner accepts fixed-space
extrapolation as evidence of temporal-discretization behavior only, under the
bounded v1 approval. This does not establish or replace the original
continuous-reference temporal-dominance condition.

Final command, exit 0, under a 60 s cap:

```sh
(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_refinement.py > .local/t004-readiness-01/heat-final.json)
```

Whole-process wall time was 9.72 s, study timer excluding imports 5.136833 s.
Minimum KSP reason was 2, maximum boundary value zero and maximum energy
balance residual 1.295e-15. An earlier successful `heat.json` probe took
12.22 s; source review then replaced a defensive norm clamp with an explicit
finite/nonnegative assertion, and the final guarded rerun reproduced every
reported error/rate exactly. Neither output was overwritten. These are local
single-run timings, not full parameter/OOD throughput or a packaged heat API.
Parameter corners, heat OOD and mid-trajectory failure remain unverified.

## Executed work package B: extremes, OOD and failures

The earlier gaps above are now partly addressed by an isolated native probe,
not a public transient API. At n=16,M=128 it checked all eight ID corners of
(A,kappa,beta), conductivity OOD kappa=0.15/0.2, ambient b=0.25/0.5 and
rectangles L=1.25/1.5. Constant ambient shifts evolve w=u-b, with physical
output/reference u=b+w and energy diagnostics on w. All four checkpoints,
boundary, energy, positive KSP and degree-8/12 gates pass.

For every selected equation UFL differentiation checks
u_ref,t-kappa*Delta(u_ref)=0; observed residual L2 <=3.163e-16. The independent
norm identity includes offset and geometry:
norm^2=L*(b^2+8*b*a1/pi^2+(a1^2+a2^2)/4), where a1/a2 are the decaying
modal amplitudes. Coarse maximum final relative L2 is 0.01344724404.
This n=16 diagnostic resolution is not admitted as meeting the reference
budget throughout the range. Four selected n=32,M=512 checks instead give:

| Selected point | Maximum checkpoint relative L2 | Proposed reference budget |
|---|---|---|
| ID kappa=0.1,A=1.5,beta=-0.25 | 0.003087155344 | 0.005 |
| ID kappa=0.01,A=0.5,beta=0.25 | 0.002366946919 | 0.005 |
| OOD kappa=0.2 | 0.003390387457 | 0.01 |
| OOD L=1.5,kappa=0.1 | 0.003001119927 | 0.01 |

Ambient final errors against full u are 0.00711509 / 0.00489980 for
b=0.25/0.5, while both fluctuation-relative errors are 0.01226288. Both
measurements are recorded so the offset cannot conceal dynamic error.
All observed boundary errors were zero.

Two actual failures at step 65 return reason -3, no final field, and three
partial diagnostic checkpoints: one base case and one combined kappa=0.2,L=1.5
failure-stress case. The combined case tests failure handling only and is not
introduced as a single-axis OOD population. Partial trajectories are not labels.

Report `.local/t004-final-02/heat-reference.json`, exit 0 under 60 s cap,
3.00 s process wall, 197,184 KiB external peak RSS. The fixed-space extrapolate
from the earlier study remains a temporal-discretization diagnostic, never the
continuous-PDE truth used here. All accuracy measurements here use the analytic
continuous solution. Finite selected-case checks do not certify the whole range,
all observation histories, heterogeneous media or native timeout/cancellation.
