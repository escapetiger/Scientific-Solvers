# Heat Benchmark v1: heat conduction

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- ID / revision: `heat-two-mode` / 1
- Shared rules: [assessment and evidence](README.md), [splits/manifest](dataset-protocol.md)

See the [shared approval and limitations](README.md) for scope.

## Continuous problem

On Omega=(0,1)^2 and 0<=t<=T=0.25, solve u_t-kappa*Delta(u)=0,
u=0 on the boundary, u(x,y,0)=A*(phi_11+beta*phi_21), where
phi_mn=sin(m*pi*x)*sin(n*pi*y). Independent ID inputs:
kappa in [0.01,0.1], A in [0.5,1.5], beta in [-0.25,0.25].
Output times are 0,0.0625,0.125,0.25. Reference:
u=A*(exp(-2*kappa*pi^2*t)*phi_11
+ beta*exp(-5*kappa*pi^2*t)*phi_21).
The initial data match the homogeneous boundary. The continuous L2 norm is
A/2*sqrt(exp(-4*kappa*pi^2*t)+beta^2*exp(-10*kappa*pi^2*t)).
Check the PDE/initial/boundary identities and decay of energy; references are
analytic, not a heat solution interpolated into the same trial space.

## Numerical verification

Primary labels are continuous analytic references with explicitly declared
sampling/reconstruction. The classical method uses DOLFINx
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

Use the [backward Euler formulation](https://jsdokken.com/dolfinx-tutorial/chapter2/heat_equation.html) with the nodal initial projection, zero boundary DOFs and CG/Jacobi (rtol=1e-12, atol=1e-14, max_iterations=1000). A one-iteration failure must report a negative reason and no final candidate.

For the n=16, 32/64-step entry diagnostic at kappa=0.1, A=1 and beta=0.25,
retain the four-checkpoint relative error limit <0.03, analytic squared norm
agreement <=1e-12 and final field difference <0.01 relative to the continuous
reference norm. These diagnostic thresholds do not replace label admission.

Problem-specific check: E=integral(u_h^2) must not increase (slack 1e-12).
Check the discrete backward-Euler energy identity at every successful step:
E_new-E_old+integral((u_new-u_old)^2)
+2*dt*kappa*integral(abs(grad(u_new))^2)=0, absolute residual <=1e-10.
Homogeneous Dirichlet heat flow does not conserve total heat/mass; mass
constancy is not a valid acceptance gate here. For shifted ambient boundaries
apply energy diagnostics to u-b. A future balance tolerance must account for
algebraic error and units if the nondimensional scale changes.

## OOD

Separate shifts: kappa in [0.15,0.2]; nonzero constant boundary/ambient b in
[0.25,0.5] with both initial condition and reference shifted by b; rectangles
(0,L)x(0,1), L in [1.25,1.5], using x/L and decay exponents
kappa*pi^2*((m/L)^2+n^2). Energy/decay diagnostics apply to u-b for ambient
shifts; report fluctuation error as a secondary diagnostic so the offset does
not conceal dynamics. No variable-conductivity or nonsmooth-data claim.

## Native refinement evidence

At kappa=0.1, A=1, beta=0.25, the native study in
`scripts/t004_heat_refinement.py` assembles
consistent P1 mass/stiffness matrices, applies zero Dirichlet constraints to
M+dt*kappa*K and the RHS, reuses the matrix/KSP within each trajectory, and
checks finite output, positive KSP reasons, boundary values and discrete energy
balance at every step. UFL continuous-reference measurements at all three
positive checkpoints agree between degree 8 and 12 within 1e-10.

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

The guarded study used 9.72 s wall time. The minimum KSP reason was 2, the maximum boundary value was zero and the maximum energy balance residual was 1.295e-15.

## Parameter, OOD and failure checks

At n=16,M=128 the native diagnostic checked all eight ID corners of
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

| Selected point | Maximum checkpoint relative L2 | Reference budget |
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
