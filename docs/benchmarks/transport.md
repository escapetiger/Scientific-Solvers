# 1D Periodic Transport Benchmark v1: linear transport

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- ID / revision: `transport-periodic-smooth` / 1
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

## Continuous problem and reference

This scalar one-dimensional equation is hyperbolic: disturbances propagate
along characteristics at finite speed c. Periodicity permits an exact smooth
reference and isolates propagation, phase error, numerical diffusion and
conservation from inflow-boundary choices. It is appropriate for the first
hyperbolic verification/data-plumbing benchmark, pending owner approval of 1D
scope; it does not demonstrate multidimensional transport or complex boundary
handling. Periodic interval-length changes preserve topology, not obstacles or
general geometry changes.

On the periodic interval [0,1), solve u_t+c*u_x=0 for 0<=t<=T=0.25.
ID parameters: c in [-1.25,-0.5] union [0.5,1.25], A in [0.5,1.5],
beta in [-0.25,0.25], phase phi in [0,1). Initial condition
u_0(x)=A*(sin(2*pi*(x-phi))+beta*sin(4*pi*(x-phi))).
Use periodic trace equality, not independent inflow/outflow Dirichlet values.
The exact continuous reference is u(x,t)=u_0((x-c*t) mod 1).
Output at t=0,0.0625,0.125,0.25. Exact mass is zero and continuous
L2 norm is A*sqrt((1+beta^2)/2), independent of time.

Positive and negative velocities are both ID, balanced within every split;
reversing sign tests the upstream stencil and periodic wrapping, not OOD
generalization. Record errors/conservation by sign as well as the combined
summary. Speed zero is excluded to avoid a stationary task. The parameter OOD
population changes magnitude, retaining both signs and the ID waveform;
condition OOD changes the waveform; geometry OOD changes period length only.
Never merge the three OOD results into one unnamed population.

Proposed representation: uniform finite-volume cell averages plus edges,
interpreted as a piecewise constant candidate for continuous error integration.
Analytic reference cell averages multiply each Fourier mode by sinc(m/N)
(NumPy's normalized sinc); starting from center samples introduces a different
initial projection error. Compare candidate reconstruction to the continuous
shifted reference, not just its cell averages. Record projected-average errors
separately if useful. The existing 2D P1 Solution/evaluator does not represent
this field; do not force it into fake triangles or change accepted contracts.

## Proposed discretization and accuracy requirements

Initial numerical diagnostic: conservative first-order upwind finite volumes,
forward Euler with 0<abs(c)*dt/h<=0.5, upstream direction matching sign(c).
Choose a step count divisible by four and satisfying CFL so all output times
are reached exactly. On N=64/128/256/512 expect first order along dt proportional
to h; require decreasing errors and last-two rates [0.8,1.2] on smooth data.
This joint refinement does not separate spatial and temporal contributions.
Before a production numerical baseline, also compare a semi-discrete Fourier
amplification solution to exact continuous transport (space) and refine Euler
time steps against that semi-discrete solution (time), both expecting order 1.
Those independent studies are pending. Do not use upwind as ground-truth labels.

Precisely, for wave number theta=2*pi*m/N the semi-discrete upwind eigenvalue
is lambda_h=-(abs(c)/h)*(1-exp(-i*sign(c)*theta)). Compare its exp(T*lambda_h)
evolution, reconstructed as the declared piecewise constant field, to the
continuous reference for spatial error. At fixed N, compare Euler's
(1+dt*lambda_h)^M to exp(T*lambda_h) for time error, using discrete L2 over the
same cells to avoid a reconstruction floor. Include both Fourier modes and
both signs. These are proposed independent tests, not additional runs here.

Integrate continuous L2 using 8-point Gauss-Legendre per cell and compare with
12-point results, agreement <=1e-10 in relative error. Include h/2 when mapping
[-1,1] weights into physical cells. Verify mass drift <=1e-12 at diagnostic
scales, non-increasing discrete L2, finite output, both signs of c, periodic
wrapping and exact observation-time metadata. The diagnostic's quadrature
uses [NumPy leggauss](https://numpy.org/doc/2.1/reference/generated/numpy.polynomial.legendre.leggauss.html);
smooth trigonometric integration still requires an empirical higher-rule check.
Invalid CFL/geometry/time input is rejected; non-finite evolution is execution
failure with no final candidate. Periodicity is not a generic inflow validator.

Conservation metrics are M_h(t)=h*sum_j(u_j(t)) and
E_h(t)=h*sum_j(u_j(t)^2). Report max_t abs(M_h(t)-M_h(0)), plus E_h(t)/E_h(0)
and continuous-reference error at every checkpoint. Mass should be conserved;
upwind's discrete L2 should be non-increasing, not exactly conserved. The exact
continuous flow conserves both mass and L2. Numerical L2 loss measures diffusion
and must not be mistaken for physical damping.

## OOD, evidence and cost

Separate shifts: abs(c) in [1.5,2] with balanced signs; initial-profile shift
adds gamma*sin(6*pi*(x-phi)), gamma in [0.25,0.5]; periodic intervals [0,L),
L in [1.25,1.5], replace x-phi by x/L-phi and characteristic phase by c*t/L.
The initial-profile shift is the hyperbolic condition shift; periodic boundary
type stays fixed. Inflow boundaries, discontinuous profiles, limiters, shocks
and two-dimensional transport require separate specifications and tests.

Actual feasibility used c=+/-1,A=1,beta=0.25,phi=0.125. Continuous L2 errors
for positive speed were 0.0590905,0.0300531,0.0151587,0.00761306;
rates 0.975411,0.987369,0.993596. Negative-speed errors agreed to roundoff.
Mass drift <=3.166e-17; discrete L2 did not increase; 8/12-point quadrature
differed by <=1.284e-16. Only final time was assessed in this diagnostic;
full checkpoint and parameter/OOD coverage remain pending.

All eight direction/grid cases took 0.013725 s in one local run. Work scales
as O(N*ceil(abs(c)*T*N/0.5)); four N=512 float64 frames require 16,384
value bytes. Analytic cell-average labels cost O(N*checkpoints). Propose no
more than eight development trajectories at N<=512, T<=0.25 and <=10 s total
for the next approved fixture experiment. These are ceilings, not permission
for a production dataset or a speedup claim.

## Minimal independent refinement matrix (initial design)

Fix A=1,beta=0.25,phi=0.125,T=0.25,L=1 and test c=-1 and +1 separately.
Spatial study: N=64/128/256/512, exact cell-average IC, evolve each Fourier
mode with exp(t*lambda_h) at the four specified checkpoints. Integrate the
piecewise constant field's error against the continuous shifted reference.
There is no time step in this semi-discrete calculation; require decreasing
positive-time errors and last-two spatial rates [0.8,1.2]. Record initial
projection separately, not as a nonzero time-stepping error.

Temporal study: fixed N=64, M=32/64/128/256 to T=0.25, both signs. CFL is
0.5/0.25/0.125/0.0625 and all checkpoints align. Compare Euler cell averages
to the exact semi-discrete evolution on the same cells using
sqrt(h*sum((u_j-u_j_semidiscrete)^2)) / sqrt(h*sum(u_j_semidiscrete^2)).
Require last-two rates [0.8,1.2] at positive checkpoints, excluding t=0's
identical initial state. This avoids conflating reconstruction/spatial error
with temporal error. Keep full continuous-reference errors alongside it.

For both studies verify mass drift <=1e-12, non-increasing numerical L2,
finite data, periodic wrapping, and higher-quadrature agreement <=1e-10.
There are 16 tiny sign/resolution combinations; propose a 5 s wall cap and no
dataset writes for the next approved diagnostic. This current increment only
defined the matrix; the following work package now executes it. Analytic fixture labels do not add transport
solver/refinement evidence or verify the OOD transforms numerically.

## Executed work package B: independent signed refinement

The 16 sign/resolution combinations above now pass at all three positive
checkpoints. Final-time continuous spatial errors for either sign on
N=64/128/256/512 are 0.10122089,0.05274317,0.02694294,0.01361931;
rates 0.940451,0.969077,0.984254. They use exact semi-discrete evolution,
so no Euler time error is mixed into the spatial study. Initial P0 projection
error is reported separately at t=0.

Fixed-N=64 Euler errors against the same-cell semi-discrete solution at
M=32/64/128/256 are 0.05038446,0.02463508,0.01218107,0.00605680;
rates 1.032265,1.016073,1.008013. These are temporal-discretization diagnostics,
not continuous-PDE accuracy certificates. Last-two [0.8,1.2] rates pass at
each positive checkpoint, for c=-1 and +1. Both full continuous and absolute
errors/reference norms are also recorded.

Twelve additional n=128 single-axis OOD checks cover signed speed magnitudes
1.5/2, third-mode gamma=0.25/0.5 and period L=1.25/1.5 for both signs.
Mass drift across all checks <=1.666e-16; discrete L2 never increased and
8/12-point quadrature checks pass. Invalid CFL is rejected. Selected OOD final
continuous errors range from 0.02357014 to 0.07685325. Those coarse n=128
fields are diagnostic candidates, not approved 1%-accurate OOD references.
The continuous characteristic reference and its physical-domain normalization
remain separate from the numerical candidate. No shock/inflow/2D claim.

Final report `.local/t004-final-02/transport-ood.json`, exit 0 under 10 s cap,
0.20 s process wall, 35,492 KiB external peak RSS. Full-pool resolution/accuracy
and cost still require approval; a tiny catalog's selected ID cases use n=1024
and explicit reference-quality admission rather than assuming n=128 suffices.
