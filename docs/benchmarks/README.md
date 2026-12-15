# Benchmark specifications v1

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- Protocol: `t004-pilot-v1`
- Scope: documented research/development benchmarks and bounded reproducible
  dataset pipeline; no full production dataset, sealed final tests or training.

Read the approved v1 [Poisson](poisson.md), [heat](heat.md),
[transport](transport.md) and [dataset protocol](dataset-protocol.md) together.
They implement the three-class requirement without treating success on one
class as evidence for the others. Each is a deliberately low-dimensional,
smooth manufactured family. They are suitable for verification and initial
data plumbing, but too simple to establish general neural-operator capability,
heterogeneous-media performance or broad speedups.

## Owner approval and scope (2026-10-21)

The owner explicitly approved this v1 specification for the documented bounded
research and development scope: ACCEPT WITH EXPLICIT LIMITATIONS. Approval
preserves the reviewed equations, parameter ranges, OOD rules, thresholds and
split semantics; it does not authorize a full production dataset or training.
The approval includes the concrete dataset schema. Confirm production counts and final label access separately. Assign a new protocol revision before changing scientific semantics. Do not redefine targets after seeing outcomes.

The native checks used serial real-float64 arithmetic. Heat extrapolation on one mesh measures temporal discretization only. The reader enforces workflow roles, without operating-system isolation. Results do not certify population-wide label quality, reliability or speed.

## Shared assessment and reference policy

Use nondimensional quantities and serial CPU float64. Store geometry, physical
parameters, boundary/initial conditions, representation and observation times.
Never identify nodal RMSE or cell-average RMSE as continuous L2 error.

Precisely, E_abs(t)=sqrt(integral_Omega((u_h-u_ref)^2)),
N_ref(t)=sqrt(integral_Omega(u_ref^2)), E_rel(t)=E_abs(t)/N_ref(t).
Integrate P1 triangle fields with the physical absolute determinant and
reference-triangle weights summing to 1/2; integrate transport's piecewise
constant field per physical cell with the mapped h/2 factor. OOD rectangles
require the physical L factor (and period L for transport), never a silent
unit-domain evaluation. Analytic sampled labels still incur the chosen
representation's interpolation/reconstruction error.

For each observation time, report absolute spatial L2 error, reference L2 norm
and relative spatial L2 error. Use a declared norm floor 1e-12: at or below it,
the relative measurement is absent and UNVERIFIED; keep a finite absolute
measurement separately. No denominator clamping. Missing references also give
UNVERIFIED, while malformed/non-finite numerical data are rejected. Execution
and validation stay separate; a failed execution has no final candidate.

For transients, report every prescribed time including initial projection,
the maximum relative error over positive observation times, and a trapezoidal
time-weighted error ratio sqrt(sum(w_t*error_L2(t)^2) /
sum(w_t*reference_L2(t)^2)). This is a discrete checkpoint statistic, not a
continuous space-time integral. If any required time fails or is unavailable,
the trajectory cannot receive an all-times accuracy PASS. Report failure and
UNVERIFIED fractions, successful-case error summaries and total attempted-case
counts together; never silently drop failures from latency/quality results.

For times [0,0.0625,0.125,0.25], trapezoidal weights are
[0.03125,0.0625,0.09375,0.0625], summing to T=0.25. For the checkpoint ratio,
declare UNVERIFIED if sqrt(sum(w_t*N_ref(t)^2)/T)<=1e-12. The primary transient
quality gate uses max E_rel over the three positive times; initial projection
and the weighted ratio are separately reported diagnostics. All required
checkpoints must be available; any exceeded finite criterion yields FAIL,
otherwise missing required metrics yield UNVERIFIED, and only fully available
passing criteria yield PASS. Unsuccessful execution never receives accuracy
PASS.

The source-based 5% ID / 10% agreed-OOD figures are proposed final-system
targets under this norm/checkpoint protocol, not current dataset/reference
certificates. Development reference checks: analytic point/cell-average formulas
agree with independent calculations within 1e-12 absolute on the small bounded
pilot; metric quadrature agrees with a higher rule within 1e-10 absolute in
relative error. A sampled representation's interpolation/reconstruction error
is measured separately and is not declared zero because samples are exact.
Before numerical references replace analytic ones, establish reference error
below 0.5% ID / 1% OOD, independent space/time/algebraic refinement, and a
reference-error budget smaller than the final-system target. Agree final test conditions separately under [S14](../tasks/solo-work.md#s14).

## Evidence and reuse

Each problem card records its refinement and failure checks. The [dataset protocol](dataset-protocol.md) specifies grouping, label admission, access boundaries, resource caps and storage. The [commands](../COMMANDS.md) use the retained reference implementations.

The generator embeds the Markdown specifications in its source bundle. Editorial revisions therefore change future bundle hashes. Preserve existing catalogs and their embedded specification snapshots. Compare scientific semantics separately from provenance and timing. Exclude all previously exposed development groups from new final tests.
