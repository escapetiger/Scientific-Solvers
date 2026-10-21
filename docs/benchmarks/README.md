# T004 benchmark candidates and feasibility

- Status: Proposed; owner approval pending
- Protocol candidate: `t004-pilot-v1`
- Scope: design and small development diagnostics only; no frozen final tests,
  production dataset, new package API, neural training or accepted-ADR change.

Read the proposed [Poisson](poisson.md), [heat](heat.md),
[transport](transport.md) and [dataset protocol](dataset-protocol.md) together.
They implement the three-class requirement without treating success on one
class as evidence for the others. Each is a deliberately low-dimensional,
smooth manufactured family. They are suitable for verification and initial
data plumbing, but too simple to establish general neural-operator capability,
heterogeneous-media performance or broad speedups.

## Shared assessment and reference policy (proposed)

Poisson is the first formal benchmark candidate after approval, followed by
heat and transport independently. Freeze this proposed protocol's semantics
for review now; it remains Proposed and generates no final-test membership or
labels until owner approval. Any later approved semantic change requires a new
protocol revision, not retrospective adjustment to successful test cases.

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
PASS. Thresholds and this aggregation remain Proposed pending approval.

The source-based 5% ID / 10% agreed-OOD figures are proposed final-system
targets under this norm/checkpoint protocol, not current dataset/reference
certificates. Proposed reference checks: analytic point/cell-average formulas
agree with independent calculations within 1e-12 absolute on the small bounded
pilot; metric quadrature agrees with a higher rule within 1e-10 absolute in
relative error. A sampled representation's interpolation/reconstruction error
is measured separately and is not declared zero because samples are exact.
Before numerical references replace analytic ones, establish reference error
below 0.5% ID / 1% OOD, independent space/time/algebraic refinement, and a
reference-error budget smaller than the final-system target. These thresholds
and all production counts remain subject to approval.

## Actual development evidence (2026-10-21)

`scripts/t004_feasibility.py` is a bounded diagnostic, not a shipped heat or
transport adapter. It performs four existing native Poisson solves, four
two-mode heat time resolutions, four heat interpolation grids and eight
transport grid/direction cases. Assertions enforce declared order windows,
finite outputs, normalization, quadrature comparison and conservation checks.
It prints JSON and never writes datasets. Failure raises/nonzero exits; the
printed PASS appears only after all checks. Do not run it with Python `-O`.

Actual command, exit 0:

```sh
(set -C; timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t004_feasibility.py > .local/t004-design-01/feasibility.json)
```

The output directory was created with `mkdir .local/t004-design-01` (exit 0),
after `git check-ignore .local/t004-design-01/feasibility.json` returned 0.
The shell no-clobber guard protected the new report. For another run choose a
new filename; do not overwrite evidence. The timeout is an outer wall-time
limit, not a native solver timeout/cancellation implementation.

Existing environment: scientific-solvers, Python 3.14.8 (prefix matches Conda),
DOLFINx 0.11.0, NumPy 2.5.4. Base revision
`8bec5e9b4ae488fb34b92c4ee6cc148cc6fdb60d`, dirty tree. Actual total wall time:
5.451754 s on x86_64, Intel Core i7-11800H @ 2.30GHz (16 visible logical CPUs;
one MPI rank, unpinned threading/affinity). Poisson grid timings include generation plus offline assessment;
first solve 4.327621 s includes native import/setup, later 16/32/64 solves took
0.014151/0.051242/0.187217 s. These are one local run, not controlled cold/warm
benchmarks or extrapolated throughput guarantees. Heat diagnostics took
0.843662 s; all eight transport diagnostics took 0.013725 s. No peak-memory,
multi-rank, GPU or remote CI verification was performed.

Additional native heat entry evidence is now recorded in the heat card and
`.local/t004-heat-01/feasibility.json`: two n=16 trajectories, 32/64 steps,
four checkpoints, continuous UFL assessment and energy balance, plus a forced
one-step KSP failure. All checks passed in 11.682855 s, including import/JIT.
The original modal/interpolation diagnostic and report remain unchanged and
must not be presented as the native experiment. The native test closes the
basic execution evidence gap, not independent spatial/temporal convergence or
parameter/OOD/reference-certification gaps.

## Proposed acceptance checklist

- Owner approves equations/ranges, Poisson-first sequencing, 1D periodic
  transport scope, representations, checkpoints, continuous metrics, thresholds
  and three distinct OOD transformations. All cards/protocol remain Proposed
  until that approval; this checklist is not completion acceptance.
- Preserve the exact T002 regression gate and run-record schema v1. Verify
  Poisson parameter corners and each proposed OOD transformation before
  labelling the expanded family verified; retain continuous reference and
  algebraic/geometry/quadrature checks with source/artifact identities.
- Native heat entry check is PASS. Before numerical benchmark freeze, verify
  parameter/OOD cases and transient adapter failure behavior. The readiness
  study below adds four-resolution spatial results and fixed-mesh temporal
  extrapolation; the alternative temporal reference needs owner approval.
  Modal and interpolation results remain different evidence types.
- For transport retain both signs as balanced ID, verify all checkpoints,
  periodic mass and numerical L2 behavior, and independent spatial/time errors.
  The initial final-time joint-refinement probe alone does not close this gate.
- Approve the 80-instance-per-PDE engineering counts and statistical limits;
  implement/test tiny regenerable fixtures, group isolation, normalization and
  calibration restrictions, final-label isolation, strict catalog/schema/hash
  readers, failure records and no-overwrite behavior before releasing a pool.
- Measure complete development-batch reference/solve/assessment/I/O cost and
  storage against the stated caps; approve the next release separately. No
  production-scale data, training, MPI/GPU or remote CI claim follows from
  this design review or the single native heat probe.

## Approval and next bounded step

Approve or revise: the three equations/ranges; 1D periodic transport versus a
future 2D or inflow problem; fixed two-mode initial/forcing profiles; checkpoints,
metrics/thresholds and OOD axes; analytic reference policy; proposed split counts
and manifest schema. The bounded parameterized solvers and catalog prototype now provide review
evidence while preserving T002 APIs. The next increment requires owner review
of their limitations and approval of reference budgets and production contracts. No universal solver abstraction
is needed. Variable-coefficient references and geometry-aware native adapters
need separate accuracy evidence before use. T004 is not complete.

## Final readiness review of the bounded increment

All specifications/protocol remain Proposed; T004 remains In progress.

| Area | Evidence ready for owner review | Still unverified / needs decision |
|---|---|---|
| Poisson first | 35 nominal native cases: ID corners, parameter boundaries and all OOD axes; continuous PDE identity, boundary, quadrature and five four-grid studies pass; legacy gate unchanged | Selected smooth constant-coefficient cases only; production mapped evaluator and whole-population accuracy budgets unverified |
| Native heat | Prior separated space/time diagnostics plus 14 selected ID/OOD trajectories, four finer reference-budget checks and two mid-trajectory KSP failures | Coarse maximum error 1.34% exceeds some reference budgets; fixed-space extrapolation is a temporal diagnostic; no uniform parameter-domain certificate |
| Transport | Sixteen independent signed space/time combinations and twelve signed OOD cases; checkpoint errors, mass, energy and quadrature pass declared diagnostic gates | Coarse OOD errors 2.36–7.69% are not 1% reference certification; limited smooth periodic 1D family |
| Dataset | Earlier ten fixture tests plus seven catalog-prototype tests; deterministic grouped sampler, train-only field/time/parameter normalization, calibration/final guards, actual solver-backed batch | Production exact-count schema/sampler, hardened label isolation, actual learned calibration and full population reference budgets remain pending |
| Cost | Nine development groups/eleven views: 3.40 s process wall, 45 files/1,144,973 bytes, peak RSS 202,664 KiB; one execution and one quality failure retained | One unpinned local run; full-pool throughput, general resource bound and full generation approval unverified |

The native refinement and fixture scripts, exact commands and artifacts are
recorded in T004. Only development fixtures were generated; no benchmark final
groups, full dataset, training, accepted-ADR change, MPI/GPU or remote CI run.
