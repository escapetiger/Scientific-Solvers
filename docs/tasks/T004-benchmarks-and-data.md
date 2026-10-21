# T004: Three benchmark classes, references and isolated datasets

- Progress: In progress
- Requirement IDs: R02, R03, R05, R11, R12
- Entry: tested initial contracts; source-based scope retained

## Goal and read set
Define reproducible elliptic, parabolic and hyperbolic problem families. Read [scope](../project/scope-and-deliverables.md), [numerical](../context/numerical-methods.md), [evidence](../context/experiments-and-evidence.md), [requirements](../project/requirements.md).

## Bounded subtask plan
Split this work package into one specification/reference subtask per class and one data-manifest subtask. Candidate families are parameterized Poisson, heat and transport; select actual equations and parameters before generating expensive data. Do not assume a verified elliptic method is automatically a stable transient/hyperbolic reference.

Create future specifications in `docs/benchmarks/<id>.md` only when the family is selected. Include PDE/domain/parameters, boundary and initial conditions, output fields/times, admissible regimes, reference solver and its space/time/algebraic tolerances, reference accuracy checks, metric/norm, near-zero rule, error targets and timeout/failure treatment. Record resource/sample budgets.

Construct deterministic generation and reading paths with sample/trajectory IDs, geometry/coefficient metadata, reference provenance and hashes. Split independent instances/trajectories before deriving patches or time slices. Define training, model-validation, calibration and final ID/OOD test membership; calibration may be a disjoint documented subdivision of validation.

Define parameter, coefficient/boundary and same-topology geometry OOD rules before final evaluation. Fit normalization on permitted data only. Require an approved protocol revision for later changes; retain older manifests rather than silently relabeling tests.

## Acceptance
Three specifications and reference-accuracy evidence; tiny regenerable fixtures; schema/reader/error handling tests; no group leakage; manifests and checksums; generation failure is explicit. Full production dataset sizes are selected from measured cost, not guessed in this document.

## Stop
Missing reference accuracy, unapproved dataset/compute license or expense, mixed splits, or an ill-posed parameter range. These are blockers to large data generation, not reasons to falsify a benchmark.

## Evidence and handoff
### Design and inspection (2026-10-21)
- Owner assignment: benchmark design and small feasibility only; keep all
  specifications Proposed. No production dataset, training or new package API.
- Base revision / branch: `8bec5e9b4ae488fb34b92c4ee6cc148cc6fdb60d`, `main`.
  Existing intent-to-add baseline, modified README and untracked source/tests /
  environment records were preserved. No staging, reset, commit or push.
- Read AGENTS, context map/status, requirements, scope, roadmap, this card,
  accepted ADR-0001/0002/0003, numerical/evidence/math/coding guidance, command
  registry, Poisson implementation/numerical tests, P1 evaluator and strict
  run-manifest contract. The existing Poisson API supports one fixed problem.
- Environment inspection (`python -B` stdin using sys, os and importlib.metadata),
  exit 0: Python 3.14.8, scientific-solvers Conda prefix matches interpreter,
  DOLFINx 0.11.0, NumPy 2.5.4. No dependency install/upgrade or environment,
  snapshot or Conda-metadata modification was attempted.
- New Proposed specifications: [overview](../benchmarks/README.md),
  [Poisson](../benchmarks/poisson.md), [heat](../benchmarks/heat.md),
  [transport](../benchmarks/transport.md), [dataset protocol](../benchmarks/dataset-protocol.md).
  All await owner approval; no accepted ADR changed.
- Added `scripts/t004_feasibility.py`, a bounded diagnostic, not a production
  generator or heat/transport adapter. Updated task/status and command registry.
  Existing package source and tests are unchanged.

### Exact commands and actual feasibility

| Command | Result |
|---|---|
| `git status --short` | Exit 0; existing dirty state inspected |
| `ruff format --isolated scripts/t004_feasibility.py` | Exit 0; one new script formatted |
| `ruff check --isolated --select E4,E7,E9,F,I scripts/t004_feasibility.py` | Exit 0; all checks passed |
| `git check-ignore .local/t004-design-01/feasibility.json` | Exit 0; private report ignored |
| `mkdir .local/t004-design-01` | Exit 0; new directory, no existing output reused |
| `(set -C; timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t004_feasibility.py > .local/t004-design-01/feasibility.json)` | Exit 0; all assertions passed, total 5.451754 s |
| `ruff format --isolated --check scripts/t004_feasibility.py` | Exit 0; one file already formatted |
| `python scripts/check_context.py` | Exit 0; 42 Markdown files, 144 local links, nine task cards; local structure only |
| `git diff --check` | Exit 0; no whitespace errors |
| `sha256sum scripts/t004_feasibility.py .local/t004-design-01/feasibility.json` | Exit 0; identities below |

The diagnostic script SHA-256 is
`3e5e0ac222c73fe1552e467725e6fcf0a1fc7a55855225654ac5c1d09ded1acc`;
the 3,245-byte private JSON report SHA-256 is
`eb933303df169d298b92e43e5a211c7c1ad64929ed12464046a3abe43690c685`.
These identify actual files, not a generated dataset manifest. A separate
standard-library `python -B` hardware inspection returned 0: x86_64,
Intel Core i7-11800H @ 2.30GHz, 16 visible logical CPUs. Numerical diagnostics
used one MPI rank; threading/affinity were not pinned or benchmarked.

Actual evidence, retained in the private JSON report:

| Experiment | Result | Limit |
|---|---|---|
| Native Poisson, 8/16/32/64 | Relative L2 0.04226555,0.01075487,0.00270087,0.000675985; last-two rates 1.993493,1.998363 | Base parameter only, not new parameters/OOD |
| Heat modal backward Euler, 16/32/64/128 steps | Errors 0.00923504,0.00466428,0.00234406,0.00117504; last-two rates 0.992646,0.996301 | Closed two-mode spectral subspace, not native heat FEM |
| Heat exact-field P1 interpolation, 8/16/32/64 | Errors 0.0321033,0.00810392,0.00203089,0.000508031; last-two rates 1.996505,1.999126; degree-8/12 difference <=1.466e-11 | Representation error, not FEM spatial convergence |
| Transport upwind, both signs, 64/128/256/512 | Positive-speed errors 0.0590905,0.0300531,0.0151587,0.00761306; last-two rates 0.987369,0.993596; mass drift <=3.166e-17, quadrature difference <=1.284e-16 | Smooth periodic 1D, final time, joint CFL refinement |

Poisson's first generation/assessment took 4.327621 s including import/setup;
16/32/64 cases took 0.014151/0.051242/0.187217 s. Heat diagnostics took
0.843662 s; all transport cases took 0.013725 s. These are single-run timings,
not controlled cold/warm benchmarks, peak-memory measurements or throughput
guarantees. External primary numerical references are linked in the cards;
they do not substitute for the local evidence.

### Refined proposed protocol and native heat entry evidence (2026-10-21)

Owner scope remains design and bounded validation; no full dataset generation.
Reread specifications/protocol, this card, requirements, accepted ADRs, existing
Poisson implementation, original feasibility source/report and routed guidance.
Poisson is explicitly the first formal benchmark candidate after approval;
the original T002 four-grid/decreasing-error/last-two [1.7,2.3] gate, API and
run-record schema v1 are unchanged. Parameterized/OOD Poisson remains NOT RUN.

Refined proposed metrics include explicit continuous L2 formulas, physical
Jacobian/cell factors, exact checkpoint weights and near-zero/status rules.
Heat uses L2 energy decay/BE balance rather than invalid mass-conservation
requirements. Transport documents why smooth periodic 1D is a bounded
hyperbolic benchmark, both velocity signs as balanced ID, separate OOD axes,
mass/L2-dissipation metrics and independent space/time refinement still needed.
The fixed review baseline remains Proposed, including deterministic split/draw
semantics, training-only normalization, calibration/final isolation, provenance,
hashes and scoped cost records. 32+6*8=80 instances per PDE, 240 total, is an
engineering pilot, not statistical accuracy/calibration certification.

Added `scripts/t004_heat_feasibility.py` only as an isolated diagnostic. No
existing solver/test, original diagnostic/report, accepted ADR or environment
record was modified. Existing environment reinspection (`python -B` stdin),
exit 0: Python 3.14.8, scientific-solvers prefix matches, DOLFINx 0.11.0,
NumPy 2.5.4, one MPI rank, real float64 PETSc. No package operations.

| Exact command | Actual result |
|---|---|
| `ruff format --isolated scripts/t004_heat_feasibility.py` | Exit 0; one new script formatted |
| `ruff check --isolated --select E4,E7,E9,F,I scripts/t004_heat_feasibility.py` | Exit 0; all checks passed |
| `git check-ignore .local/t004-heat-01/feasibility.json` | Exit 0; private output ignored |
| `mkdir .local/t004-heat-01` | Exit 0; new directory, no overwrites |
| `(set -C; timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_feasibility.py > .local/t004-heat-01/feasibility.json)` | Exit 0; two successful trajectories plus expected one-step KSP failure; 11.682855 s total |
| `sha256sum scripts/t004_heat_feasibility.py .local/t004-heat-01/feasibility.json scripts/t004_feasibility.py .local/t004-design-01/feasibility.json` | Exit 0; new artifact identities and unchanged original diagnostic identities verified |
| `ruff format --isolated --check scripts/t004_heat_feasibility.py` | Exit 0; one file already formatted |
| `python scripts/check_context.py` | Exit 0; 42 Markdown files, 144 local links, nine task cards; local structure only |
| `git diff --check` | Exit 0; no whitespace errors |

New script SHA-256:
`7158393ed321d9412c2451c60d67dd99a60eeb1dd2d24f856e86b8b237cec61b`.
New private JSON report SHA-256:
`9c369f294d84bb0d39ec24e9cdd6fe97080810c6f4eb3f9bc68c1ba3494c5aad`.
The old script/report hashes still equal those recorded above; their modal,
interpolation and transport results were not rerun or relabelled.

Native setup: n=16 triangular P1, kappa=0.1,A=1,beta=0.25, zero Dirichlet
data, interpolated IC, T=0.25, M=32/64, CG/Jacobi rtol=1e-12,atol=1e-14.
Predeclared probe gates were per-checkpoint relative L2 <0.03, degree-8/12
agreement <=1e-10, reference norm-squared agreement <=1e-12, boundary <=1e-10,
every KSP reason positive, non-increasing energy, BE identity residual <=1e-10
and final dt-pair field difference <0.01 of reference norm. These diagnostic
gates are not frozen benchmark thresholds.

All four checkpoints (0,0.0625,0.125,0.25) passed on both trajectories. Final
relative L2 errors were 0.00939076491861 and 0.0112609502036; maximum
degree-8/12 difference <6e-15; dt-pair field difference 0.00233204689610.
Minimum KSP reason was 2, max iterations 13/11; boundary maxima zero. Discrete
energy fell from 0.261945201803 to 0.0930967946731 / 0.0927166499657,
with balance residual <=1.687e-15. The additional max_iterations=1 case failed
at step 1 with reason -3, one iteration and no candidate, as required.

Halving dt increased reference error at fixed n: mixed spatial and temporal
errors can cancel. No monotone accuracy or independent time order is claimed.
The native entry gap is closed, but four-resolution dominance-controlled native
space/time convergence, parameter/OOD checks and mid-trajectory adapter failure
handling remain pending. Modal and P1 interpolation remain distinct prior
evidence. This is not an implemented shared transient API or data generator.

Actual M=64 trajectory total was 0.768041 s (setup 0.662141 s;
evolution/checks 0.102736 s); M=32 total 5.878493 s included initial JIT and
excluded earlier imports. Whole-process total 11.682855 s includes imports and
the forced failure; timers overlap and are not additive. Proposed scenario
estimates are ~15 s plus initial first-call work for 80 base-point n=64 Poisson
solves, ~61 s plus first-use work for 80 n=16/M=64 heat trajectories; neither
establishes parameter/OOD or analytic-label/I/O throughput. Output-value payload
alone at the proposed resolutions is ~14.1 MiB across 240 instances. Full
storage, peak memory and end-to-end dataset generation cost are NOT MEASURED.
The dataset protocol defines capped development batches and cost approval gates
before releasing any 80-case pool. No generation was approved or executed here.

### Final bounded readiness review and executed fixtures (2026-10-21)

All cards and the dataset protocol remain Proposed; T004 is In progress.
Read specifications/protocol/evidence, T002/T003 result/status/manifest
contracts, accepted ADRs and repository instructions. Preserved existing work,
package APIs, numerical regression source, run-v1, dependencies, snapshots and
Conda environment. Added only two standalone experiments and their documentation:
`scripts/t004_heat_refinement.py`, `scripts/t004_dataset_fixture.py`.

Poisson audit: positive constant conductivity is coercive through the proposed
ranges; analytic OOD transformations are consistent. The card now specifies
the smallest corner/scaling/boundary/geometry/tolerance checks still needed.
No native parameter/OOD Poisson solve occurred here. T002's decreasing-error
and last-two-rate [1.7,2.3] gate and boundary-only validation are unchanged.

Heat study: native n=8/16/32/64 at M=2048/4096 and n=64 at
M=16/32/64/128, with M=1024/2048/4096 providing two successive Richardson
time extrapolates. Predeclared gates: spatial/temporal last-two rate windows
[1.7,2.3]/[0.8,1.2], dt-pair contamination <=10% of fine spatial error,
extrapolate discrepancy <=10% of smallest temporal error, positive KSP reason,
finite output, boundary <=1e-10, energy monotonicity/balance and quadrature
agreement. Constant native matrices/KSP were reused per trajectory; this is
not the earlier reassembling probe or a packaged transient API.

| Spatial n | Fine continuous relative L2 | Time-pair difference / fine error |
|---|---|---|
| 8 | 0.0518607178985 | 0.0007233 |
| 16 | 0.0132654543145 | 0.0027888 |
| 32 | 0.00331284424285 | 0.0111245 |
| 64 | 0.000805218883928 | 0.0457240 |

Spatial rates 1.96696809,2.00153181,2.04061746 pass; maximum empirical dt
contribution 4.573%. Temporal errors to the fixed-space extrapolate:
0.00924474357478,0.00466918418023,0.00234652251297,0.00117627114602;
rates 0.98546281,0.99264620,0.99630364 pass. Successive extrapolates differ by
1.8410e-8. Minimum KSP reason 2, maximum boundary zero, maximum discrete
energy residual 1.295e-15. Continuous UFL degree-8/12 measurements passed at
all positive checkpoints. The original raw continuous-reference temporal
dominance alternative was NOT established; accepting fixed-mesh extrapolation
as the isolated temporal test is a Proposed clarification for owner review.
No rigorous extrapolation uncertainty bound, heat parameter/OOD or
mid-trajectory failure guarantee follows from this one-point study.

Transport: defined the minimal independent semi-discrete space and fixed-cell
time study (four resolutions each, both signs, all positive checkpoints,
16 tiny combinations). It is NOT RUN here; prior joint-CFL evidence is unchanged.

Dataset audit retains 80 independent instances per PDE, 240 total, whole-group
assignment, train-only normalization, separate calibration and isolated final
ID/OOD roles. Implemented a distinct DEVELOPMENT_ONLY fixture schema, not the
full proposed catalog, role sampler or run-v1 extension. Ten unit tests passed:
schema/version/types/statuses, finite/overflowed/duplicate-key JSON, deterministic
bytes, provenance/artifact hashes, missing/corrupt arrays, malformed paths/shapes,
group/physical/sample leakage, train/calibration guards and scalar normalization,
input-only loading with a raising reference guard and perturbed mock final
labels, explicit generation/write failure and existing-path refusal.
Full field/time normalization, actual calibration, final-label access controls,
all production nested-schema/sampling/concurrent/interruption cases remain
unverified. These tests are not statistical certification or real final data.

### Exact readiness commands and costs

All commands below returned exit 0, no optional skips:

| Command | Actual result |
|---|---|
| `git check-ignore .local/t004-readiness-01/heat.json` | Private path ignored |
| `mkdir .local/t004-readiness-01` | New directory |
| `ruff format --isolated scripts/t004_heat_refinement.py` | New script formatted |
| `ruff format --isolated scripts/t004_dataset_fixture.py` | New script formatted |
| `(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_refinement.py > .local/t004-readiness-01/heat.json)` | Initial successful study, 12.22 s wall |
| `(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_refinement.py > .local/t004-readiness-01/heat-final.json)` | Final successful study, 9.72 s wall / 5.136833 s study excluding imports |
| `PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --test` | Ten tests passed in 0.143 s, then final physical-identity refinement passed ten tests in 0.099 s; earlier nine-test runs passed before adding provenance coverage |
| `(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --output .local/t004-readiness-01/dataset > .local/t004-readiness-01/dataset-cost.json)` | Eight fixtures, seven label successes/one explicit failure; 0.20 s wall |
| `ruff format --isolated --check scripts/t004_dataset_fixture.py scripts/t004_heat_refinement.py` | Two files already formatted |
| `ruff check --isolated --select E4,E7,E9,F,I scripts/t004_dataset_fixture.py scripts/t004_heat_refinement.py` | All checks passed |
| `python scripts/check_context.py` | PASS: 42 Markdown files, 144 links, nine task cards; local structure only |
| `git diff --check` | No whitespace errors |

The native script's norm guard was made explicitly finite/nonnegative after
the first successful probe; the final guarded rerun reproduced all errors/rates
exactly. Earlier reports were preserved rather than overwritten. Native study
timings include diagnostics and differ in import/JIT scope; no speedup is claimed.

The tiny batch used n=8 analytic-label representations across all three PDEs,
mock role IDs with development prefixes and one expected nonpositive-conductivity
failure. It wrote 22 files / 103,803 bytes, including generator/spec snapshots.
Internal full fixture timer 0.010915 s: generation/metadata/hash/I/O 0.008138 s,
catalog write/read/verify 0.002776 s. Whole-process 0.20 s also includes imports
and size accounting. These are measured small-fixture costs, not target-grid
solver/label throughput or verified full-pool estimates. Peak memory and durable
fsync cost are NOT MEASURED. Catalog identities verified by a separate read:
seven SUCCESS/one FAILED; two mock train and one of each other role. No full
80-case allocation, neural training or benchmark final membership was generated.

SHA-256 identities (`sha256sum` inspection, exit 0):
- Heat script: `4a527998032c3f8930c18c23721cd50f57193823c169e1d658b530f9db4da442`.
- Initial fixture script (archived in dataset/generator.py): `42e5c89d2ea6143f80f42ec4534b449d85af0d911552ab3307e5a673cf8c3056`.
- `heat-final.json`: `f6e33edf98cb0a425bd328899e29fd8bdab89e699492967d9775eebfcfd9d39a`.
- `dataset/catalog.json`: `5b7cd758163653469f60b3355c3e586d837ca14e7fe825d3a57d8ace2a29f9c6`.
- `dataset-cost.json`: `c854e6104dd929458e54d980c7f29b92d600b9d424988a6ade5f7bdb2bbf29f2`.

Ready for owner review: Poisson-first definitions/range audit and missing-check
matrix; one-point native heat refinement evidence and proposed temporal-reference
clarification; 1D signed transport design/minimal study; 80-instance engineering
split semantics/limits; limited fixture safety tests and measured tiny costs.
Not ready for full benchmark freeze or full data generation: native Poisson
parameter/OOD checks, heat range/OOD/failure coverage, independent transport
studies, full dataset contract/loader/normalization/calibration and end-to-end
target-resolution batch costs. All proposals await owner approval; no MPI/GPU,
remote CI, package/environment changes, commit or push. Remote CI remains NOT RUN.

### Final fixture identity refinement

Before handoff, code review found that physical identity initially included
mesh and observation times. The final fixture hashes only active PDE/physical
parameters, excluding resolution/window derivatives. A cross-role regression
at a different mesh/time window passes; sample/group/physical leakage guards
remain independent. Success/failure counts now come from actual catalog rows.
This does not implement a full augmentation/lineage generator or role sampler.

`ruff format --isolated scripts/t004_dataset_fixture.py` and
`ruff check --isolated --select E4,E7,E9,F,I scripts/t004_dataset_fixture.py`
returned 0. Final `PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --test`
returned 0: ten tests passed in 0.099 s. The new no-overwrite batch command:

```sh
(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --output .local/t004-readiness-01/dataset-final > .local/t004-readiness-01/dataset-final-cost.json)
```

Exit 0, 0.10 s whole-process wall. Eight instances retained seven successful
analytic-label generations and one explicit failure; 22 files / 107,797 bytes
including source/spec snapshots. Internal generation/metadata/hash/I/O time
0.008040 s, catalog write/read/verify 0.002538 s, total 0.010579 s.
The first batch remains untouched with its original source/spec snapshots.
Only the small fixture cost is measured; no 80/240-case throughput follows.

Final SHA-256 values (`sha256sum`, exit 0): fixture source
`d29df5f630a0d990134c790a51ecef7ad8b63817e661522a360a1eefe98e749e`,
`dataset-final/catalog.json`
`7eb77fe00e2673f9b2bd79a56e994da1dd869722662c1d96d4f29c9d15420a3d`,
`dataset-final-cost.json`
`2552d632339188c3bd090a03eecf64e9b3d5c34ba2547873440995b3505a7ab0`.
Heat script/report identities are unchanged. Context/whitespace/Ruff checks
are rerun for final handoff; scientific checks above are actual executed results,
not claims of remote CI. All proposals remain Proposed and T004 In progress.

### Final bounded work packages A/B/C (2026-10-21)

Owner authorized bounded verification only, preserving Proposed specifications
and In progress task status. Re-inspected the dirty Git state, current task,
benchmark cards/protocol, prior numerical evidence, existing solvers/contracts
and accepted ADRs. Existing scientific-solvers Python 3.14.8, DOLFINx 0.11.0 and
NumPy 2.5.4 were reused; native guards enforce one rank and real float64.
New standalone scripts: `scripts/t004_reference_solvers.py`,
`scripts/t004_final_numerics.py`, `scripts/t004_catalog_prototype.py`.
No existing package source/tests, accepted ADRs, dependency declarations,
environment metadata or snapshots were edited.

**A: parameterized Poisson.** Thirty-five distinct nominal native configurations
pass, including all eight ID parameter corners, conductivity OOD endpoints,
nonzero-boundary endpoints and both rectangle endpoints. UFL differentiation
of the full declared parameterized exact solution agrees with its forcing:
maximum normalized continuous PDE residual 1.614004e-16. Analytic physical-domain
reference norms agree with quadrature; maximum boundary discrepancy
1.165735e-15; Q8/Q12 relative-error discrepancy <=1.035582e-12. Five n=8/16/32/64
studies (beta signs, nonzero boundary, L=1.25/1.5) have final two rates in
[1.99174869,1.99797105], satisfying [1.7,2.3]. Two tightened-tolerance comparisons
change errors by <=2.0861e-16. Real max-iteration-one failure gives PETSc reason
-3, one iteration, no candidate; invalid zero conductivity is rejected.
Selected native physical-domain assessment is verified, not a general mapped
core evaluator or heterogeneous-coefficient/whole-domain accuracy certificate.

**B: native heat.** Fourteen n=16/128-step ID-corner and single-axis OOD cases
succeed; maximum final relative continuous error 0.01344724404 exceeds some
proposed reference budgets, so these are diagnostics rather than uniformly
admitted reference labels. Maximum PDE-identity residual 3.162615e-16, boundary
error zero. Four n=32/512-step selected cases pass max-positive-checkpoint
reference gates: ID extremes 0.00308715534 and 0.00236694692 (<0.005), OOD
conductivity 0.00339038746 and geometry 0.00300111993 (<0.01). Offset cases report
both full-field and fluctuation-relative error, preventing a large boundary
constant from hiding variation error. Two forced step-65 failures return reason
-3 with three available partial checkpoints and no final field. One is a base
case, one combines conductivity/geometry extremes only for failure stress, not
a new single-axis OOD evaluation population. The prior fixed-mesh Richardson
reference remains a temporal-discretization diagnostic, never a continuous-PDE
accuracy certificate.

**B: transport.** Independent signed spatial semidiscrete studies at
N=64/128/256/512 and fixed-N=64 temporal Euler studies at M=32/64/128/256 cover
sixteen combinations. All three positive checkpoints pass the declared final-two
rate window [0.8,1.2]. Final-time spatial errors are 0.1012208885, 0.05274317235,
0.02694293933, 0.01361931122, rates 0.9404507903, 0.9690770980, 0.9842535076.
Same-cell temporal errors are 0.05038446250, 0.02463508272, 0.01218107482,
0.006056804980, rates 1.0322645900, 1.0160728775, 1.0080125736. Both signs agree.
Twelve additional N=128 OOD cases span speed, third-harmonic condition and period
endpoints, both signs. Their errors 0.02357–0.07686 are coarse diagnostics, not
1% OOD reference certification. Physical continuous P0 L2 and Q8/Q12 comparisons
pass; max mass drift 1.665335e-16 and numerical discrete energy is nonincreasing.
Invalid CFL is rejected. Claims remain limited to smooth periodic 1D transport.

**C: catalog/sampler prototype.** Separate schema
`scientific-solvers.catalog-prototype` v1, DEVELOPMENT_ONLY; cap nine groups and
twelve views. Fixed-seed digest sampling yields deterministic physical parameters
and weighted roles, not the exact-count production allocation. Physical identity
excludes mesh/window; all registered variants inherit role. Tests specifically
reject cross-role mesh and observation-window variants. Training-only moments
use canonical successful/PASS groups, physical P1/P0 integration, time weighting
and parameter channels. Frozen hashes guard calibration/final reference access;
registered-view checks prevent forged-role reads, runtime loads inputs only.
These are in-process safeguards, not adversarial filesystem isolation. Unit tests
use labelled TEST_STUB fields; measured CLI batch uses actual reference solvers.

Actual batch: nine groups, eleven attempted views; one explicit failed heat
execution with no field and one successful coarse Poisson view failing quality
admission. Neither enters accepted references/normalizers. Poisson n=32, heat
n=32/512 steps, transport N=1024, plus documented mesh/window/failure variants.
45 files / 1,144,973 bytes include source/spec snapshots, artifact hashes,
normalizers and audit. Solver/assessment 2.992066 s, internal end-to-end
3.087584 s, independent whole-process wall 3.40 s, peak RSS 202,664 KiB
(internal measurement 198,404 KiB). No full-pool extrapolation, pinned benchmark,
fsync durability or crash-atomic publication is claimed. Initial `.local/t004-final-01/`
runs and preliminary `heat.json`/`transport.json` in the new directory remain
preserved; the final paths below identify definitive evidence. Initial Ruff
import-order findings were fixed in the new scripts. Role/view guard hardening,
parameter-channel statistics and both variant tests precede final catalog output.
A final guard refinement binds calibration reads to the frozen payload too;
missing freeze, changed method and changed normalizer hashes are rejected.
Its seven-test run passed in 0.724 s; the earlier 0.707 s run and original
`catalog/` / `catalog-cost.json` remain preserved. The final measured batch uses
`catalog-frozen/` and snapshots the specification text before these cost updates.

Exact executed commands, all exit 0 (no-clobber and NEW output directory):

```sh
git check-ignore .local/t004-final-01/poisson.json
mkdir .local/t004-final-01
mkdir .local/t004-final-02
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 90s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py poisson > .local/t004-final-02/poisson.json)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py heat > .local/t004-final-02/heat-reference.json)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py transport > .local/t004-final-02/transport-ood.json)
PYTHONDONTWRITEBYTECODE=1 python scripts/t004_catalog_prototype.py --test
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 90s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_catalog_prototype.py --output .local/t004-final-02/catalog-frozen > .local/t004-final-02/catalog-frozen-cost.json)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s
```

| Final command | Actual result |
|---|---|
| Poisson | PASS, whole-process 3.40 s, peak RSS 198,300 KiB |
| Heat | PASS, whole-process 3.00 s, peak RSS 197,184 KiB |
| Transport | PASS, whole-process 0.20 s, peak RSS 35,492 KiB |
| Prototype unit tests | Seven passed in 0.724 s |
| Solver-backed catalog | PASS, whole-process 3.40 s, peak RSS 202,664 KiB |
| Existing core regressions | 71 passed, 15 deselected in 0.28 s |
| Existing numerical regressions | 15 passed in 2.81 s |

Legacy T002 errors reproduced exactly:
[0.04226554694879725,0.010754870020024348,0.0027008724971006475,0.0006759846696736724],
rates [1.9744920307163027,1.993492649147392,1.9983631008333633]. Boundary-only
validation, exception behavior and [1.7,2.3] last-two gate remain unchanged.

Final SHA-256 identities (source/output inspection):

| File | SHA-256 |
|---|---|
| `scripts/t004_reference_solvers.py` | `c1b147809e09b2595c99253092e6b6c5fcf90a9ac6b1ff04cf21241054ee8021` |
| `scripts/t004_final_numerics.py` | `8b847d426fe94f4937faab6b2f399fff8e030546c59e34021b75e105710b7b24` |
| `scripts/t004_catalog_prototype.py` | `47f4554348db734e31ce21f2edef2ea9b8ae171860a43c2550931e8f302b13e5` |
| `.local/t004-final-02/poisson.json` | `30eef20541da73617ae635d98e07163ff02561c112466d4fd577a9eb2e4a5dd4` |
| `.local/t004-final-02/heat-reference.json` | `01ba139d3f8e2a957cbf104c532668caf43195a0681fde996fe8acaeecb89f2b` |
| `.local/t004-final-02/transport-ood.json` | `544af2ba65e82307364663c85dca809500948e4d6f1561d33c416788299410a0` |
| `.local/t004-final-02/catalog-frozen/catalog.json` | `c47794f2d6575ae6fa836dd67293aefe5019a63f72d5d74651dfdbae88be6b5c` |
| `.local/t004-final-02/catalog-frozen-cost.json` | `15225ddf932cd829f63b3810bf32017fc13e8c5088baaa8d7ead8b6adf6dd373` |

Final handoff checks actually executed after the guard refinement, all exit 0:

```sh
ruff format --isolated --check scripts/t004_reference_solvers.py scripts/t004_final_numerics.py scripts/t004_catalog_prototype.py
ruff check --isolated --select E4,E7,E9,F,I scripts/t004_reference_solvers.py scripts/t004_final_numerics.py scripts/t004_catalog_prototype.py
python scripts/check_context.py
git diff --check
git check-ignore .local/t004-final-02/catalog-frozen/catalog.json
```

Ruff: three files already formatted, all lint checks passed. Context checker:
PASS, 42 Markdown files, 144 local links, nine task cards (document structure,
not scientific validation). Whitespace: no errors. Final private catalog is
ignored. Source/report hashes above were inspected with `sha256sum` (exit 0).

### Handoff and remaining acceptance

- Ready for owner review: parameterized Poisson identities and selected ID/OOD
  convergence; selected native heat extremes/failures and finer budget checks;
  independent signed transport studies; small grouped catalog/sampler guards
  and actual bounded solver-backed cost. The three benchmark cards contain
  detailed numerical results and limits; none is Accepted by this handoff.
- Proposed counts remain 32/8/8/8/8/8/8 = 80 independent instances per PDE.
  No such pool was generated. Production exact-count allocation/full nested
  catalog schema, complete augmentation lineage, hardened reference isolation,
  actual learned calibration and full-population reference budgets remain
  pending. Coarse diagnostic success is not reference admission.
- Run-v1 and existing T002/T003 contracts remain unchanged. New prototype schema
  has a distinct identity and deliberately bounded scope. Exclusive creation
  refuses overwrite but is non-crash-atomic. In-process controls are not OS
  security or genuinely untouched final-test data.
- No full dataset, neural training, environment change, accepted-ADR change,
  snapshot overwrite, commit or push. No heterogeneous-media, multi-rank MPI,
  GPU or remote CI verification. Remote GitHub Actions remains NOT RUN.
- Next safe action: owner reviews/approves or revises specifications, reference
  budgets, split/schema/access requirements and the next small release budget;
  full generation still requires separate authorization.
- Owner completion acceptance: PENDING; T004 remains In progress.
