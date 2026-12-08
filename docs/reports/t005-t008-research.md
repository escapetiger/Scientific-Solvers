# Bounded neural, reliability and decomposition study

The [December acceptance record](2026-12-08-acceptance.md) updates the task
dispositions and verifies the frozen results. The study below retains the
original protocol, timings and handoff history.

2026-10-22. Local research evidence on Python 3.14.8, PyTorch 2.14.1+cu132,
DOLFINx 0.11.0, one real-float64 MPI rank. This is a development delivery draft,
not a public release, population certificate or independently approved report.
The [execution plan](../tasks/execution-plan.md) records failures and continuity.

## Protocol and information boundaries

The approved [Poisson definition](../benchmarks/poisson.md) and
[dataset protocol](../benchmarks/dataset-protocol.md) are unchanged. Eight frozen
training instances fit normalization and network weights; four repeatedly
inspected validation instances select the model. Four separate calibration
instances select the residual criterion. Seven previously unused final-role
DEVELOPMENT_ONLY instances are evaluated after freezing model, criterion,
methods, IDs, numerical settings and quality thresholds. There are four final-ID
instances and one from each separate OOD population. Three timing repeats do not
increase the independent sample count. Previously used first-role development
groups are excluded; an audit of T004 catalog identities found no overlap.

The final protocol SHA256 is
`488f6a216ac2576495454328196a09d7cfd5e409ea9ce82f8141135cbc678c0f`.
Runtime callbacks receive parameters, supplied reference-coordinate mesh,
candidate and numerical operators only. They never read a withheld reference.
Offline continuous P1 assessment follows execution. Dataset guards provide
workflow-role separation, not protection against hostile filesystem access.
No training or criterion tuning occurred after final reference release.

## Neural baseline and negative results

The network learns the homogeneous correction and supplies constant b by lifting.
Its 83-input branch and 2-input trunk have width-64 tanh hidden layers and
32 outputs. Owned CPU-float64 P1 fields remain the shared representation.
Explicit L maps reference coordinates to physical (Lx,y); volume factors remain
in physical integrals. Standard preprocessing remains f/pi². Optional version-1
conductivity scaling uses f/(pi²*kappa) and retains explicit kappa,L inputs.
Checkpoint loading now applies its declared preprocessing; unsupported versions
or mismatched configurations are rejected. The default remains unchanged.

Earlier experiments are retained: raw 2000-update validation mean 15.4532%;
ten-update checkpoint cadence selected step 70 at 13.4331%; relative-squared loss
instead of the original absolute-squared loss worsened the paired result to
16.8175%. Conductivity-scaled input improved the 200-update result to 9.1089%.
One continued run exhausted the original 2000-update budget, selecting step 720
at **6.2319%** continuous validation mean. The proposed **5% development target
is unmet**. Best-validation selection is not early stopping or certification.

Eight training cases sparsely cover the independent parameter combinations.
Several validation cases extend beyond observed training conductivity, forcing
mode or solution-amplitude ranges while remaining inside the approved ID domain.
This supports a coverage concern but establishes no unique cause. Scalar
projection diagnostics found substantial amplitude errors; those projections use
reference labels and are not runtime corrections. No additional tuning follows
the frozen final comparison.

The continuation took 11.72 s externally (975192 KiB peak RSS). Its first 200
updates are inherited from the prior 6.41 s scaled-input process. The selected
checkpoint SHA256 is
`f80b354ac4328b6155157ef555a39114648eb6ff49e8bdda41ebd3bce2ee6539`.
A fresh process reproduced its saved prediction exactly. The checkpoint's
inherited configuration.source identifies its parent implementation; the
continuation-provenance companion records the continuation script/source hashes.
Both are required for honest provenance. Optimizer/RNG continuation and default
compatibility have dedicated tests.

CUDA float64 network arithmetic on RTX 3060 Laptop agreed with CPU within
9.03e-16; one cold synchronized forward took .146276 s and allocated 9,836,544
peak GPU bytes. Transfer cost was not separately measured. This is arithmetic
parity, not a GPU PDE adapter or a CPU/GPU speed comparison. A later explicit
`predict_field_cuda` adapter covers transfers, synchronized inference and detached
CPU P1 export while leaving the caller's CPU model unchanged. On the selected
checkpoint/1089 queries it matched CPU within 4.44e-16, took .436284 s including
transfers/startup and reported 9,818,112 device high-water allocated bytes. This
single cold observation does not establish GPU speedup or GPU training support.

## Calibrated policy and classical correction

The query-time indicator is ||b-Au||₂/||b||₂ on the assembled n=32 native P1
system, with a separate strong boundary maximum criterion <=1e-10. This residual
is mesh dependent; no mathematical continuous-error bound is asserted. Assembly
does not solve the PDE and its cost is charged explicitly. Native index-map
owners survive through PETSc destruction; a discovered owner-lifetime crash is
fixed and has a garbage-collection regression test.

Four designated ID calibration cases produce threshold .19288785416378873, zero
empirical false accepts and 50% acceptance coverage. This is insufficient for a
population-risk certificate. The model, diagnostic/mesh and threshold are frozen
together. Runtime acceptance still has unknown reference error. Successful
execution can separately fail a runtime criterion; missing or non-finite evidence
does not become successful validation.

Control is one bounded callback function, not a universal solver hierarchy.
Native CG/Jacobi correction uses the neural initial guess and at most 200
iterations; full fallback has at most 1000. Optional adaptation/correction
counts are capped, and cancellation/timeout are explicit. Controller wall checks
are cooperative around providers; command-level process timeouts provide the
outer cap. Acceptance, adaptation limit, successful/failed correction/fallback,
missing/non-finite evidence, bad candidates, provider cost errors, cancellation
and timeout have tests. Reference spies and mock hidden-label perturbations
exercise online/offline isolation. Grid adaptation is a callback extension point,
not a demonstrated native adaptive-mesh algorithm.

## Fixed domain decomposition and transient limits

The task decision is overlapping multiplicative algebraic Schwarz on the same
conforming native FEM system. Two strips cover x<=.625 and x>=.375; each local
principal system corrects the current global residual using classical LU.
Shared DOFs impose a single interface trace. Flux consistency is variational and
tested through the global discrete residual; P1 elementwise flux jumps are not
asserted zero. Stop at relative residual 1e-9, 40 sweeps or the time cap. Local
failures and poor neural initialization are explicit and recoverable through
separately recorded full fallback. No learned interface model is introduced.

A separate development-only local-proposal path restricts the frozen global
network's output to each strip on the first sweep. It retains a proposal only
if the global discrete residual strictly decreases, then performs the classical
local correction. This is reuse of a global predictor, not a trained arbitrary-
subdomain operator. All four genuine neural local proposals across two validation
queries were rejected, as were all four deliberately bad proposals; final success
came from classical corrections. The negative result does not demonstrate useful
neural local acceleration. A conservative test-only proposal exercises acceptance.
The separate study took 6.41 s / 984124 KiB and is not added retrospectively to the
frozen final comparison. Its local source/data live in `.local/t007-local-02/`.

The fixed-partition tests compare against the global native solve, inject bad
initial fields and failed local blocks, and exercise sweep/time caps. Actual
neural-initialized and classical Schwarz are included in the frozen comparison.

Short-horizon classical heat uses native P1 backward Euler and the same strip
coupling. A 32-step check found accumulated field difference 2.27e-8 against
global BE, failing the predeclared 1e-8 agreement gate. Tightening only transient
subsolve residuals from 1e-9 to 1e-12 fixed that gate; elliptic defaults did not
change. Tests cover energy decay, same-step fallback and unrecovered failure.
The n=8 diagnostics have continuous errors around 3.38–4.18%, and remain
**unqualified** relative to the .5% reference-label gate. Mixed space/time errors
do not establish temporal order; no threshold was relaxed.

Periodic 1D transport uses synchronous old-state face fluxes across two fixed
halves, exact prescribed initial cell averages and CFL<=.5. Positive/negative
velocity tests match the global upwind update exactly and conserve mass to
roundoff. At n=128, relative continuous error increases from 1.4965% initially to
2.8040% at T=.25. Coupling correctness is distinct from these coarse accuracy
limits. There is no trained transient neural predictor, calibrated transient
policy, learned partition or long-time reliability claim.

## Frozen comparison

All methods use the same seven problems and supplied query P1 geometry. Continuous
targets are 5% per ID instance and 10% per OOD instance. No failed case or slow
repeat is dropped. The reference generation retained the unchanged .5% ID/1% OOD
label-admission thresholds. All methods executed successfully on these cases.

| Method | Four ID mean / worst | Parameter OOD | Boundary OOD | Geometry OOD |
|---|---:|---:|---:|---:|
| Neural | 2.7819% / 6.1625% | 2.3696% | 2.2743% | 22.2662% |
| Full hybrid | 1.3127% / 1.6810% | 2.3696% | 2.2743% | .3005% |
| Classical / correction / converged Schwarz | about .29% / .30% | below .31% | below .31% | about .3005% |

The full hybrid accepts five neural candidates and corrects two per seven queries;
there are zero nominal fallbacks and zero observed false accepts. Each corrected
case would otherwise fail its declared target, so no unnecessary correction or
fallback is observed in this tiny set. Correction without policy solves all seven,
including five already within target. Real one-iteration native failures and full
fallback recovery are covered separately by tests; they are not counted as
nominal successes. These counts are seven independent cases, not 21.

| Method | Median online milliseconds | Observed min–max milliseconds |
|---|---:|---:|
| Classical | 26.45 | 23.39–28.67 |
| Neural, supplied query geometry | 16.92 | 14.14–29.46 |
| Neural + correction without policy | 57.30 | 49.44–220.65 |
| Full hybrid | 62.55 | 54.03–100.28 |
| Classical Schwarz | 28.85 | 25.79–33.46 |
| Neural-initialized Schwarz | 57.74 | 52.79–67.36 |

Native assembly is charged once to native routes; neural-only assumes supplied
query geometry. Shared model load plus existing-data verification took 1.83984 s.
The whole comparison command took 22.24 s, peak process RSS 990456 KiB. Per-route
memory counters are process high-water marks, not isolated allocations. Imports,
JIT and teardown are included in process totals but not separately isolated.
These are warm-process observations with variable cache/setup effects, not a
controlled cold/warm benchmark. CG/Jacobi follows the previously verified
tolerances; there is no hardware-specific classical tuning or speedup claim.

The measured full hybrid is slower than classical. An illustrative linear
lifecycle calculation charges 39.19984 s of selected-lineage label/train/
calibration/recovery/load fixed costs to hybrid, then uses the measured medians.
Its slope is also higher, so **no finite hybrid break-even exists under those
assumptions**. Earlier discarded experiments, extra failed preflights, QA and
unmeasured project work are excluded; it is not total project cost or measured
large-pool throughput. Figure/CSV/JSON are under `.local/t008-delivery-01/`.

## Reproduction and delivery gates

Exact commands and prior failure/recovery records are in the owning task cards
and [command registry](../COMMANDS.md). Raw immutable evidence lives in
`.local/t005-autonomous-01/`, `.local/t006-autonomous-03/`,
`.local/t007-transient-02/`, `.local/t008-comparison-01/` and
`.local/t008-delivery-01/`. No weights or generated datasets enter Git.

Delivery includes source, tests, configurations, generators/readers, trained
weights, protocol/criterion freezes, access audits, raw predictions, stratified
CSV/JSON, lifecycle figure, and private checksum/backup/restore evidence. The
source snapshot is dirty and uncommitted; no commit identity is fabricated.
Installed dependency metadata is inventoried, but no project license or owner/IP
distribution permission is invented. No publication or upload is authorized.

The earlier delivery snapshot had not reconstructed the scientific environment;
the authorized CPU reconstruction below now supplies that bounded evidence.
Public CPU/GPU adapter portability, multi-rank MPI, remote CI, population accuracy/risk claims, broad three-PDE neural
comparisons and final owner/client review remain unverified or pending. Existing-
environment source replay is distinct from clean-environment reproduction.
T005's development target remains unmet; independent T006/T007 work does not
erase that limitation. See the task acceptance matrices for current statuses.

## Requirement evidence index

| Requirement | Evidence and limit |
|---|---|
| R01 | T003 shared contracts/core-only import; current optional boundaries tested |
| R02 | Approved T004 three-PDE definitions/references; bounded transient coupling above |
| R03 | T002 unchanged convergence plus T004 reference matrices; new native correction tests |
| R04 | T005 checkpoint/resume/fresh inference; explicit CUDA adapter parity; 5% development target unmet |
| R05 | Frozen original memberships, separate calibration, predeclared final-role access audits |
| R06 | Four-case calibrated criterion, empirical limitations, seven-case offline false acceptance |
| R07 | Bounded controller/failure tests, native correction/fallback, explicit runtime/reference statuses |
| R08 | Fixed Schwarz global comparison, failed blocks, short classical transient extensions |
| R09 | Frozen paired Poisson six-method comparison; no full-population/three-PDE neural claim |
| R10 | Scoped process/stage costs, slow repeats retained, lifecycle scenario; no speedup |
| R11 | Private source/config/model/data inventory and backup/restore; rights review pending |
| R12 | Local regressions, restored source and new isolated installed-wheel CPU reconstruction; final review pending |

## Final local verification

Current-tree regression:126 core tests and32 numerical/optional tests, no skips;
Ruff lint/format and strict mypy33 files pass. CPU execution reporting now times
preprocessing as well as forward/export. Historical comparison outer timings were
already inclusive; historical inner execution fields are narrower and unchanged.

Private archive `.local/t008-backup-02/source-model-data.tar.gz` contains679 files
and10078110 bytes, SHA256
`777b3b32d24ac4a1f3db32f228820afe8cff76e1e6a4b307aa8041eba751a41b`.
Every restored byte matches inventory. Six restored-source checks passed:126 core,
32 native/optional tests including CUDA, fresh inference with exact prediction
equality, hybrid example, context, and no ancestor-Git reliance. This uses existing
dependencies and does not certify clean scientific reconstruction. Archive capture
precedes this documentation-only outcome record. No source changed after capture.

Final task dispositions: T005 Ready for review (5% development target unmet),
T006/T007 Done for their documented bounded engineering criteria, T008 Blocked
on authorized clean reconstruction and owner/rights/final review. All remaining
limits above remain in force; no released final-label tuning or publication.

## Authorized isolated CPU reconstruction

The owner's follow-up authorized the procedure in
[the reconstruction record](../development/reconstruction.md), which was written
before installation. A new prefix reconstructed all425 exact Conda native
artifacts, then seven reviewed hash-pinned pip additions and a newly built project
wheel. Python3.14.8/DOLFINx0.11.0/PETSc3.25.6/OpenMPI5.0.11/NumPy2.5.4 match;
Torch2.14.1+cpu intentionally replaces the CUDA build only in this new CPU replay.
No protected environment changes. Actual loaded native libraries and installed
package originate in the new prefix; JIT caches and source are isolated.

Installed-wheel replay:126 core pass;31 numerical pass, one CUDA-only skip.
Fresh neural and hybrid outputs have max nodal difference0, below predeclared
1e-12/1e-10 tolerances, with equal canonical field hashes and identical hybrid
actions/statuses. Four-grid Poisson errors/rates exactly match the original record.
The checkpoint, query, criterion and original snapshot/metadata hashes are unchanged.
No calibration, final or OOD labels enter tuning or the inference replay.

Measured artifact fetch/verification135.14s; native installation88.73s; pip wheel
download3.98s/install16.78s, with an earlier metadata/network preflight20.49s.
Wheel build/install.77/.92s; core test2.40s, numerical test19.16s; fresh inference
3.28s, hybrid5.34s whole processes. Cached public Conda archives were checksum-
verified and copied, not installed-environment cloning; no cold-network throughput
claim follows. Numerical process peak685308KiB. All failures and setup omissions
are retained in the reconstruction record, including a corrected test-only
installed-wheel isolation assumption. No production numerical code changed.

T008's clean-environment acceptance gate is now PASS for serial Linux x86_64 CPU
on this host. GPU environment reconstruction, another OS/architecture, multi-rank
MPI and remote CI remain unverified. The native import maps host libcudart13.3.29;
its optional/required status on a CUDA-free host has not been tested. Runtime
hashes/import sequence are recorded, not a CUDA-free-machine or GPU certificate.
T008 stays Blocked at final owner/rights and
explicit-limit acceptance; the neural5% target remains unmet. Earlier statements
of reconstruction pending describe the pre-authorization snapshot.

## Current source/evidence inventory boundary

The [refreshed inventory](../delivery/README.md) selects current source, tests,
configuration, approved benchmark/protocol documents, report and reviewed
aggregate/test evidence. It replaces backup02 as the active selection, retaining
earlier private archives unchanged. Weights, datasets, private experiment trees,
installed environments and raw snapshots are intentionally excluded pending
owner review; this inventory is not a complete trained-model/data distribution.
The detached verification receipt identifies the exact checked snapshot/counts/
hashes. Rights review remains incomplete: the six-package metadata sample is not
a complete transitive-license/notice audit or an ownership/redistribution approval.
T008 remains Blocked and the5% development target remains unmet.
