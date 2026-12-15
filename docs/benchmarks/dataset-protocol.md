# Dataset Protocol v1: splits and manifest

- Status: Approved for bounded research and development; ACCEPT WITH EXPLICIT LIMITATIONS
- Protocol: `t004-pilot-v1`; dataset schema ID `scientific-solvers.dataset`, version 1
- Related: [benchmarks](README.md), accepted [run-record principles](../architecture/decisions/ADR-0003-poisson-pilot-api.md)

## Scope and release boundary

The owner accepted the bounded v1 schema with explicit limitations on 2026-10-21. The machine contract retains `DEVELOPMENT_ONLY` mode and the serialized literal `protocol.status=PROPOSED`. Keep that literal to read frozen data. Changing it requires a separately reviewed revision.

Obtain authorization before creating production groups or labels. Freeze allocation, parameters, metrics, references, normalization and calibration together. A semantic change after evaluation requires a new approved protocol and disjoint final groups. Run-record schema v1 is unchanged.

## Instances, groups and memberships

One independent draw of physical parameters/initial profile and geometry is a
base instance. Give it a stable group ID before solving or sampling. Every
mesh refinement, amplitude-rescaled augmentation, checkpoint, patch, shifted
window and repeated solver attempt derived from it inherits that group and
split. Refinement levels are not independent samples. All copies of a canonical
physical instance must be deduplicated before assignment, even if named by
different seeds. Fixed Fourier basis functions shared by the manufactured
families are not independent datasets or evidence of broad generalization.

Development roster per PDE. Production sizes require a separate decision.

| Role | Independent groups | Permitted reference use |
|---|---:|---|
| train | 32 | Supervision and fitting input/output normalization |
| validation | 8 | Model/hyperparameter selection; no calibration or final reporting |
| calibration | 8 | Reliability/threshold fitting after model selection |
| final_id | 8 | Frozen offline assessment only |
| final_ood_parameter | 8 | Frozen offline assessment under declared parameter shift |
| final_ood_condition | 8 | Frozen boundary/initial-condition shift |
| final_ood_geometry | 8 | Frozen same-topology geometry shift |

Total 32+6*8=80 independent instances per PDE (one group per independent
instance), 240 across all three PDEs. Frames, mesh levels, patches and attempts
do not increase this count. This is an engineering
pilot size, inadequate to certify rare-failure rates or broad 5%/10% claims.
Large production counts require measured cost and an approved statistical plan.
Previously exposed development groups are outside this pool and must
never be relabelled as untouched final tests.

These counts are appropriate for a first end-to-end plumbing dataset once
reference/reader checks pass: all seven roles are exercised while storage and
generation remain bounded. They are not sufficient evidence for neural
generalization or reliable tail calibration, even for these simple families.
Eight calibration cases give rank resolution 1/(8+1), about 11.1%; do not claim
95% tail calibration from an ordinary finite sample quantile. Even zero failures
among eight independent final cases gives a one-sided 95% binomial upper bound
1-0.05^(1/8), about 31.2%, under that statistical model. Per-sign transport
subgroups have only four cases. Final reports must state these limitations;
statistical sample-size increases need a predeclared target and new untouched
groups, never reuse final labels to tune the method. Start with development
fixtures, then Poisson's 80-case pilot after explicit generation approval;
heat/transport pools wait for their own accuracy and cost gates.

Deterministic allocation:

1. Fix protocol revision, benchmark ID, seed=20261021, integer instance index,
   split counts, parameter distributions and OOD axes before reference generation.
2. For each benchmark form ID strings `benchmark-id:20261021:index` for
   index 0..79. Sort by SHA-256 of the UTF-8 string `t004-pilot-v1:split:` plus
   that ID (tie-break by ID), then assign contiguous blocks of the counts above.
   This is a specified SHA-256 allocation, never Python's randomized hash().
3. Draw input parameters from an independently domain-separated digest
   `t004-pilot-v1:parameters:` plus ID, using a documented fixed-point integer
   grid (millionths), component indices and rejection rules; store the actual
   integers, scales and derived numeric values. Map each role into its ID or
   OOD domain. Publish exact memberships/hashes before computing labels.
   Balanced velocity signs are stratified within each role for transport.
4. Reject duplicate physical instance identities across roles before solving;
   redraw using an incremented, recorded counter rather than moving the split.
   No mesh, time or augmentation derivative may change role. Uniform sampling
   within the bounded domains applies to this roster; corners are separate
   development fixtures and cannot tune final-test thresholds.

The
component labels are physical parameter names, counter starts at zero, and the
UTF-8 payload is `t004-pilot-v1:parameters:<ID>:<component>:<counter>`.
Interpret its SHA-256 digest as an unsigned big-endian 256-bit integer v.
For an inclusive fixed-point range [lo,hi], let r=hi-lo+1; reject values
v>=2^256-(2^256 mod r), incrementing the counter, otherwise draw lo+(v mod r).
All scales are 10^6; phase uses integers 0..999999. Fixed defaults are recorded
explicitly. Roles are assigned in the table order after split-hash sorting.
For transport, alternate negative/positive sign in each role's sorted IDs
(16/16 for train and 4/4 for eight-case roles), then draw positive magnitude.
For Poisson parameter OOD alternate the low/high kappa branches (4/4).
Within-branch draws are uniform. Record every component/rejection counter.
The implemented sampler uses development identities only.

For all OOD populations shift exactly one named axis, retaining other ID
domains; geometry/condition formulas make corresponding reference changes as
specified in each PDE card. OOD final groups have independent base identities
from every ID role. No OOD development/calibration data are currently planned;
if needed, allocate new disjoint groups under a protocol revision before
looking at final labels. Combined shifts need a separately named population.

Single-axis transformations (all other inputs retain ID domains):

| PDE | Parameter OOD | Condition OOD | Same-topology geometry OOD |
|---|---|---|---|
| Poisson | kappa in [0.25,0.4] or [2.5,3] | Constant Dirichlet b in [0.25,0.5]; add b to reference, retain forcing | Rectangle width L in [1.25,1.5]; x/L modes and corresponding forcing coefficients |
| Heat | kappa in [0.15,0.2] | Ambient b in [0.25,0.5]; shift IC, boundary and reference together | Rectangle width L in [1.25,1.5]; x/L modes and corrected decay eigenvalues |
| Transport | abs(c) in [1.5,2], balanced signs | Add gamma*sin(6*pi*(x-phi)), gamma in [0.25,0.5], to IC/reference | Periodic interval length L in [1.25,1.5]; x/L modes and phase c*t/L |

The source-based coefficient/boundary-shift category is exercised by boundary
shifts for Poisson/heat and IC shift for transport. No spatially heterogeneous
coefficient or nonperiodic-inflow claim is made. Report each transformation separately.

Fit normalization only on train inputs/targets, then freeze its statistics and
source-membership hash. Validation selects a model; calibration alone fits
reliability rules. Final ID/OOD labels must not influence either. Runtime input
artifacts contain physical query information (forcing/coefficients/IC/BC,
geometry, requested times); references, realized errors and final labels live
in separate offline artifacts. A runtime loader must never expose
reference fields, paths or reference-store credentials. A seed is provenance,
not an access-control barrier: keep final reference stores inaccessible during
runtime evaluation. Analytic references are not silently imported into runtime
candidate generation. Approved supervised training remains legal.

Normalization rules: per-PDE/per-channel mean and standard deviation from train
only, with each independent instance equally weighted. For spatial fields use
physical-volume weights; for time-dependent fields use the stated checkpoint
weights normalized by T. Scalar parameters receive equal instance weights.
If train standard deviation <=1e-12, record a constant-channel flag and use scale
1, not a fitted value from another role. Freeze statistics, weighting convention,
training membership hash and normalization artifact hash before validation.
Never clip OOD inputs to training bounds or refit statistics on calibration/final
data. The intended model/representation may require a new normalization revision;
it may not silently change this rule during final evaluation.

Calibration follows a fixed model/normalization revision selected on validation;
fit declared indicators/thresholds only on calibration references, then freeze
their configuration and artifact hashes. If the model changes, invalidate and
redo calibration on designated calibration data; do not inspect final labels.
Any OOD guarantee needs separate, predeclared OOD calibration/development groups;
ID calibration alone is not an OOD accuracy guarantee. Before final evaluation
freeze model, criterion, indicator, threshold, normalization, query inputs,
observation times and all relevant hashes. Restrict final-label access to the
offline assessor and log access/evaluation attempts; a seed/hash does not enforce
that separation by itself. Repeated final evaluation cannot become model tuning.

## Verification and resource limits

Test deterministic regeneration, role counts and physical duplicates, grouping across meshes and time windows, wrong-role access, label perturbation, train-only normalization, corrupted artifacts, failed attempts, malformed input, unsupported versions, concurrent creation and interrupted writes. Verify all three PDE families.

Before approving a whole pool, measure a separate <=8-case development batch
for Poisson (<=60 s), <=2 heat parameter cases (<=60 s), and <=8 transport
trajectories (<=10 s), with all intended reference/checkpoint/storage stages.
The initial development probes use n<=64 for Poisson, n<=32 and at most
128 steps for heat, and N<=512 and T<=0.25 for transport. Higher-resolution
reference and refinement studies have separately declared budgets.
Stop at the cap or an accuracy/failure issue; do not silently reduce accuracy
or expand resources. Use measured time/bytes per successful and failed attempt
to budget the next release; keep train/validation/calibration/final membership
boundaries unchanged. Only Poisson proceeds first after owner authorization.

Cost records must include hardware/CPU/rank/thread identity, source and protocol
hashes, parameters, grid/steps/checkpoints, imports/JIT/setup, evolution/solve,
sampling, offline assessment, hashing and I/O times, wall-time scope and status,
bytes read/written, and peak memory if actually measured. Record unmeasured
fields as absent/NOT MEASURED, never zero. Avoid double-counting nested timers;
use the whole-process wall timer as an independent total. Current probes are
single-run feasibility observations, not pinned/repeated speed benchmarks.

## Bounded dataset v1 implementation (approved with explicit limitations)

`scientific_solvers.dataset` now provides reusable standard-library sampling,
generation, catalog validation, reading, normalization and access-freeze functions.
`scripts/t004_generate_dataset.py` connects these functions to the existing
parameterized native Poisson/heat and conservative periodic transport solvers.
It is a repository-root CLI, not an installed entry point.

The implemented catalog uses `scientific-solvers.dataset`, exact integer version
1 and DEVELOPMENT_ONLY mode. The nested fields are listed below.

| Field | Implemented nested contract |
|---|---|
| schema_id/schema_version/dataset_id/mode | Exact dataset v1 and DEVELOPMENT_ONLY; nonempty dataset ID |
| protocol | id, PROPOSED status, hashed specification, continuous-relative-L2 metric, four checkpoints and norm floor |
| source/versions | Revision, dirty flag, hashed source/spec bundle, hardware/rank/thread scope; relevant package versions |
| split_policy | Seed, SHA-sort development allocation, exact development role counts, fixed-point draw revision, train-only fit role |
| memberships | Unique physical group, one role and its sample IDs |
| instances | Base/physical/sample IDs, PDE, role, fixed-point draws with rejection counters, active parameters, canonical flag, requested times, predeclared configurations, input descriptor, qualified attempt or null, terminal label status and cost |
| attempts | Unique attempt/sample IDs, configuration, execution, assessment, label status, field/report links, retry predecessor/reason and cost |
| artifacts | Unique id/relative filename, actual SHA-256/byte size, exact strict-json-v1 format |
| normalization | Per-PDE hashed training statistics or explicit null when no qualified training data exist |
| cost | Scoped generation wall/solver-assessment/quality/storage times, byte count and available process peak RSS |

PDE/revision specifications and parameters define geometry, forcing, BC/IC and
reference identities without duplicating them in mutable schema fields. Field
payloads carry explicit P1 coordinates/connectivity or P0 edges, dtype, times
and values; readers validate finite values, connectivity/positive areas, total
P1 area, monotone edges and shapes. This is structural validation of the
supported native output, not an arbitrary-mesh coverage theorem. Descriptor
shape/dtype declarations are therefore in the validated field payload, not
redundantly in artifact descriptors. Unknown catalog/nested contract fields,
unsupported versions, boolean numeric impostors, non-finite/overflowed JSON,
duplicate JSON keys, invalid links, escaping/symlink artifact paths and corrupt
bytes are rejected. Opaque backend reports are separate hashed artifacts;
readers cross-check their assessment/status against the typed catalog.

Sampling computes an in-memory 80-ID development roster per PDE using the
specified SHA sort and 32/8/8/8/8/8/8 counts. It solves/publishes only explicitly
selected views, capped at twelve; the CLI selects nine, not a full pool.
`development:` IDs are disjoint from future production memberships. Fixed-point
millionth draws, signed transport strata, low/high Poisson OOD branches and
rejection counters are reproducible. Duplicate physical draws are redrawn with
incremented recorded counters, retaining the role, up to a bounded rejection
budget. Physical identity excludes mesh/window; derived views must match the
sampler's physical inputs and inherit role. Exactly one canonical view per
group prevents repeated meshes/windows from overweighting normalization.
Amplitude augmentation beyond these fixed physical draws is not implemented.

Each view declares at most three configurations before execution. Every attempt
is retained, including its measured cost and raw report. Execution SUCCESS is
independent of assessment PASS/FAIL/UNVERIFIED. Label statuses are QUALIFIED,
ACCURACY_FAILED, EXECUTION_FAILED and UNVERIFIED; retry_of/retry_reason explicitly
link subsequent attempts. Only finite usable candidates with a fully available
continuous assessment satisfying <=0.005 ID or <=0.01 OOD are qualified.
Transient admission uses the maximum over positive checkpoints; the initial
measurement remains recorded. Unknown/near-zero references give UNVERIFIED with
absent relative measurements. Failed execution has no final field. Exhausted
retry budgets never relax a gate or promote a coarse field. Qualified labels
remain numerical approximations assessed against the primary continuous analytic
reference, not exact ground truth; especially, upwind is not promoted to an
exact transport reference. This does not certify the unsampled populations.

`read_inputs(root)` reads a separate strict input index and input artifacts only;
it never opens the offline catalog/reference/normalization store. Offline
`DatasetReader(root, purpose, freeze)` exposes public memberships without held-out
errors and returns labels only for the permitted role: train, validation,
calibration, or frozen evaluation of final_id/three OOD populations. Validation
requires existing training normalization. Calibration requires a selection freeze;
evaluation additionally requires a calibration artifact identity. Freezes bind
the exact catalog and normalization hashes plus selected model/criterion hashes.
Returned membership mutations cannot grant access, unqualified labels are refused,
and catalog changes invalidate open readers. Access logs can be exclusively
exported. These controls test workflow separation, not hostile-process security;
the offline catalog/files must reside in a separate restricted store/OS identity
for genuinely sealed final evaluation. Development directories use mode 0700.

Normalization uses only qualified canonical training labels, equal independent
instance weights, physical P1/P0 volume integrals and trapezoidal time weights,
plus training-only scalar parameter channels. Constant channels use scale one
and an explicit flag at spread <=1e-12. Readers recompute the statistics from the
recorded training memberships and verify hashes before accepting normalization.

Reproducibility compares input identities/parameters, declared solver configurations,
statuses, continuous measurements and exact field-artifact bytes. Catalog bytes
and timing-bearing report hashes intentionally vary with measured cost and source
state. Two independent three-PDE native generations produced the same scientific
reproducibility digest, with one failed heat attempt and two coarse accuracy
failures preserved in each run. This is local serial real-float64 evidence,
not a cross-platform byte-reproducibility guarantee.

Cost records exist per attempt and per instance, retaining failed and retry
costs. Native import/setup/solve/continuous assessment are measured together;
quality/field validation and field/report storage have separate timers. Instance
wall time includes input creation. Catalog generation cost stops before final
catalog validation/publication. A separate versioned `generation-cost.json`,
bound to the catalog hash, measures generation plus readback/hash/normalization
verification and audit. Its own write is excluded; an external process timer
includes it. Peak RSS is a Linux process high-water mark, not an isolated
per-instance increment. The final nine-instance run: 18 attempts, one execution
failure, eight accuracy failures, nine retries, nine qualified labels; 3.50 s
external wall, peak RSS 197,828 KiB, 53 files/1,288,668 bytes including the cost
report. No full-pool throughput is inferred.

Publication remains exclusive and non-crash-atomic. I/O errors propagate;
interrupted directories without a valid complete catalog are refused. Existing
paths and concurrent creators cannot overwrite successful artifacts. Automatic
recovery/resume, full production generation and authentic held-out final tests
remain outside this bounded increment.
