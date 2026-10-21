# Proposed dataset splits and manifest

- Status: Proposed; schema and counts require owner approval
- Protocol: `t004-pilot-v1`; dataset schema ID `scientific-solvers.dataset`, version 1
- Related: [three candidates](README.md), accepted [run-record principles](../architecture/decisions/ADR-0003-poisson-pilot-api.md)

## Review freeze and release boundary

The rules below are the fixed proposed review baseline for this T004 increment,
not an owner-approved production freeze. Approval must precede actual input
membership generation and reference labels. Preserve allocation/parameter,
metric, reference, normalization and calibration revisions together; no semantic
change after examining final results without a new approved protocol ID and
new disjoint final groups. Run-record schema v1 is unchanged. The owner later
authorized the small DEVELOPMENT_ONLY fixture below; no full catalog/loader
implementation or real final-test generation is included here.

## Instances, groups and memberships

One independent draw of physical parameters/initial profile and geometry is a
base instance. Give it a stable group ID before solving or sampling. Every
mesh refinement, amplitude-rescaled augmentation, checkpoint, patch, shifted
window and repeated solver attempt derived from it inherits that group and
split. Refinement levels are not independent samples. All copies of a canonical
physical instance must be deduplicated before assignment, even if named by
different seeds. Fixed Fourier basis functions shared by the manufactured
families are not independent datasets or evidence of broad generalization.

Proposed first protocol-sized pool per PDE, not generated or authorized yet:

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
Development diagnostics already run in T004 are outside this pool and must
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

Proposed deterministic allocation:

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
   within the bounded domains is the initial proposal; corners are separate
   development fixtures and cannot tune final-test thresholds.

Resolve the parameter-draw details before implementation as follows: the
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
These rules specify a future deterministic sampler; it has not been run to
create any final instances.

For all OOD populations shift exactly one named axis, retaining other ID
domains; geometry/condition formulas make corresponding reference changes as
specified in each PDE card. OOD final groups have independent base identities
from every ID role. No OOD development/calibration data are currently planned;
if needed, allocate new disjoint groups under a protocol revision before
looking at final labels. Combined shifts need a separately named population.

Frozen proposed single-axis transformations (all other inputs retain ID domains):

| PDE | Parameter OOD | Condition OOD | Same-topology geometry OOD |
|---|---|---|---|
| Poisson | kappa in [0.25,0.4] or [2.5,3] | Constant Dirichlet b in [0.25,0.5]; add b to reference, retain forcing | Rectangle width L in [1.25,1.5]; x/L modes and corresponding forcing coefficients |
| Heat | kappa in [0.15,0.2] | Ambient b in [0.25,0.5]; shift IC, boundary and reference together | Rectangle width L in [1.25,1.5]; x/L modes and corrected decay eigenvalues |
| Transport | abs(c) in [1.5,2], balanced signs | Add gamma*sin(6*pi*(x-phi)), gamma in [0.25,0.5], to IC/reference | Periodic interval length L in [1.25,1.5]; x/L modes and phase c*t/L |

The source-based coefficient/boundary-shift category is exercised by boundary
shifts for Poisson/heat and IC shift for transport. No spatially heterogeneous
coefficient or nonperiodic-inflow claim is made. These specific transformations
and their separate reports require owner approval; none was generated here.

Fit normalization only on train inputs/targets, then freeze its statistics and
source-membership hash. Validation selects a model; calibration alone fits
reliability rules. Final ID/OOD labels must not influence either. Runtime input
artifacts contain physical query information (forcing/coefficients/IC/BC,
geometry, requested times); references, realized errors and final labels live
in separate offline artifacts. A future runtime loader must never expose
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

## Versioned manifest proposal

This is a design, not an implemented schema/reader. The dataset catalog has its
own schema identity and does not pass through the existing run-v1 validator.
Keep run-v1 unchanged: it accepts only its declared Poisson/P1 metrics and
quadrature options. A transient/finite-volume execution record needs a separately
reviewed extension/schema before claiming machine-readable compatibility.
Compatibility here means shared identities, status semantics, provenance,
strict JSON and artifact-link principles, not accepting new fields in run-v1.

Proposed exact top-level fields:

| Field | Type / meaning |
|---|---|
| schema_id, schema_version | Exact string `scientific-solvers.dataset`; exact integer 1, not bool/float |
| dataset_id | Nonempty immutable identifier including protocol revision and population |
| protocol | Object: id, status (PROPOSED or APPROVED), specification artifact identity/SHA-256, metric/checkpoint/near-zero policy identifiers |
| source | Object: revision, dirty boolean, source-bundle artifact identity/SHA-256; dirty commit alone cannot reproduce a run |
| versions | Nonempty mapping of relevant package names to versions; hardware identity belongs with measured cost evidence |
| split_policy | Object: seed, algorithm/version, group/dedup rule, role counts, parameter-distribution revision, OOD definitions, normalization-fit role |
| memberships | List: group_id, one role, optional OOD axis, list of sample_ids; unique IDs and no group in multiple roles |
| instances | List: sample_id, group_id, benchmark ID/revision, canonical input-parameter integers/scales, geometry, BC/IC descriptions, representation, requested times, input artifact descriptors, separate offline reference descriptors |
| attempts | List: attempt_id, sample_id, method/configuration, execution, optional run-record artifact descriptor, final solution descriptor or null, offline assessment descriptor or null, measured costs |
| artifacts | List of descriptors with unique id, relative URI, SHA-256, byte size, content/representation version, dtype, axes/shape and observation-time/geometry identity where relevant |

Use explicit nested required-field sets in the eventual schema; unknown fields
and unsupported schema versions are errors, not silently ignored extensions.
Do not store native solver objects, secret-bearing environment exports or
machine-specific absolute paths. Reject traversal/absolute artifact paths;
resolve local URIs inside the dataset root and verify content hashes/size before
reading arrays. Each representation defines axes: Poisson values [node], heat
[time,node], transport [time,cell], with geometry/connectivity stored separately.
Float64 little-endian arrays or strict small JSON fixtures are candidates;
binary format choice still needs owner approval. Hash actual bytes, not a
pretty-printed equivalent. Do not invent checksums before artifacts exist.

Every attempted sample remains listed, including failures. Execution uses the
existing SUCCESS/FAILED/TIMED_OUT/CANCELLED vocabulary, producer ID, elapsed
time/scope, message and method-specific details. A successful generation has a
finite usable final artifact; unsuccessful execution has none. A missing
reference is UNVERIFIED with absent reference-dependent measurements; it does
not repair execution failure. Offline assessments have independent
PASS/FAIL/UNVERIFIED, scope, named metric, criterion/threshold, reference identity,
available measurements and quadrature/integration provenance. Dataset membership
never means accuracy PASS. Runtime actions, if later recorded, use only
ACCEPT/ADAPT/CORRECT/FALLBACK and cannot accept unsuccessful final execution.

Validate the whole tree and cross-links before writing; reject NaN, infinities,
overflowed decoded numbers (e.g. 1e999), duplicate keys, cycles, non-JSON types,
boolean numeric impostors, malformed shapes/times and mismatched group/split IDs.
Serialize completely with allow_nan=False, then exclusively create the output.
Existing paths/concurrent creators must not overwrite anything. Exclusive
creation is not crash-atomic; a failed write may leave an incomplete file.
Readers reject incomplete manifests or hash mismatches; never infer success
from file existence. Approved protocol changes get new IDs/files, preserving
older memberships/manifests. Source, spec and artifact hashes are required
before publishing a generated catalog, not fabricated in this design document.

## Required implementation tests and resource decision

After approval: deterministic regeneration; exact role counts; group/physical
duplicate isolation; all checkpoint/mesh derivatives retain role; wrong-role
reference access denied; final-label perturbation cannot change runtime output;
normalization fit rejects non-train IDs; corrupt/missing artifact/hash handling;
tiny per-PDE reference/metric fixtures; failed-attempt retention; unsupported
versions, malformed/non-finite/overflowed JSON, duplicate keys, round-trips,
existing-path/concurrent creation and interrupted I/O. None of these dataset
schema/loader tests is claimed implemented by T003's run-record tests.

Next experiments are capped separately in each PDE card and remain pending
approval. Analytic labels are cheap but not a production-solver timing baseline.
Report setup/import/JIT, solve/step, sampling, offline assessment and storage
times separately; count shared costs once. No model training, large data
generation, GPU or remote execution is part of this task increment.

## Small-scale cost estimate before any generation approval

The 80-instance pools are proposed ceilings for an engineering pilot, not
approved production volume. The following are scenarios from one local machine,
not measured parameter/OOD batch throughput:

| Scenario | Arithmetic estimate | Missing evidence |
|---|---|---|
| 80 Poisson solves at existing n=64 base point | 80*0.187217 s ~=15.0 s plus the observed initial call ~4.3 s | Parameter/boundary/rectangle changes, JIT variation, reference and storage overhead |
| 80 heat trajectories at n=16, 64 steps | 80*0.768041 s ~=61.4 s plus first-use work not separately estimated | Full parameter/OOD range, n=64 scaling, independent accuracy, source/JIT reuse and I/O |
| 80 transport trajectories at N=512, c=1 | 80*512*256=10,485,760 cell updates at CFL=0.5; prior mixed eight-case diagnostic took 0.013725 s | No measured fixed-resolution batch time; conditions/geometry, full checkpoints, metadata/storage and independent refinement |

Do not combine these timings into a promised full dataset cost: workloads and
accuracy/resolutions differ, and analytic label generation is a different stage
from native solver validation. At that initial stage, full label-generation throughput/I/O and peak
memory were NOT MEASURED; the later bounded solver-backed batch below adds
small-batch measurements only. Four-frame n=64 heat, n=64 Poisson and N=512 transport
at 80 instances each have output-value payloads 10,816,000, 2,704,000 and
1,310,720 bytes, respectively: 14,830,720 bytes total (~14.1 MiB), excluding
input arrays, geometry, diagnostics, JSON expansion and metadata. This is an
array-size calculation, not a measured storage or RAM guarantee.

Before approving a whole pool, measure a separate <=8-case development batch
for Poisson (<=60 s), <=2 heat parameter cases (<=60 s), and <=8 transport
trajectories (<=10 s), with all intended reference/checkpoint/storage stages.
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

## Executed small protocol fixture and its limits

`scripts/t004_dataset_fixture.py` is a standard-library-only experiment with
its own schema `scientific-solvers.dataset-fixture`, exact version 1,
mode=DEVELOPMENT_ONLY and a hard cap of eight instances. It does not implement
the full proposed catalog schema above or change run-v1. All IDs start with
development; mock final/OOD roles are test data, not untouched benchmark groups.
The full 80-role allocation was not generated. Actual fixtures span Poisson,
heat and transport analytic labels on n=8 representations, four transient
checkpoints, one sample each for the three OOD categories, and an invalid
conductivity case with FAILED and no reference artifact. This does not verify
native parameter/OOD accuracy or a solver throughput claim.

Ten unit tests cover schema/type/version/status checks, finite JSON/overflow/
duplicate-key rejection, deterministic regeneration/byte hashes, artifact
corruption/missing files/shapes/paths, cross-role group/physical-ID leakage,
train/calibration role guards, scalar amplitude normalization, input-only
loading under a raising reference guard and perturbed mock held-out labels,
generation/write failure and existing-path refusal. All label-generation
accuracy statuses remain UNVERIFIED: a successful analytic-label write is not
an independent accuracy certificate. Full field/time-weighted normalization,
actual indicator calibration, final-label access controls, complete role/OOD
sampling, concurrent/interrupted catalog publication, cycles and the full
nested dataset schema remain unverified. Run-v1's existing tests do not close
those dataset gaps.

The fixture stores the generator source and exact specification snapshots with
hashes, source revision/dirty flag and Python version. It writes input and
offline-reference artifacts separately, then writes/reads the catalog and checks
byte sizes/hashes/provenance/array shapes. The production proposal's strict
catalog remains Proposed; this is a test consumer for its core principles.
Whole-instance grouping, 80 independent instances per PDE, train-only fitting,
separate calibration, isolated final roles and single-axis OOD definitions
remain unchanged. Snapshot hashes identify the specifications at generation
time even if subsequent evidence text changes.

Final fixture review made canonical physical identity independent of mesh
resolution and observation times. It hashes the PDE and active physical
parameters only; a regression now demonstrates the same physical instance at
a different mesh/time window cannot cross roles under a different group name.
Amplitude augmentations still require inherited group lineage; their full
generator is not implemented. Success/failure counts are derived from actual
records rather than assumed. The final ten tests passed after this refinement.

Actual bounded batch command (exit 0), under 10 s with a NEW directory:

```sh
(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --output .local/t004-readiness-01/dataset-final > .local/t004-readiness-01/dataset-final-cost.json)
```

Measured whole-process wall time 0.10 s; internal end-to-end timer 0.010579 s:
generation/metadata/source-spec snapshots/hashing/artifact I/O 0.008040 s,
catalog write/read/verification 0.002538 s. Seven label generations succeeded
and one invalid-conductivity generation failed explicitly; 22 files total,
107,797 bytes, including the source and specification snapshots. Size accounting
is included in whole-process wall time, not the earlier internal timer stop.
There is no fsync/durability claim. This is a tiny n=8 analytic-label fixture
cost across three PDE representations, not native solver cost, target-resolution
generation throughput or a verified full-pool estimate. Peak memory is NOT
MEASURED. No timings above are multiplied into an asserted 80/240-case cost.
The initial `dataset/` batch and `dataset-cost.json` remain preserved separately
(0.20 s wall, 103,803 bytes) with their original generator/spec snapshots.


## Executed work package C: bounded solver-backed catalog prototype

`scripts/t004_catalog_prototype.py` uses its own schema
`scientific-solvers.catalog-prototype`, version 1, DEVELOPMENT_ONLY, capped at
nine physical groups and twelve views. This supplements the earlier eight-case
analytic fixture; it is not the production dataset schema or a change to
run-record v1. Fixed-seed SHA-256 draws reproduce active physical parameters
and weighted role buckets. They do not implement the production exact-count
80-instance allocation. All mock final/OOD identities are development data.

The executed catalog has nine groups and eleven views, including a mesh variant
of one Poisson training instance and an observation-window variant of one heat
training instance. Physical identity excludes mesh and observation window;
views inherit their registered group's role. Tests reject cross-role mesh and
window variants and duplicate physical groups under different names. Whole
instance lineage, rather than individual cells/checkpoints, determines splits.

Normalization uses only successful, accuracy-PASS, canonical training views,
one per physical group. P1 physical-cell integrals and P0 physical-cell widths
supply field moments; normalized trapezoidal checkpoint weights supply time
moments. Parameter-channel statistics also use training groups only. Constant
channels explicitly use scale one. Calibration requires frozen method and
normalizer hashes. Final-label access requires a permit bound to the frozen
catalog payload; readers reject forged/unregistered views. Runtime loading
reads inputs only, with a test perturbing mock held-out labels. These are
functional in-process access guards, not adversarial Python or filesystem
isolation. No learned calibrator/model or genuinely sealed benchmark was built.

Seven prototype unit tests pass, covering deterministic regeneration and byte
hashes, schema/group validation, both derivative-view leakage cases, canonical
training normalization, calibration/final/freeze guards, reference isolation,
hash corruption and explicit failed-reference handling. Those tests inject
clearly labelled TEST_STUB fields to isolate protocol logic. The separate
measured CLI batch uses actual native Poisson/heat and conservative transport
solvers: Poisson n=32, heat n=32/512 steps, transport N=1024, plus a deliberately
coarser Poisson mesh variant and a forced heat step-65 failure. Of eleven
attempted views, one execution fails with no candidate, and one successful
coarse Poisson view fails accuracy admission. Both remain explicit records;
failed references cannot enter normalizers or serve as accepted labels.

Actual command and result are recorded in T004 and the command registry.
`.local/t004-final-02/catalog-frozen/` contains 45 files, 1,144,973 bytes, including
source/specification snapshots, inputs, fields/reports, hashes, normalizers and
access audit. Internal end-to-end wall time was 3.087584 s, including 2.992066 s
solver/assessment time; independent whole-process time was 3.40 s and peak RSS
202,664 KiB. Internal peak RSS was 198,404 KiB. External timing includes imports,
size accounting and process overhead; no cold/warm or pinned-performance claim.
This is a measured tiny representative batch, not an 80/240-instance throughput
estimate. Earlier evidence/output directories were preserved; exclusive creation
is non-crash-atomic and does not provide fsync/durability guarantees.

Still pending: owner approval, production exact-count sampler/full nested schema,
complete augmentation lineage, hardened final-reference storage, actual learned
calibration, recovery/concurrent catalog publication, accuracy budgets throughout
the populations and measured full-pool cost. The proposed 32/8/8/8/8/8/8 split
remains 80 independent instances per PDE, an engineering fixture with limited
statistical power. All specifications and this protocol remain Proposed.
