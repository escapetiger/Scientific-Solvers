# T005–T008 autonomous execution plan

The [December review](../reports/2026-12-08-acceptance.md) completes delegated
local acceptance. The October authorization and execution history follow.

Owner authorization: 2026-10-22 mission to complete feasible remaining work without
routine approval. No commits, publication, dependency/environment changes or
Claude invocation. Earlier one-task-at-a-time wording does not cancel this
explicit authorization; execute work units sequentially and preserve prior work.

## Entry inventory

Base main ba39981a7b1670abb5b742af7b6b07194c3e9286. Existing uncommitted T005
source/tests, pyproject typing overrides and three documentation files are user
work and preserved. T000–T004 locally accepted. T005 Ready for review: trained
CPU models, qualified 8/4 development labels and exact replay; scaled-input
200-update mean continuous error 9.1089%, 5% target unmet. T006–T008 not started.
No calibration/final labels have yet informed a learned policy. Accepted ADRs
0001–0003 remain unchanged. Conda scientific-solvers/Python 3.14.8 is protected.

## Work queue and acceptance gates

1. T005: make versioned input scaling/checkpoint inference a tested opt-in;
   preserve raw default. One justified scaled-input optimization run within
   original 2000 updates / <=60 s / 2 GiB, unchanged data/initialization/loss.
   Independently reload and test CPU; probe GPU function only if installed
   hardware supports it. Never certify generalization from four validation cases.
2. T006: isolated reference-free parameterized FEniCSx assembly, explicit
   residual/boundary indicators; bounded correction and full fallback. Small
   pure policy/controller with timeout/cancellation/failure trace tests. Freeze
   selected model/criterion before four designated calibration labels; keep
   calibration separate from validation and final labels. Report small-sample
   limitations, false acceptance and correction-without-policy ablation.
3. T007: fixed overlapping algebraic Schwarz partition of the native FEM system,
   explicit interface/coupling and residual stopping; compare classical/global
   solves, neural initialization and bad/failed subsolves. Then implement only
   bounded heat/transport extensions supported by evidence; unsupported capability
   remains explicitly incomplete, not a fabricated pass.
4. T008: freeze small comparison protocol before any final reference access;
   four-way paired repeated classical/neural/correction/full-policy runs, raw
   stage/total costs, accuracy, failures, memory and lifecycle-cost artifact.
   Inventory source/config/weights/provenance and back up/restore local artifacts.
   Clean-environment reconstruction and final owner/license review are real
   external gates: no dependency/environment mutation or publication is authorized.

## Limits and recording

New ignored output directories only; prior .local/t005-* evidence immutable.
Core imports retain no scientific/ML frameworks. No benchmark equations, ranges,
splits, label thresholds or accepted ADR changes. No universal policy hierarchy.
Each work unit records exact commands, return codes, artifacts/hashes, failures,
resource measurements and next action here and in the owning task. A negative
model target does not prevent independent T006/T007 implementation.

## Current work unit

Initialization/read sets inspected. Next: confirm environment/GPU, capture entry
file hashes, implement opt-in scaling with tests and run bounded T005 optimization.
No new test or experiment outcome is claimed yet. Task completion requires actual
acceptance gates; owner/client acceptance is never invented.


## Work-unit record: T005 and T006 foundation

T005 opt-in checkpoint transform implemented in deeponet.py/_deeponet_torch.py;
raw default unchanged. Focused optional tests: 6 passed (2.72 s), including
scaled-input checkpoint round-trip and mismatch/version rejection. Continued
existing scaled checkpoint 200->2000 without retraining its first 200 updates:
`.local/t005-autonomous-01/resume.py`, 60-second timeout, exit 0, 11.72 s external
wall / 975192 KiB. Selected step 720, mean continuous validation 0.06231938092425685;
5% development target still unmet. No more tuning planned after calibration freeze.

T006 adds hybrid.py (core controller/calibration) and poisson_runtime.py (lazy
reference-free parameterized native assembly/diagnosis/CG correction). Eight core
policy tests pass. First native smoke exited 59: PETSc vector creation accessed a
DOLFINx index map after local space lifetime ended. Fixed by retaining native
mesh/space/form owners through PETSc matrix destruction; subsequent n=16 smoke
passes (46 CG iterations, residual 5.3898e-13, continuous relative error .01154345).
This failure is retained here, not an environment incompatibility or a reason to
reinstall dependencies. Ruff and mypy passed after correcting annotations; 27 files
checked. Three native tests now pending completion. No accepted ADR changed.

Next: finish native regression/failure tests; freeze step-720 model and criterion
algorithm; create at most four isolated calibration instances (skip previously
used first development group), reuse eight original training labels without
resolving them. Then implement fixed overlapping Schwarz and comparisons.


## Work-unit record: calibration and fixed partition

GPU arithmetic probe succeeded on RTX3060 Laptop: CPU/CUDA float64 forward
max difference 9.0253e-16, single cold synchronized forward .1462763 s,
9,836,544 allocated GPU bytes. This is arithmetic parity, not a public GPU
adapter or comparative performance certificate. Artifact gpu-probe.json under
.local/t005-autonomous-01. T005 remains Ready for review (5% still unmet).

T006: three actual native tests passed (2.21 s), including two physical mappings,
reference-access spies, real correction/full fallback, forced one-iteration KSP
failure and owner-lifetime GC test. T007 fixed overlapping algebraic Schwarz test
passed (2.12 s): global/native agreement, poor initial predictor, failed block,
sweep cap and timeout. Coupling uses one shared conforming P1 trace and weak flux
consistency via global residual, not zero elementwise flux jumps.

Calibration failures retained: .local/t006-autonomous-01 rejected 16 views before
any generation (incorrectly passed validation rows along with eight train rows);
-02 rejected expanded catalog instance fields instead of bare plan rows. Fixed
by passing exactly dn.frozen_plan()[:8]. -03 generated only four new calibration
labels, reusing original eight train labels; calibration criterion/data persisted,
but final report JSON rejected tuple observations after all solves. Fix serializes
lists; recovery reruns only missing controller outcome measurements, never labels
or threshold fitting. Exit statuses of failed attempts 1,1,1. Existing failed
output trees/logs preserved. Frozen criterion .19288785416378873, four ID cases,
zero empirical false accepts and .5 coverage. Calibration IDs skip previously
used first group. Final labels still NOT ACCESSED. Recovery report pending.

Next: complete controller failure guard checks; implement/verify bounded heat and
transport partition extensions; freeze T008 evaluation protocol and selected
model/criterion before accessing untouched final-role groups. No more model tuning.


## Work-unit record: frozen evaluation and transient verification

T006 recovered report .local/t006-autonomous-03/recovered-report.json succeeded:
two accepts and two successful corrections, calibrated-case errors .002948,
.027368,.037715,.002989. Recovery command exit 0, external 6.41 s / 982960 KiB;
no new labels or threshold refitting. Failed JSON tuple report remains preserved.

T007 transient tests: 3 passed (2.52 s): heat same-step local failure/global
recovery and matching all-classical BE, energy decay; transport both signs,
exact same conservative update and mass/halo checks. Extended 32-step heat probe
found accumulated field discrepancy 2.26765e-8 at residual stop 1e-9, failing
predeclared <1e-8 matching criterion. Kept failed .local/t007-transient-01.
Tightened only transient subsolve residual to 1e-12 (elliptic default unchanged),
then -02 passed in 2.40 s / 195168 KiB. Coarse heat continuous errors ~3.38–4.18%
remain unqualified relative to label gate .5%; no false order/accuracy claim.
Signed transport errors .014965 at t0, .028040 at T; mass shared-flux consistency
is separate from continuous accuracy. These are classical transient extensions,
not trained transient neural models or calibrated transient policies.

T008 protocol froze model/criterion/methods and seven fresh final-role IDs before
label generation. Audited T004 catalogs: no overlap with selected IDs; role0 prior
development groups excluded. Two <=12-view catalogs reused eight original train
labels each and generated only four final-ID plus one per three OOD groups.
Comparison command exit 0, external 22.24 s / 990456 KiB, 126 runs (6 methods x
7 instances x3 repeats). Protocol hash 488f6a216ac2576495454328196a09d7cfd5e409ea9ce82f8141135cbc678c0f.
Final labels now released only for frozen offline assessment; NO further tuning.

Results: hybrid 7/7 accepted outputs meet per-instance ID5%/OOD10% gates, no
observed false acceptance, two corrections/seven queries, zero nominal fallbacks.
Neural fails one final-ID and geometry-OOD case; its seven-case worst .2226623.
Hybrid worst .0236961; classical/correction/Schwarz worst .00300539. Medians incl
native assembly: classical 26.45 ms, neural provided-query 16.92 ms, correction
57.30 ms, full hybrid 62.55 ms, Schwarz classical 28.85 ms, neural-initial Schwarz
57.74 ms. No hybrid speedup or finite break-even is supported. Repeats do not
increase independent sample size beyond seven; OOD groups have one each.

Regression evidence: core 124 passed/29 deselected (1.80 s), native 29 passed/124
deselected (11.53 s); legacy four-grid errors/rates unchanged. Ruff/mypy pass
(32 files) before final ownership/closed-system guard refinements. Next: final
regression after refinements; research report/lifecycle plot and delivery
inventory; exclusive backup/restore and isolated source replay. Clean scientific
environment reconstruction, license/provenance rights and final owner review
remain external gates; no environment recreation or publication authorized.


## Work-unit record: local proposals, explicit CUDA and delivery draft

T007 now also exposes opt-in local proposals, not just neural initialization:
restrict frozen global DeepONet to each block at the first sweep, retain only
strict global residual decrease, then run the normal classical local correction.
Development-only validation cases 8/10, not final-label tuning. All four real
proposals and four bad proposals were rejected; success came from classical
corrections, so this is a negative neural-local result. .local/t007-local-02 records
all attempts plus neural preparation and assembly costs (6.41 s / 984124 KiB).
Native test checks accepted conservative TEST_STUB proposal and bad rejection.
No new local learned operator or speedup is claimed. Elliptic default path is
unchanged; frozen final six-method table is not retrospectively extended.

Explicit predict_field_cuda adapter added: CPU model copied to CUDA:0, same
network arithmetic/input transform, synchronized transfers/forward/export,
owned CPU P1 output, CPU caller model preserved. Two extra optional tests cover
actual CUDA and unavailability. Focused Torch suite 8 passed (2.77 s), no skips.
Full selected-model probe pending summary in cuda-adapter.json. Raw CPU default
and CPU-only checkpoint format preserved. The earlier arithmetic-only probe is
retained separately. No global default dtype/device or package change.

Research report docs/reports/t005-t008-research.md drafted; README current
capabilities corrected. .local/t008-delivery-01 contains 24 role-stratified rows,
CSV/JSON, lifecycle plot/scenario and installed distribution license metadata.
No finite hybrid break-even under the stated scenario (startup39.19984 s,
hybrid online slope >classical); this is a calculation, not measured throughput
or total project cost. Distribution rights/project license remain owner decisions.

Before these last optional-path refinements, full core125/native29 passed
(1.82/12.02 s). Final full regression is required after CUDA/local proposal paths.
Then finalize task/command/status records, create private source/model/data backup,
verify every restored byte and replay core/native/neural/hybrid from restored
source using existing dependencies. That replay is NOT clean-env reconstruction.
T008 cannot be Done without genuine clean scientific reproduction and final
owner/provenance review; no install/recreate/publication is authorized.


## Pre-delivery state and reconstruction preflight

Final current-tree regressions:126 core passed/31 deselected (1.84 s),31 optional/
native passed/126 deselected (12.84 s), no skips. Raw logs mission-*-verified.txt;
Ruff/mypy33 files pass. Dataset source-archive provenance fallback has its own core
test and changes no schema/data. Explicit CUDA selected-checkpoint adapter probe
passes (4.44e-16, .436284 s incl transfer/export, 9818112 device high-water bytes).
README, command registry, report and owning task evidence updated. T006/T007 Done
for bounded engineering criteria, no independent owner review invented; T005
Ready for review with unmet5% target; T008Blocked at genuine external acceptance.

Read-only Conda explicit-file --offline --dry-run --json exit0, created no prefix
and emitted no JSON.425 Conda artifacts exclude pip-installed Torch; no locally
built Torch/Hatchling wheels reported. .local/t008-clean-plan-01/assessment.json
states what was and was not checked, without raw private URLs. This is not clean
scientific reconstruction; package origins/assets and authorized isolated install
plan remain owner gate under accepted ADR-0002. Existing environment unchanged.

Next immediate action: private source/model/data backup and full byte restoration,
then restored-source core/native/fresh neural/hybrid/context/origin replay using
existing dependencies and GIT_CEILING_DIRECTORIES. Do not call that a clean-env
pass. Finish only after those independent feasible checks and final integrity
checks. No further training, calibration or released-final-label tuning.

## Final source regression and first archive replay

Private backup01 completed:679 files,10076992 archive bytes, SHA256
3e64932dfdecf7dca20879b98dd8d108f912fe0e0c114d65269367280acb66d8.
Every restored byte matched inventory. Its six restored-source checks all exit0:
126 core/31 native tests, fresh checkpoint inference (difference0), hybrid example,
context checker and isolated restored import/no ancestor-Git provenance. These
use existing dependencies and do not satisfy clean scientific reconstruction.

Late focused fix: CPU Execution timer now includes preprocessing, as already
claimed by its scope. The original comparison outer online timer already did;
historical inner elapsed fields are narrower and immutable. Added delayed-input
regression. Initial formatting check exit1 and test annotation mypy exit1 were
corrected without changing arithmetic/defaults. Final commands all exit0:

```sh
ruff check .
ruff format --check .
python -m mypy
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider > .local/mission-core-timing-fixed.txt)
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' -s > .local/mission-numerical-timing-fixed.txt)
python scripts/check_context.py
git diff --check
git diff --exit-code -- AGENTS.md CLAUDE.md docs/architecture/decisions docs/benchmarks environments src/scientific_solvers/poisson.py src/scientific_solvers/fenicsx.py src/scientific_solvers/assessment.py src/scientific_solvers/p1.py src/scientific_solvers/contracts.py src/scientific_solvers/manifest.py
git check-ignore .local/environment-snapshots/baseline-01/capture-report.json
test -d .local/environment-snapshots/baseline-01
```

Results:126 core/32 deselected1.50s;32 native/126 deselected10.38s, no skips.
Ruff33 files and strict mypy33 files pass. Context44 Markdown/155 links/9 cards;
whitespace/protected diffs0; private baseline directory exists and remains ignored.
No before/after private-snapshot checksum claim is made by these existence checks.
Modified unit: _deeponet_torch.py, test_deeponet_torch.py and owning task/status
records. Next concrete action is exclusive backup02 and same-environment replay;
no more source changes unless that check exposes a real failure. Backup01 and
all prior artifacts remain untouched. Final tasks:T005Ready for review (5% unmet),
T006Done/T007Done (bounded criteria), T008Blocked external review/reconstruction.

## Final handoff: all feasible local work evaluated

Executed, both exit0:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py backup --output .local/t008-backup-02
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py replay --output .local/t008-backup-02
```

Archive679 files/10078110 bytes, SHA256
777b3b32d24ac4a1f3db32f228820afe8cff76e1e6a4b307aa8041eba751a41b.
All restored hashes match inventory. Replay core126 passed/32 deselected1.55s;
native32 passed/126 deselected10.42s, no skips. Other four commands all exit0:
fresh inference exactly equal, hybrid SUCCESS/PASS/UNVERIFIED, context, isolated
source-origin/no ancestor-Git provenance. See replay-verification.json. This is
not clean dependency reconstruction. Existing backup01 remains immutable.

After snapshot capture only documentation receives this execution result; source,
tests, model, data and protocol are unchanged. Modified files for final work unit:
owning T008/status/registry/report/plan only. Final context/whitespace and protected
file checks are run after this entry. No active process or pending local experiment.

Continuation instruction: read AGENTS/context map/current STATUS, this plan and
T005–T008 evidence; inspect actual Git state, preserving all uncommitted work.
Do not rerun completed training/comparisons or tune released final labels. T005
original2000-update cap is exhausted and5% unmet; retain Ready for review. T006
andT007 bounded engineering criteria pass. T008 remains Blocked, not Done, until
owner provides authorized isolated reconstruction/dependency assets and rights/
final review. Any new method needs a new evaluation protocol, not reuse of these
released final labels for tuning. Next concrete action is owner review of the
report, archive/inventory, failed target and reconstruction plan. No installation,
Conda mutation, accepted-ADR change, commit, push or publication is authorized.

Post-handoff-record checks actually returned0: `python scripts/check_context.py`
(44 Markdown/155 links/9 task cards), `git diff --check`, the full protected-file
diff command above, private archive/snapshot `git check-ignore`, and baseline
directory existence. A read-only Python SHA256 assertion against backup02 inventory
verified all50 source/test/script/example/config files still match, the selected
checkpoint hash is unchanged, captured selected-run/calibration/comparison
artifacts are unchanged and the dry-run environment prefix does not exist.
`ruff check scripts/autonomous_pipeline.py scripts/delivery_evidence.py scripts/local_proposal_study.py scripts/partition_study.py`
also returned0. No implementation changes after snapshot. Final reported status
is bounded implementation delivered with external acceptance gates, not an
unsupported claim that every scientific/release criterion passed.

## Authorized isolated reconstruction continuation

Owner now explicitly authorizes a new isolated reconstruction environment and
reviewed installation transaction. Existing environment remains protected. Read
the [pre-installation plan](../development/reconstruction.md). Private evidence
root `.local/t008-reconstruction-01/` is new; protected metadata/snapshot hashes
captured before installation. The previous no-install blocker is superseded only
for this isolated prefix, not for scientific-solvers. Next: inspect the native
dry-run and pip wheel requirements; install only reviewed isolated transactions,
build/install the project wheel and replay tests/CPU neural/hybrid with saved
tolerances. No training, final-label access, rights decision, commit or push.

## Reconstruction completed: external environment blocker resolved

Read the detailed pre-installation plan/results in
[reconstruction](../development/reconstruction.md) and T008's appended acceptance
matrix. Native fetch/review135.14s:425 exact version/build/MD5 records, zero unlinks,
new-prefix copy only; Conda verify called before separate installation88.73s.
The previous CLI dry-run exits before resolution, so it was not treated as a plan.
Pip pinned target dry-run1.87s and seven-wheel sources/hashes reviewed; download
3.98s/install16.78s; no existing Conda package replaced. Original runtime helper
versions preserved. Initial PyPI-only resolution suggested an mpmath conflict;
target Conda SymPy metadata permits1.4.1, so no correction was needed or made.

Built/installed project wheel from captured source, SHA256
371ac855c8252954be8770b8177461a8f9b09feda008cd27aa48febd2d98e7d6.
All16 package Python files match; copied src moved outside replay directory to
force installed wheel use, including child processes. Actual runtime native
maps/imports contain only new-prefix/system paths, not the protected prefix.
Python3.14.8/DOLFINx0.11.0/PETSc3.25.6/OpenMPI5.0.11/NumPy2.5.4 match;
Torch2.14.1+cpu deliberately differs from original CUDA build. `pip check`0.

Final actual installed-wheel checks, all exit0:

- Core126 pass/32 deselected2.40s,2.83s process/55612KiB.
- Numerical31 pass/one CUDA-only skip/126 deselected19.16s;20.70s/685308KiB.
- Fresh checkpoint inference3.28s/407500KiB, max field difference0 at1e-12 gate.
- Frozen hybrid5.34s/646616KiB, same PREDICT/ACCEPT, SUCCESS/PASS/UNVERIFIED,
  field difference0 at1e-10 gate.
- Four-grid example2.53s, all errors/rates exactly unchanged and existing gate
  passes. output-comparison.json records hashes/tolerances and PASS.

Failures retained: initial static-ldd audit exit1 (runtime imports/preloaded native
maps actually valid; v2 audit passes); installed-wheel core125pass/1fail (test
reintroduced all site-packages, fixed to copy only package); first inference exit1
(omitted selected.json integrity sidecar, copied original sidecar and reran under
new command name); single-test mypy exit1 (src omitted), documented full mypy33
files passes. These are setup/test-harness corrections, no numerical-source change.
One minimal test-only repository change: tests/test_poisson_core.py supports both
src/wheel layouts. Added environments/reconstruction-cpu-pip.txt and updated owning
docs/status/commands/report. Existing work and accepted ADRs preserved.

Post-reconstruction preservation verification:1793 protected environment metadata
files,11 original declaration/snapshot files and both prior archives unchanged;
all425 isolated Conda records equal original inventory. This is targeted metadata
and input integrity, not a forensic hash of every installed environment file.
No calibration/final/OOD label catalog was copied or used for tuning. Regression
tests exercise only their existing small synthetic/native fixtures.

Working-tree `ruff check .`, `ruff format --check .`, `python -m mypy` all exit0;
`PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider`126pass/32
deselected2.39s, log working-tree-core.txt. Final context/whitespace checks follow.

Current task remains T008 Blocked at rights/final-owner and explicit-limit
acceptance, NOT at clean reconstruction. T005 Ready for review with5% unmet;
T006/T007 Done unchanged. No active installation/test process remains. Next action
is owner review of bounded CPU reproduction, missed target and provenance/rights;
no further installation or final-label tuning is necessary. On resumption read
this record/current STATUS and preserve the completed new prefix and all failed/
passing evidence. Reuse its existing environment for read-only diagnostics; any
reconstruction repeat must choose a fresh prefix/output directory. Do not invoke
Claude, modify the protected environment, commit, push or publish.

Final host-runtime audit found one nonstandard system mapping: DOLFINx import
loads host libcudart13.3.29 under /usr/local/cuda-13.3, absent before imports and
after NumPy. Torch2.14.1+cpu has torch.version.cuda=None. No old-environment library
is loaded. Host runtime SHA/import sequence retained in host-runtime-*.json.
Whether it is mandatory versus optional on a CUDA-free host is untested; the
passing gate is explicitly same-host Linux CPU, not a CUDA-free-machine claim.
Context45 Markdown/165 links/9 cards and protected-file/ignore checks pass.
An initial final whitespace check found one added blank EOF line (exit2); fixed,
then `git diff --check` returned0. Final preservation/check logs remain private.

Final acceptance-summary.json records all14 final command exit statuses0, observed
comparisons, new pip supplement hash and remaining gates. Protected1793 metadata
and11 declaration/snapshot hashes were reverified after all installation/tests.
Final context45/165/9 and whitespace/protected diffs/ignore checks return0. No
reconstruction process remains active; retained prefix/evidence are ready for review.

## Final source/evidence inventory refresh

Owner requests current delivery inventory only, without implementation or rights
changes. New backup03 destination and baseline hashes created before edits;
50 implementation/config files and32 protected instruction/ADR/benchmark/snapshot/
old-backup records must remain unchanged. Read existing backup02:679 files,
98 repository files and581 private experiment entries. Its old test and missing
reconstruction guide/pip supplement cannot define the current delivery tree.

The [delivery procedure](../delivery/README.md) declares a source/evidence-only
scope. Seven reviewed evidence documents copy whitelisted test/aggregate metadata,
not raw fields, datasets, weights or local environment contents. Original artifacts
are preserved. All current source/tests/config/docs/specifications are selected
from the actual Git working tree, including untracked files, with exact hashes.
Backup01/02 remain historical. Only active inventory entries are replaced/removed;
no historical file is deleted.

Execute prepare_evidence.py, build_inventory.py, separate verify_inventory.py in
new .local/t008-backup-03, then context and whitespace checks as listed in COMMANDS.
Actual completeness, file counts, backup/archive/manifest hashes and exit statuses
are recorded only by docs/delivery/verification.json after independent staged-tree/
archive/restore/current-selection checks. That detached receipt is also the
post-execution work-unit result; payload docs will not be edited after capture.
No scientific tests/training rerun; evidence retains126 core,31 numerical and one
CUDA-only skip. T008 remains Blocked. Next action after a PASS receipt is owner
review of this exact bounded snapshot plus rights/limitations and final acceptance.
If verification fails, retain failure evidence, do not claim completeness, diagnose
without changing implementation and use another new archive if payload must change.
