# T005: One reproducible neural-operator baseline

- Progress: Done
- Requirement IDs: R04, R05, R10, R11, R12
- Entry: tiny validated data and manifests; approved backend trial

## Goal / read set
A trained model that loads independently and produces evaluated outputs through the shared contract. Read [neural](../context/neural-workflows.md), [adapters](../context/backends-and-adapters.md), [evidence](../context/experiments-and-evidence.md), dataset specifications and the accepted API decision.

## Plan
Use the source plan's PyTorch/DeepONet direction as the first candidate; evaluate DeepXDE reuse rather than presuming it is installed or writing every architecture. Record the selected implementation and tested versions. Stage CPU smoke training first; GPU work requires actual hardware/driver validation and authorized installation. JAX/FNO/GNO remain alternatives, not a simultaneous install requirement.

Separate model, training state, inference, normalization, checkpoint and PDE result. Record architecture, loss, optimizer, seeds, splits, dtype/device and training budget. Train only on training references, select with validation, keep calibration/final test roles distinct.

Exercise save/load in a fresh process and compare inference within declared tolerance. Produce offline metrics from untouched test data only after selection freezes. Capture data/training/model-load/compile/inference/transfer costs and memory; never claim speed from iterations alone. For recurrent/transient predictions, define rollout horizon and evaluation times, not just one-step error.

## Acceptance
Small reproducible training run; finite and shape-correct output; checkpoint/config/normalization round-trip; independent load/evaluate; split audit; cost/environment record; artifact hashes. A pretrained model or stub is labeled honestly. Store only reviewed small fixtures in Git; trained weights follow the artifact policy.

## Stop
GPU/native-library upgrade would alter the protected baseline without approval, data leakage, unsupported operator geometry/input mapping, or resource budget exceeded. Report the observed dependency conflict rather than silently switching backends.

## Evidence and handoff

### Delegated acceptance on 2026-12-08

Accepted for R04 as a reproducible trained Poisson baseline. The owner delegated
research, acceptance and local commits on this date. The 5% development target
remains **unmet**. The CPU replay reproduced the 200-update parent and selected
step-720 checkpoint byte for byte after running all 2,000 updates. Four
fresh-process predictions matched the archived fields and their mean continuous
relative L2 was 6.231938%. Splits, calibration and final-role cases remain frozen.
The [review](../reports/2026-12-08-acceptance.md) records commands, individual
errors and scope. The next entries are the original implementation history.

- Base revision / branch / dirty state: clean `main` at
  `ba39981a7b1670abb5b742af7b6b07194c3e9286` on entry; implementation now uncommitted.
- Changed files: new `deeponet.py` (framework-free preprocessing/memberships),
  `_deeponet_torch.py` (optional model/training/checkpoints),
  `deeponet_assessment.py` (offline continuous assessment),
  `scripts/t005_deeponet.py`, and two test modules. `pyproject.toml` adds only
  optional-PyTorch typing overrides; package/build/dependency metadata is unchanged.
  Owning task, status and command documentation updated.
- Review findings and disposition: test-first missing-module failure was expected;
  checkpoint tests exposed an OrderedDict/strict-mapping mismatch, corrected by
  storing a plain state mapping. Subsequent focused and full checks pass.
  The development accuracy target failed and is retained honestly, without
  retuning, resampling, threshold changes or a budget increase.
- Owner completion acceptance: pending. Ready for review is not completion.
- Next safe action: owner review of the engineering evidence and failed development
  target before authorizing another bounded experiment or GPU verification.

### Implementation convention and predeclared experiment (2026-10-21)

Owner authorized the finalized CPU-first proposal. Entry Git state clean at
`ba39981a7b1670abb5b742af7b6b07194c3e9286`. Existing scientific-solvers Python
3.14.8 / PyTorch 2.14.1+cu132 / DOLFINx 0.11.0 reused without installation.

The first model returns U(xi,eta)=u(L*xi,eta) on the reference unit square.
Solution remains the existing detached CPU-float64 uniform P1 representation;
L and the physical map are explicit problem/configuration metadata. Sensors
are f(L*i/10,j/10)/pi^2 in j-major/i-minor order; branch inputs include normalized
kappa,L and trunk coordinates are (2*xi-1,2*eta-1). Known b is supplied only
through lifting. Physical squared integrals have factor L; physical absolute
errors/norms have factor sqrt(L). Physical-volume-normalized losses cancel L
only after applying it to both numerator and volume. The physical norm floor
remains 1e-12. Geometry OOD is not a model-quality claim.

The frozen sampler supplies existing role/physical memberships; no separate
T005 12-row manifest was present at entry. Materialize train[1:9] and
validation[1:5] from its fixed Poisson role order, excluding T004's first
canonical group in each role. Save exact IDs/parameters/configurations before
reference generation; never redraw/reassign after inspecting labels. All are
ID development groups, not untouched final tests. Other roles are rejected by
the training loader before reference artifacts are opened. Dataset schema and
approved definitions remain unchanged.

Predeclared limits: twelve views, n=32 then n=64 numerical retry, 60 s label
process cap; one float64 CPU model, seed 20261021, intra-op threads 1,
full-batch Adam lr=1e-3, at most 2000 updates / 600 s / 2 GiB process RSS.
Select the best checkpoint by mean validation relative P1 error against
qualified numerical labels, measured with the consistent mass integral;
independently report continuous-reference error using the existing evaluator.
The development target is mean continuous validation relative L2 <=0.05,
separate from numerical-label admission <=0.005 ID / <=0.01 OOD. No accuracy
target or budget escalation follows from a miss. Keep T005 Ready for review,
not complete; GPU/final/OOD evaluation and learned calibration are excluded.

### Implemented mathematical and software boundary

For prescribed positive L, the 81 ordered forcing samples resolve the two modal
coefficients: the sampled mode vectors have Gram matrix 25 I. Recover A from
c1/(1+L^-2), then beta from c2/[A*(1+4*L^-2)]. Tests cover the declared boundary
and geometry values; forcing alone has a demonstrated collision across L, hence
L is an explicit input. Kappa is also supplied; b is supplied exclusively by
lifting, never learned from labels as a branch feature.

Branch [B,83] is 81 forcing/pi^2 samples plus training-normalized kappa,L.
Trunk [Q,2] uses reference coordinates mapped to [-1,1]. Both tanh networks
have two width-64 hidden layers and width-32 outputs. The prediction is
b + sigma_u*16*xi*(1-xi)*eta*(1-eta)*(branch dot trunk + bias).
No field-mean shift violates the homogeneous correction boundary. Field scale
and parameter statistics come exclusively from the eight training instances;
constant channels use scale 1. This development pool has L=1 and b=0; explicit
L and nonzero lifting are contract-tested, not a neural geometry/OOD certificate.

Full-batch loss uses the exact consistent P1 mass integral divided by physical
volume and sigma_u squared. Offline assessment uses the existing continuous P1
reference evaluator, with the pulled-back analytical reference, sqrt(L) absolute
norm/error scaling and physical near-zero floor. Execution, boundary validation
and reference-error validation remain separate. Inference receives geometry and
parameters only; tests forbid reference assessment and label-reader calls.
Shared Solution/Execution/Assessment/RunRecord formats remain unchanged, including
version-1 run manifests. No classical report is fabricated for neural execution.

Checkpoint state includes architecture/configuration, normalization, CPU-float64
weights, Adam state, step, selected score, and Python/CPU Torch RNG states.
The strict JSON sidecar binds binary size/SHA256 and configuration/normalization
hashes; load checks integrity before weights-only CPU deserialization. Creation
is exclusive and intentionally not crash-atomic. Files are trusted local research
artifacts, not authenticated hostile-input storage. CPU threads/deterministic
settings/RNGs are scoped and restored. Resume testing verifies an exact next Adam
update and both RNG streams; two short three-step runs match exactly. A second
full 2000-step training replay was NOT RUN.

### Executed commands and outcomes (2026-10-21)

All commands below ran in the existing scientific-solvers environment. No
installation, environment mutation or GPU execution occurred. Artifact paths
already exist: use NEW output paths for any separately authorized rerun.

```sh
git check-ignore .local/t005-cpu-01/data/catalog.json
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t005_deeponet.py prepare --output .local/t005-cpu-01 > .local/t005-cpu-01-prepare.json)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 660s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t005_deeponet.py train --data .local/t005-cpu-01/data --memberships .local/t005-cpu-01/memberships.json --output .local/t005-cpu-01/training-01 --steps 2000 > .local/t005-cpu-01/training-01-summary.json)
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_deeponet_core.py
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_deeponet_torch.py
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' -s
ruff check .
ruff format --check .
ruff check --isolated --select E4,E7,E9,F,I scripts/t005_deeponet.py
ruff format --isolated --check scripts/t005_deeponet.py
python -m mypy
python scripts/check_context.py
git diff --check
```

Each returned 0. Focused core: 12 passed; optional Torch: 5 passed. Full core:
115 passed, 21 deselected (1.85 s). Full numerical: 21 passed, 115 deselected
(11.11 s), including all legacy T002/T003 and dataset numerical regressions.
Ruff passes (24 files formatted); mypy passes (24 source files). The unchanged
T002 four-grid errors remain 0.04226554694879725, 0.010754870020024348,
0.0027008724971006475, 0.0006759846696736724; rates 1.9744920307163027,
1.993492649147392, 1.9983631008333633 pass the unchanged last-two [1.7,2.3] gate.

The prepare command froze exact memberships before solving. All twelve native
Poisson labels qualified at n=32 in twelve attempts, with no retries. Internal
wall 4.287037443 s; whole-process wall 4.51 s, peak RSS 201780 KiB. Dataset:
41 files / 1565514 bytes. Qualification uses unchanged numerical thresholds,
not the looser neural target. The training loader requires exact membership,
whole-instance role isolation, qualified labels, common reference mesh, and
training-only normalization; it rejects extra held-out roles before opening
reference-bearing readers. Synthetic test catalogs are labelled TEST_STUB and
are not the actual experiment's numerical evidence.

One 2000-update run completed in 10.089808333 s fit time, peak parent-fit RSS
854748 KiB, below the predeclared 600 s / 2 GiB budget. RSS/time checks are
cooperative at updates, not hard OS memory isolation. Selected checkpoint:
step 100, mean validation relative P1 error 0.15379290500698906. By step 2000,
training objective was 6.735268094649983e-5 but validation P1 error increased to
0.2515070681341145; no post-hoc retraining was performed.

Independent continuous validation relative L2 errors at the selected checkpoint:
0.10329270476952981, 0.20380162961499687, 0.2724418482898115,
0.03859253620959836. Mean 0.15453217972098413 (15.4532%): the proposed <=5%
development target is NOT MET. All twelve boundary errors are zero. Maximum
degree-8/degree-12 relative-error difference is 4.163336342344337e-17.
Execution success does not imply acceptable prediction accuracy.

Four actual fresh CPU processes loaded the selected checkpoint and inferred
validation queries without dataset paths, label values or reference evaluators;
all optional numerical/reference module absence checks passed and all maximum
value differences were exactly 0 (gate 1e-12). Their outputs and timings are in
`training-01/fresh-8.json` through `fresh-11.json`. Checkpoint-load times were
1.070330064, 0.960842622, 0.992032961 and 0.940059311 s, including optimizer
construction/restoration but excluding interpreter/Torch import startup.
Warm uncached batch-1, 1089-node prediction/export: 20 warmups, 100 measurements,
median 0.015195880 s, p95 0.019139167 s. This includes preprocessing, context,
tensor conversion and detached P1 export; it is not raw forward latency.

Training plus offline assessment/fresh-process checks/timing: internal wall
28.626323620 s; whole-process wall 29.46 s, reported max RSS 975800 KiB.
The external peak includes child-process accounting, not concurrent summed
memory. Training directory: 36 files / 2258859 bytes. Generation and training
are separately scoped; these measurements are not production throughput or a
classical-solver speedup. No compile, device-transfer or GPU cost was measured.

### Private artifacts, hashes and limits

`.local/t005-cpu-01/` is private and ignored; no model weights enter Git.
`memberships.json`, `data/catalog.json`, normalization, qualification histories,
`preparation.json`, and `training-01/{configuration.json,checkpoint.pt,
checkpoint.json,report.json,run-*.json,prediction-*.json,query-*.json,fresh-*.json}`
preserve the experiment. Run records bind geometry scale, configuration, model
and detached field hashes. SHA256 values:

- Memberships: `135d3a7191adb053166b5e9d471820cef86a203a9428768ec9308a58b0f8dc9d`.
- Catalog: `37955b75f945643f512734bb78796ad44ffb229e0183db097b47d16dd1fa784a`.
- Normalization artifact: `ef2847477cb2901aa6643711c099444cc1c7bee93ca46a0eafba95866d31ef43`.
- Selected checkpoint: `95b315e940c762986e36d166eaae3db0db798afb3250965da110c90a0d94228c`.
- Checkpoint sidecar: `1d67af701de483032063238ad1f157e0420a086cee52377bc5a15883ebd3cb05`.
- Report: `c1caa7a52f800cfddda747c66f148392f88a7826aba5a753840f56d31b42a172`.

Core-only fresh-process import still excludes scientific frameworks. Shared
contracts, native solvers, approved benchmark/protocol definitions, dataset
schema, accepted ADRs and environment records are unchanged. Source hashes and
base revision are embedded in private preparation/configuration records; dirty
worktree provenance is explicit. No environment snapshots were overwritten.

This is a 12-instance development engineering experiment, not model-quality,
final-test or OOD certification. Calibration/final-ID/OOD labels were NOT
ACCESSED. GPU functional/performance verification, multi-rank MPI, remote CI,
full-pool throughput and broader model-quality evaluation remain NOT RUN or
deferred. No DeepXDE reuse was selected: the small explicit PyTorch model uses
the installed backend without another framework or package operation. T005 is
Ready for review; the missed development target and owner acceptance remain open.

Final documentation checks actually returned 0: `python scripts/check_context.py`
reports 42 Markdown files, 145 local links and nine task cards; `git diff --check`
reports no whitespace errors. Standalone-script format check returned 0 (one file
already formatted). Read-only SHA256 verification matched the saved membership,
catalog, checkpoint and all four recorded implementation/script hashes; the
validation mean was recomputed exactly. Dataset/training file counts and byte
sizes above were checked against disk. The baseline snapshot directory still
exists. `git diff --exit-code -- docs/architecture/decisions docs/benchmarks environments src/scientific_solvers/dataset.py src/scientific_solvers/poisson.py src/scientific_solvers/fenicsx.py src/scientific_solvers/assessment.py src/scientific_solvers/contracts.py src/scientific_solvers/manifest.py src/scientific_solvers/p1.py src/scientific_solvers/stub.py`
returned 0; these protected files are unchanged. A standard-library TOML comparison
against HEAD confirmed identical project/dependency/build metadata. No broad
snapshot-content integrity rerun or remote check is claimed by these checks.


### Owner-authorized cadence-only replay (2026-10-21)

Progress remains Ready for review; this is not owner completion acceptance.
The owner authorized one <=200-update replay of the same frozen twelve qualified
train/validation instances, changing evaluation/checkpoint cadence from 100 to
10 updates. No package source, architecture, objective, initialization, Adam
configuration/lr, normalization, membership, benchmark, accepted ADR, dependency
or environment record changed. Existing evidence remains intact.

Private script and outputs: `.local/t005-cadence-01/`. Exact executed command,
exit 0 (all paths now exist; never reuse them):

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-cadence-01/run.py > .local/t005-cadence-01.stdout.txt 2> .local/t005-cadence-01.time.txt)
```

Predeclared step-100 gate: objective absolute difference <=1e-12 plus
1e-10*abs(original objective), and all twelve prediction max absolute differences
<=1e-12. Both differences were exactly zero. The objective reproduced as
0.00872008648652001; validation numerical relative mean reproduced exactly as
0.15379290500698906. Model weights, all Adam state, Python RNG and Torch CPU RNG
also matched exactly. This gate passed before updates 101–200. Original logged
metrics at steps 0 and 200 also reproduced exactly; no second replay was needed.

All 21 evaluations (steps 0,10,...,200) record the training objective, four
per-instance physical absolute/relative P1 errors against qualified numerical
labels, their reference norms and the original mean-relative checkpoint-selection
metric. Full-precision data: `report.json` and `evaluation-000.json` through
`evaluation-200.json`; complete readable table and exact command: `trajectory.md`.
These trajectory errors are against numerical P1 labels, not continuous analytic
references. Validation order is the frozen db479ede,4e12e729,ae550956,e34c3402
sample order, with full IDs in `experiment.json` and every evaluation.

Selected checkpoint: step 70, numerical validation relative mean
0.13395858916536926 versus original step 100 at 0.15379290500698906. Independent
continuous-reference assessment after selection gives mean 0.1343311469048218
(13.4331%), versus original 0.15453217972098413 (15.4532%): 2.0201 percentage
points improvement, but the proposed <=5% development target remains NOT MET.
Per-instance continuous errors are 0.041773355639476845, 0.18610039458831001,
0.22929480229366717 and 0.08015603509783324. The fourth instance worsens despite
the better aggregate; no per-instance guarantee is claimed. Boundary max is zero;
degree-8/12 relative-error discrepancy <=5.56e-17. The selected checkpoint reloads
successfully, with all thirteen Adam parameter counters at 70.

Fit including logging, reproduction and checkpoint serialization took
1.824163310 s. Whole-child pre-report timer: 8.050013004 s. External whole-process
wall: 9.41 s, peak RSS 946324 KiB; internal pre-report RSS was 852136 KiB.
Limits: outer KILL timeout 60 s, process high-water RSS guard 2097152 KiB checked
at updates and by a 20 ms watchdog. Neither limit was exceeded. RSS polling
can detect an overshoot after allocation; it is not an allocator/cgroup hard
memory limit. No solver or label generation was performed.

The private `run.py` SHA256 is
`6499afab2c35a91274b698ec879732db9c57d0e981bcdb6388c5a3d657558fdd`;
`selected.pt` is `dedf94e67b0472ce8063d0a2f6f58972730c863a553d17c6b0627d93491bf4b5`;
`report.json` is `d4f2c36e5a7f732a3ff95397129321bba0ce8338d71a4235c87e535a54aa94b5`.
`verification.json` binds the remaining artifact hashes and records exact
0/100/200 metric reproduction, 21 evaluations and successful selected reload.
Before this evidence append, all 163 checked existing repository/T005 files
matched their entry hashes; no original artifacts were overwritten. The new
step-100 binary has different configuration metadata, while its tensors and
optimizer/RNG state match the original; binary-hash equality is not claimed.

Denser cadence found a better checkpoint missed by the original sampling;
it explains part of the observed error, not its remaining cause. No evaluation
between ten-step points, learning-rate/objective/architecture sweep, new label,
full-dataset generation, calibration/final-ID/OOD access, GPU verification or
remote CI run occurred. No commit or push. Owner review remains next.

Post-experiment checks returned 0: `python scripts/check_context.py` (42 Markdown
files, 145 local links, nine task cards), `git diff --check` (no whitespace
errors), and `git check-ignore .local/t005-cadence-01/report.json` (ignored).
Only this owning task evidence changed outside new private artifacts during the
cadence experiment; its `Progress: Ready for review` line is unchanged. Previously
passing broad source/numerical tests were not rerun because source is unchanged.


### Owner-authorized paired objective comparison (2026-10-21)

Progress remains Ready for review. One fresh A/B comparison used the same
frozen eight training/four validation qualified labels, initial model weights,
training-only normalization, architecture, boundary lifting, CPU float64,
seed 20261021, intra-op threads 1, full-batch Adam lr=0.001 and original mean
unsquared relative P1 validation checkpoint-selection criterion. Both arms
received 200 updates, evaluation every 10 updates, a 60-second whole-process
KILL timeout and 2097152 KiB process RSS guard. Private implementation only:
`.local/t005-objectives-01/compare.py`; production default/source is unchanged.

A minimizes mean physical squared P1 error/(physical volume*training scale^2).
B minimizes mean physical squared P1 error/per-instance qualified-training-label
squared L2 norm. Denominators are fixed training-label quantities, not validation
references. B matches the per-instance relative normalization of selection but
uses squared errors; selection still averages unsquared relative errors. These
aggregations are not identical, and the raw objective magnitudes have different
normalizations. No loss/threshold change was promoted into production.

Exact executed commands, both exit 0 (paths now exist and must not be reused):

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-objectives-01/compare.py A > .local/t005-objectives-01/A.stdout.txt 2> .local/t005-objectives-01/A.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-objectives-01/compare.py B > .local/t005-objectives-01/B.stdout.txt 2> .local/t005-objectives-01/B.time.txt)
```

Both arms verified identical initial numeric parameters, initial optimizer and
Python/Torch CPU RNG state before B's first update. Common initial parameter
SHA256: `f597068be9f8f6a55ae1822338f14b998e36383df5b248ccd3893be48bc2df3d`.
Common label SHA256: `e255a92012fa67128e8d95e176f8a41539a74d2f761606e8299976011c36499e`.
Catalog, memberships and normalization hashes remain the original values recorded
above; normalized branch/query/boundary tensor hashes also match. Initial binary
checkpoint hashes differ because their experiment configuration metadata identifies
A/B; tensor, optimizer and RNG equality is verified separately. A reproduced all
21 previous cadence evaluations exactly, original step-100 model/optimizer/RNG
state and all four prior selected step-70 P1 prediction fields.

Each arm stores full-precision 21-row histories, both training objectives at each
evaluation, per-instance physical absolute/relative numerical validation errors,
mean and worst errors, training relative errors and selected checkpoint metadata.
`comparison.md` contains complete readable trajectories for both arms; full IDs
and values reside in `A/report.json`, `B/report.json` and `evaluation-*.json`.

| Selected metric | A: absolute-squared | B: relative-squared |
|---|---:|---:|
| Selected step | 70 | 150 |
| Numerical relative mean | 0.13395858916536926 | 0.16719130515514685 |
| Numerical relative worst | 0.22728343610026983 | 0.3407979568673494 |
| Continuous relative mean | 0.1343311469048218 | 0.1681754491844122 |
| Continuous relative worst | 0.22929480229366717 | 0.3424824990582037 |
| Continuous absolute mean | 0.10029962948537742 | 0.12575189249008473 |
| Continuous absolute worst | 0.1853869097807263 | 0.27690018055038335 |

Continuous relative errors in frozen validation order db479ede,4e12e729,
ae550956,e34c3402 are A: 0.041773355639476845, 0.18610039458831001,
0.22929480229366717, 0.08015603509783324; B: 0.0741160055670169,
0.18772552464758932, 0.3424824990582037, 0.06837776746483894. B improves the fourth
case but worsens the aggregate and worst case. Both miss the proposed <=5%
development target. All selected boundary errors are zero; degree-8/12
relative-error discrepancy <=5.56e-17. Both selected checkpoints reload with
Adam counters matching their selected update.

A whole-process wall 6.41 s / max RSS 980064 KiB; B 6.51 s / 978404 KiB.
Fit including logging and control checks: A 1.501420150 s, B 1.298432722 s.
Internal child time before report publication: A 5.532423764 s, B 5.346320138 s;
internal peak RSS A 860144 KiB, B 859684 KiB. Neither cap was exceeded. Guards
check high-water process RSS at updates and every 20 ms; polling detects an
overshoot after allocation, rather than imposing an allocator/cgroup hard cap.
Single-run timings are not comparative performance evidence.

Private script SHA256: `22ba573c54b9811933d44a6e4a7a3e963c5db4ecb0abdfd6cd3db2a422b03b7f`.
A selected checkpoint: `e87f0936c507d20524389cf17267c5a8e0826bcdec31da59559e1a1f078d86d6`;
B selected checkpoint: `79690d4dea24453aa10514117817e79a249094b4271857a0f0484e12b42cb986`.
A report: `b64064d876dcbdce7a1744760b1ad67037059fae15f86fdb29351abfa72118e9`;
B report: `c7064539574072dcaf0c194b53f70a847b2c15161133d87410d9f91b27055d56`.
`verification.json` binds remaining artifacts, records exact identical initial
states and checks all 201 prior repository/original/cadence files unchanged
before this task-evidence append. Separate private A/B directories and exclusive
file creation preserve all previous experiments.

Objective choice materially changes this fixed-pair development result:
B-minus-A continuous mean/worst differences are +3.384430228/+11.318769676
percentage points. Reweighting to relative-squared loss does not improve this
budgeted validation result; it is not a demonstrated remedy for the missed target.
One seed, eight training groups, four repeatedly inspected validation groups and
200 updates do not establish statistical significance, universal superiority,
broader model quality or OOD performance. The experiment also does not isolate
relative weighting from its accompanying gradient-scale/Adam-epsilon effects.
No calibration/final-ID/OOD labels were accessed; no labels were generated.
No production default, accepted ADR, benchmark/protocol, dataset, environment,
snapshot or task status changed. No commit/push; owner review remains next.

Post-comparison checks all returned 0: `python scripts/check_context.py` (42
Markdown files, 145 local links, nine task cards), `git diff --check` (no
whitespace errors), and `git check-ignore .local/t005-objectives-01/A/report.json .local/t005-objectives-01/B/report.json`
(both ignored). Post-documentation hashing confirms only this owning task
evidence changed among the 201 prior files; Ready for review is unchanged.
No broad source test suite was rerun because production code was unchanged;
control replay, identity checks, numerical assessment and checkpoint/hash checks
above are the new executed evidence.


### Owner-authorized forcing-input scaling ablation (2026-10-22)

Progress remains Ready for review. Both private arms use the original per-volume,
training-scale-normalized absolute squared physical P1 L2 objective; mean unsquared
relative P1 validation error still selects checkpoints. A uses f/pi^2. B changes
only the first 81 branch channels to f/(pi^2*kappa), retaining the same explicit
training-normalized conductivity and geometry channels, ordering and shapes.
Configuration records transform ID `forcing-over-pi-squared-conductivity`, version
1 and formula. Dataset membership, qualified labels, normalization, architecture,
output scale, boundary lifting, initial parameters/RNGs, Adam lr=0.001, CPU float64,
seed 20261021 and ten-update cadence are unchanged. Each arm is capped at 200
updates, 60 whole-process seconds and 2097152 KiB process RSS.

The initial `.local/t005-input-scaling-01/` A launcher exited 1 before training:
strict JSON rejected PyTorch's TorchVersion string subclass in version metadata.
Zero training updates occurred; external wall 7.01 s, peak RSS 811628 KiB. Failed
script, failure record and logs are preserved. The new launcher changes only that
metadata to plain str and uses new `.local/t005-input-scaling-02/` outputs. No
numerical, package or environment change was needed. Exact failed command:

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-input-scaling-01/compare.py A > .local/t005-input-scaling-01/A.stdout.txt 2> .local/t005-input-scaling-01/A.time.txt)
```

Exact successful commands, each exit 0; paths exist and must not be reused:

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-input-scaling-02/compare.py A > .local/t005-input-scaling-02/A.stdout.txt 2> .local/t005-input-scaling-02/A.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-input-scaling-02/compare.py B > .local/t005-input-scaling-02/B.stdout.txt 2> .local/t005-input-scaling-02/B.time.txt)
```

A reproduces all 21 preserved cadence training objectives/validation means exactly,
original step-100 model/Adam/Python RNG/Torch RNG states and every prior selected
step-70 validation field. Both new initial parameter, optimizer and RNG states
match exactly. Raw input, catalog, membership, label and normalization hashes
match each other and preserved references; only transformed input hashes differ.
Both selected checkpoints reload, have matching Adam counters, and reproduce
their per-instance selected validation errors within 1e-12 under the recorded
experimental inference transform. B's checkpoint requires the private
`experimental_predict` path: production inference does not consume/apply this
experimental configuration. No production loader/default/source behavior changed.

| Selected metric | A: f/pi^2 | B: f/(pi^2*kappa) |
|---|---:|---:|
| Update | 70 | 200 |
| Numerical relative mean | 0.13395858916536926 | 0.09103739409608726 |
| Numerical relative worst | 0.22728343610026983 | 0.14271702504457282 |
| Continuous relative mean | 0.1343311469048218 | 0.0910889640182371 |
| Continuous relative worst | 0.22929480229366717 | 0.14476289589682606 |

Continuous relative errors in frozen db479ede,4e12e729,ae550956,e34c3402 order:
A = 0.041773355639476845, 0.18610039458831001, 0.22929480229366717,
0.08015603509783324; B = 0.052485080111180554, 0.14476289589682606,
0.11886881220122544, 0.048239067863716324. Mean improves by 4.324218289 percentage
points and worst by 8.453190640 points, but the first case worsens. The proposed
5% development target remains NOT MET. All selected boundary errors zero;
degree-8/12 relative-error discrepancy <=5.56e-17. B selects the update ceiling;
no extra steps or budget expansion followed.

Full 21-row training and per-instance numerical validation trajectories, mean/worst
errors, both loss diagnostics, costs, selected fields/checkpoints and transform
configuration are retained under separate A/B directories. `comparison.md` gives
complete readable trajectories; `A/report.json` and `B/report.json` preserve
full precision and IDs. Continuous assessment occurs after selection; numerical
label metrics are explicitly distinguished. `verification.json` binds artifacts
and records prior-file integrity, equal initial states and baseline reproduction.

Successful A whole-process wall 6.51 s / max RSS 976972 KiB; B 6.41 s / 978232 KiB.
Fit including logging/control checks: A 1.510536064 s, B 1.415178498 s. Internal
child pre-report time A 5.625992703 s, B 5.407940194 s; internal RSS A 856484 KiB,
B 858220 KiB. Neither cap was exceeded. RSS guards sample at updates and every
20 ms; polling detects an overshoot after allocation, not a hard allocator/cgroup
limit. Timings are single observations and do not establish comparative speed.
Existing Python 3.14.8/PyTorch 2.14.1+cu132 reused; no GPU calls.

SHA256: private launcher
`d06fa425cf1f4e336d3413ccf25443d5b93d6100ed4956010e3164613b3c62e2`;
A selected `e1eb97b32772ca27c999c87598928fb2d35489abfc06ce4900e1d8ac0bf52dbc`;
B selected `cf41ba753f832da8cfa5f02e49411adccca07d5153cb3bf3441a35d8dda5ee3f`;
A report `4fcd6278af21d700de85ff5b9ed7fc0ef7cbc2a2b556db10f0a2b3c530d3d77f`;
B report `1f56b067e16e87315043a82cad9c72dfc171fa133e863100ad817d84f688fa85`.
Common initial parameter fingerprint remains
`f597068be9f8f6a55ae1822338f14b998e36383df5b248ccd3893be48bc2df3d`;
B's transformed-input fingerprint is
`cbf2a46397e41f34180970659a25b9dab77eaf1b8921875d83f20b60c109ecc8`.
All 281 checked prior repository/original/cadence/objective/failed-preflight files
were hash-verified unchanged before this owning-task evidence append.

This fixed-pair result supports a conditioning/amplitude-mapping contribution;
it does not establish a sole cause, rule out sparse coverage or certify
population/generalization performance. Four repeatedly inspected validation
instances remain development evidence, not final tests. Calibration/final/OOD
labels were NOT ACCESSED; no labels were generated. Production defaults/source,
normalization/dataset, benchmark protocol, accepted ADRs, environment, snapshots
and task status are unchanged. No commit/push. Owner review remains next.

Post-experiment `python scripts/check_context.py` returned 0 (42 Markdown files,
145 local links, nine task cards); `git diff --check` returned 0 with no whitespace
errors. `git check-ignore .local/t005-input-scaling-01/A/failure.json .local/t005-input-scaling-02/A/report.json .local/t005-input-scaling-02/B/report.json`
returned 0; all outputs are ignored. Hash checks after documentation found only
this owning task evidence changed among 281 prior files. Broad production tests
were not rerun because production source is unchanged; the baseline replay,
initial-state equality, numerical assessments, checkpoint round-trips and
artifact checks above are the newly executed experimental evidence.


### Autonomous mission continuation (2026-10-22)

Progress remains Ready for review. Owner delegated T005–T008 implementation and
criterion-based progression; no independent owner completion review is invented.
Versioned forcing scaling is now a tested opt-in in deeponet.py and
_deeponet_torch.py, preserving raw default, architecture and old checkpoints.
Unknown transforms and configuration/preprocessing mismatches are rejected.
Numerical providers remain reference-free; no environment/dependency changes.

One justified continuation used the existing scaled-input step-200 checkpoint,
restored optimizer/RNG state and ran updates 201–2000 within the original budget:

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-autonomous-01/resume.py > .local/t005-autonomous-01/stdout.txt 2> .local/t005-autonomous-01/time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t005_deeponet.py infer --checkpoint .local/t005-autonomous-01/selected.pt --query .local/t005-cpu-01/training-01/query-8.json --output .local/t005-autonomous-01/fresh-8.json > .local/t005-autonomous-01/fresh.stdout.txt
```

Both exit 0. The continuation took 11.72 s / peak RSS 975192 KiB, selected step
720, mean continuous validation L2 0.06231938092425685. The 5% development target
remains UNMET; no budget increase, threshold relaxation or model tuning after
calibration/final freeze. Fresh-process prediction difference is exactly 0.
Checkpoint SHA256 f80b354ac4328b6155157ef555a39114648eb6ff49e8bdda41ebd3bce2ee6539.
Its inherited configuration.source denotes the parent; continuation-provenance.json
explicitly binds continuation code/script hashes and prevents misattribution.

Explicit predict_field_cuda now copies a CPU model to CUDA:0, applies the same
input transform, synchronizes transfers/forward/export and returns owned CPU P1
values without changing the caller or global default device/dtype. Actual selected
checkpoint/1089-query adapter test on RTX3060 Laptop: max CPU difference
4.440892098500626e-16, .436284254 s inclusive single cold call, 9818112 device
high-water allocated bytes. Artifact cuda-adapter.json; earlier arithmetic-only
probe retained separately. GPU training, FEM/GPU, other platforms and comparative
speed remain unverified. Optional test tier covers CUDA and explicit unavailable
failure; missing hardware would be a skip, not a pass (none skipped locally).

Final mission regression commands in the command registry: 126 core passed,
32 numerical passed, no skips; Ruff formatting/lint and strict mypy (33 files)
pass. Original T002 errors/rates remain unchanged. Source import remains free of
optional scientific/ML frameworks. Current docs/reports/t005-t008-research.md
links all remaining findings. Model/data stay private; no packages installed,
Conda/snapshot/accepted-ADR change, commit or push. Review of the missed target
and broader model-quality limits remains an owner decision. Engineering progress
does not erase the negative development result.

Final timing correction: CPU Execution.elapsed_seconds now starts before query
preprocessing, matching its documented scope. The regression
test_cpu_report_includes_query_preprocessing injects a measured preprocessing
delay. Historical report fields excluded preprocessing; historical comparison
online_seconds used inclusive outer timers and remains valid. No historical
artifact or numerical result was rewritten. Final commands/logs are in the
execution plan; 126 core/32 numerical pass, including this new regression.
