# Command registry

Run from the repository root. Commands below either exist in this package or are explicitly marked unestablished. A listed command is not a claim that it has run on the owner's machine.

## Available now

| Purpose | Command | Preconditions / effects |
|---|---|---|
| Activate existing environment | `conda activate scientific-solvers` | Interactive shell with Conda initialized; does not install packages |
| Inspect workspace | `git status --short` | Existing repository; read-only |
| Validate context files | `python scripts/check_context.py` | Standard-library Python; read-only, returns nonzero on structural problems |
| Capture environment evidence | `python scripts/capture_environment.py --output ".local/environment-snapshots/baseline-$(date -u +%Y%m%dT%H%M%SZ)-$$"` | POSIX-compatible shell and active matching Conda interpreter; timestamp/process ID selects a new directory; utility refuses existing paths; no installs/network requests |
| Check capture options | `python scripts/capture_environment.py --help` | No environment capture |
| Independent FEniCSx numerical check | `python scripts/validate_fenicsx.py --output .local/validation/fenicsx-poisson.json` | Installed DOLFINx/PETSc/MPI/NumPy, single process; compiles forms, solves four meshes, writes a NEW JSON report |

Verify `.local/` is ignored before producing raw snapshots. Environment capture includes package metadata, not import/ABI/GPU verification. Numerical validation is opt-in: it is a local scientific check, not a speed benchmark. T002 executed the independent utility in the target environment; its result is distinct from the adapter tests below.

T000 inspected the existing private `baseline-01` snapshot on 2026-10-21: its report is `COMPLETE`, all seven recorded export return codes are zero, and the output files exist. Preserve it; do not rerun capture against that directory. The new-directory command above was reviewed but not executed during this documentation task. `python scripts/check_context.py` passed locally; exact evidence is in [T000](tasks/T000-adopt-baseline.md).

## Package development checks (established by T001)

Use the existing `scientific-solvers` Conda interpreter (verified Python 3.14.8), pytest 9.1.1, Ruff 0.17.1 and mypy 2.4.0. These source checks require no package installation or environment changes.

| Purpose | Exact command | Preconditions / effects |
|---|---|---|
| Check formatting | `ruff format --check .` | Covers `src/`, `tests/`, `examples/` and package TOML; does not rewrite files |
| Lint | `ruff check .` | Same scope; read-only apart from ignored Ruff cache |
| Check types | `python -m mypy` | Strict checking of `src/`, `tests/` and `examples/`; optional native library internals are skipped, with runtime API tests required; writes ignored mypy cache |
| Fast core tests | `python -m pytest` | Uses `src/`; writes ignored test cache; fresh subprocess excludes site packages and optional framework imports |
| Historical T001 wheel build | `python -m pip wheel --wheel-dir .local/t001/final-wheels .` | Recorded T001 command, not rerun for T002; do not overwrite these historical artifacts |
| Historical T001 private installation | `python -m pip install --no-index --no-compile --target .local/t001/core-final .local/t001/final-wheels/scientific_solvers-0.1.0.dev0-py3-none-any.whl` | Recorded T001 command; target already exists; not an instruction to reinstall |
| Historical T001 installed test | `python -m pytest -o pythonpath=.local/t001/core-final` | Passed for the T001 tree; the old wheel lacks T002 modules and is not a current-tree test target |

The build/install rows retain actual T001 evidence, not fresh packaging verification of the T002 tree. Future isolated packaging checks need fresh output/target paths, leaving these artifacts intact. No `--no-deps` workaround is used. There are no core runtime requirements. The `dev` extra contains pytest, Ruff and mypy, not FEM/ML/plotting libraries. Hatchling is supplied by PEP 517 build isolation rather than installed into the working Conda environment.

Pytest registers `core`, `integration` and `numerical`. Default tests exclude the latter two; core collection/imports need no scientific libraries. The dedicated numerical tests below fail rather than skip when the backend is absent.

## T002 serial Poisson verification

Preconditions: the existing Conda interpreter, DOLFINx 0.11.0, NumPy/UFL, real-float64 PETSc/petsc4py and mpi4py with COMM_WORLD size 1. No installation or environment change is part of these commands. JIT compilation may write the existing FEniCSx user cache; test caches are ignored. Limits are 2–256 cells per axis; the declared study uses 8, 16, 32 and 64, degree-8 quadrature, decreasing errors and last two relative-L2 rates in [1.7, 2.3].

| Purpose | Exact command | Effects / verified result |
|---|---|---|
| Adapter example and study | `PYTHONPATH=src python examples/poisson.py` | Prints JSON with errors, rates, KSP reasons/settings and boundary measurements; nonzero on failure; four-grid study passed locally |
| Backend-required numerical suite | `python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s` | Nine tests passed; no optional skips; includes real one-iteration KSP failure plus injected non-finite, boundary, error-norm and PETSc-error paths |
| Independent environment comparison | `python scripts/validate_fenicsx.py --output .local/t002/independent-poisson.json` | Ran once, PASS; output already exists, so select a new filename for another run; this utility is not the adapter |

Adapter evidence was saved with `(set -C; PYTHONPATH=src python examples/poisson.py > .local/t002/adapter-poisson-evidence.json)` after creating a new `.local/t002/` directory; shell no-clobber protects existing evidence. No snapshot was overwritten. Do not reuse existing report filenames. CG/Jacobi uses rtol=1e-12, atol=1e-14 and max_iterations=1000 with a unique PETSc prefix; execution and boundary/reference validation are separate from the refinement gate. Detailed local evidence and limits are in [T002](tasks/T002-fenicsx-poisson.md). No multi-rank/GPU/remote numerical CI result is claimed.

The single CPU workflow uses Python 3.14.8, read-only repository permissions and no persisted checkout credentials. Its configured install command is `python -m pip install ".[dev]"`; it runs these checks and `python scripts/check_context.py`, using `python -m pytest -o pythonpath=` to test the installed package instead of the source override. Installing extras into the owner's Conda environment is not authorized by this registry. Remote CI is NOT RUN; local results and workflow review are recorded in [T001](tasks/T001-engineering-skeleton.md).

An unlisted command may exist in current configuration. Inspect it and update this registry after verifying it. Do not invent commands or announce success based on a proposed configuration.

## T003 generation, assessment and strict run records

Use the same existing environment and source-test setup. No package installation
or environment change is needed. Core mappings, canonical-grid stub, P1 evaluator
and manifest I/O use only the standard library; native generation imports the
existing FEniCSx stack lazily. Legacy `solve_poisson` retains its signature,
triplet, report fields, UFL assessment, exceptions and numerical gate.

| Purpose | Exact command | Actual result / effects |
|---|---|---|
| Core contracts and safety | `python -m pytest` | 70 passed, 15 native tests deselected; optional imports remain absent in fresh subprocesses |
| Complete native regression/assessment suite | `python -m pytest -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s` | 15 passed; includes all nine T002 tests, generation isolation, degree-8/12/UFL agreement and failure paths |
| Legacy four-grid example | `PYTHONPATH=src python examples/poisson.py` | PASS; reproduced recorded T002 errors/rates exactly; stdout only |
| Two producers and strict records | `PYTHONPATH=src python examples/poisson_records.py --output-dir .local/t003/records-01` | Ran once; output already exists, so select a NEW directory for another run; no overwrite permitted |

The two-producer example writes detached field JSON and schema-version-1 run
manifests, then reads them back. It records revision/dirty state, versions,
configuration, artifact hashes, producer/execution evidence and separate offline
assessment. Its predeclared tolerance 0.01 is a demonstration criterion, not an
approved general accuracy requirement: FEniCSx SUCCESS/PASS; polynomial stub
SUCCESS/FAIL. No actions are selected and no trained model is claimed.

`generate_poisson` does not call the combined legacy function or reference
assembly. `assess_relative_l2` is explicitly offline and requires a reference
identity when data are supplied. Candidate/reference absence produces UNVERIFIED;
malformed/non-finite evidence raises rather than being converted to zero/null.
The P1 evaluator supports the verified uniform unit-square representation, not
arbitrary meshes. Degree 8, comparison degree 12, norm floor 1e-12 and the 1e-10
agreement criterion remain bounded pilot parameters for owner review.

Manifest validation rejects unsupported versions, nested non-finite values,
overflowed decoded numbers, duplicate keys and contradictory statuses. It
serializes completely before exclusive creation (`open(..., 'x')`). Existing
paths and competing creators cannot overwrite a file. This is NOT crash-atomic
publication: interrupted I/O may leave a partial file and propagates an error.
The writer neither creates parent directories nor offers a recovery protocol.
Exact evidence and limitations are in [T003](tasks/T003-shared-contracts.md).

## T004 bounded development feasibility (specifications Proposed)

Run only the existing serial environment. This script is a design diagnostic,
not a production heat/transport adapter, dataset generator or performance
benchmark. It imports existing NumPy/FEniCSx; no dependencies are installed.
Native imports/JIT may use the existing user cache. Do not use Python `-O`:
numerical acceptance assertions must remain enabled.

| Purpose | Exact command | Actual result / effects |
|---|---|---|
| Bounded numerical diagnostics, stdout | `timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t004_feasibility.py` | Script ran successfully via guarded redirection below; four existing Poisson solves, modal heat/time and P1 interpolation checks, eight periodic transport cases |
| Check diagnostic formatting | `ruff format --isolated --check scripts/t004_feasibility.py` | Checks the standalone script outside package tooling scope |
| Lint diagnostic | `ruff check --isolated --select E4,E7,E9,F,I scripts/t004_feasibility.py` | Passed; no package configuration/dependency change |

Actual evidence command (exit 0), after creating a NEW ignored directory:
`(set -C; timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t004_feasibility.py > .local/t004-design-01/feasibility.json)`.
This report already exists; use a different filename for a future run. The
timeout/no-clobber guard neither modifies Conda nor overwrites snapshots.
Results and scope limits are in [T004](tasks/T004-benchmarks-and-data.md).
Proposed parameter/OOD families and dataset schema are not implemented commands.

The subsequent native heat entry probe uses the same environment and creates
no package API/dataset. It executes two n=16 trajectories (32/64 steps) and one
forced first-step KSP failure, with finite/boundary/energy/checkpoint/continuous
error assertions. Keep assertions enabled. Actual command (exit 0):
`(set -C; timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_feasibility.py > .local/t004-heat-01/feasibility.json)`.
The directory was created once and that output already exists; future runs
need a new ignored directory/filename. The script prints diagnostic JSON, not
run-v1 or dataset manifests. Independent heat convergence and parameter/OOD
verification are still pending. Source checks:
`ruff format --isolated --check scripts/t004_heat_feasibility.py` and
`ruff check --isolated --select E4,E7,E9,F,I scripts/t004_heat_feasibility.py`.

T004 readiness added two bounded diagnostic commands, both executed with exit 0:

| Purpose | Exact command | Result / boundary |
|---|---|---|
| Native heat space/time refinement | `(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_heat_refinement.py > .local/t004-readiness-01/heat-final.json)` | PASS, 9.72 s process wall; one parameter point, native matrices/KSP reused per trajectory; no package API |
| Small protocol tests | `PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --test` | Ten tests pass in temporary directories; separate DEVELOPMENT_ONLY fixture schema, not full dataset catalog/run-v1 |
| Tiny end-to-end fixture batch | `(set -C; /usr/bin/time -f 'whole_process_wall_seconds=%e' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_dataset_fixture.py --output .local/t004-readiness-01/dataset-final > .local/t004-readiness-01/dataset-final-cost.json)` | Eight n=8 mock-role instances, seven analytic-label successes/one explicit failure, write/read/hash verification; 0.10 s process wall |

These outputs/directories exist and must not be reused. Select new paths for
another run. Assertions must remain enabled. These source scripts are outside
package Ruff scope: check explicitly with
`ruff format --isolated --check scripts/t004_heat_refinement.py scripts/t004_dataset_fixture.py`
and `ruff check --isolated --select E4,E7,E9,F,I scripts/t004_heat_refinement.py scripts/t004_dataset_fixture.py`.
Source/spec snapshots and artifact hashes are in the private fixture/catalog
and task evidence. No full dataset or final-test membership is generated.


## T004 final bounded verification commands

Use the existing scientific-solvers Python 3.14.8 environment, DOLFINx 0.11.0,
serial real-float64. These standalone scripts add no public package API and
need assertions enabled. The following commands actually ran with exit 0.
The output directories/files already exist: use NEW paths for another run;
never overwrite evidence or snapshots. Shell no-clobber protects reports and
the prototype refuses an existing output directory. Timeouts cap whole processes,
not individual native solves. No install, environment mutation or training.

```sh
mkdir .local/t004-final-02
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 90s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py poisson > .local/t004-final-02/poisson.json)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 60s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py heat > .local/t004-final-02/heat-reference.json)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 10s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_final_numerics.py transport > .local/t004-final-02/transport-ood.json)
PYTHONDONTWRITEBYTECODE=1 python scripts/t004_catalog_prototype.py --test
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 90s env PYTHONDONTWRITEBYTECODE=1 python scripts/t004_catalog_prototype.py --output .local/t004-final-02/catalog-frozen > .local/t004-final-02/catalog-frozen-cost.json)
```

Poisson: 3.40 s / 198,300 KiB; heat: 3.00 s / 197,184 KiB;
transport: 0.20 s / 35,492 KiB; catalog: 3.40 s / 202,664 KiB.
Seven prototype unit tests pass. The real-solver catalog is capped at nine
groups/twelve views (eleven executed); mock final roles are development-only.
It is not the proposed 80-instance production sampler or run-v1 schema.
Reference-budget and security limitations are recorded in T004 and the protocol.

Source checks, each exit 0:

```sh
ruff format --isolated --check scripts/t004_reference_solvers.py scripts/t004_final_numerics.py scripts/t004_catalog_prototype.py
ruff check --isolated --select E4,E7,E9,F,I scripts/t004_reference_solvers.py scripts/t004_final_numerics.py scripts/t004_catalog_prototype.py
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s
```

Existing core regressions: 71 passed, 15 deselected; native regressions: 15 passed.
No full dataset, learned model, remote CI or full-pool performance is verified.

## T004 reusable bounded dataset generation

The repository CLI uses the existing environment and lazily imports the existing
reference solvers. `scientific_solvers.dataset` itself is standard-library only.
Run from the repository root with assertions enabled; no install is required.
All paths below already exist and must not be reused. Select NEW output/log
paths for another run. Default batch is nine development instances, not a full
80-instance-per-PDE pool; at most twelve views and three predeclared attempts
per view are supported. `--train-only` selects three instances, one per PDE.
`--exercise-failure` forces the first heat attempt to fail at step 65 before
its predeclared retry. Accuracy failures also trigger only declared retries.

Actual commands and results (all exit 0):

```sh
git check-ignore .local/t004-infrastructure-01/run/catalog.json
mkdir .local/t004-infrastructure-01
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t004_generate_dataset.py --output .local/t004-infrastructure-01/qualified --exercise-failure > .local/t004-infrastructure-01/qualified-cost.json)
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider > .local/t004-infrastructure-01/core-tests.txt)
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' -s > .local/t004-infrastructure-01/numerical-tests.txt)
ruff check .
ruff format --check .
ruff check --isolated --select E4,E7,E9,F,I scripts/t004_generate_dataset.py
ruff format --isolated --check scripts/t004_generate_dataset.py
python -m mypy
```

Measured nine-instance batch: 18 attempts, one execution/eight accuracy failures,
nine retries, nine qualified labels; whole-process 3.50 s, peak RSS 197,828 KiB.
Core: 103 passed/16 deselected. Numerical: 16 passed/103 deselected; includes
three-PDE replay integration and all existing native regressions. Source checks
pass; mypy checks 19 files. Unit tests use labelled synthetic producers, while
the numerical test runs actual native Poisson/heat and upwind transport twice.
The initial `run/` and `run-cost.json` are preserved separately.

Dataset consumer API (no implicit final access):

- `read_inputs(root)` reads only the separate input index and hashed query data.
- `DatasetReader(root, "train")` / `"validation"` returns only matching qualified
  labels; validation requires frozen training normalization. Its `memberships`
  property exposes IDs/roles, without held-out errors or labels.
- `freeze_access(root, new_path, model=sha256, criterion=sha256)` records selected
  external identities bound to the exact catalog/normalization. Passing this
  record to `DatasetReader(root, "calibration", new_path)` permits only calibration.
- A separate freeze with `calibration=sha256` additionally permits
  `DatasetReader(root, "evaluation", evaluation_path)` to read qualified final-ID
  and three OOD populations. These are development access-control tests, not a
  trained model/calibrator or genuinely sealed final data.
- `reader.label(sample_id)` refuses wrong-role/unqualified labels and checks
  catalog/field integrity; `reader.write_audit(new_path)` exclusively saves access
  events. Existing files/directories are never overwritten.

Per-attempt and per-instance costs live in the catalog; `generation-cost.json`
records a separately scoped end-to-end measurement bound to its catalog hash.
Cost scope, scientific reproducibility versus varying timing bytes, filesystem
isolation limits and non-crash-atomic publication are documented in the dataset
protocol and T004. No full-pool cost, MPI/GPU or remote CI claim follows.

## T005 bounded CPU DeepONet

Use the existing scientific-solvers Python 3.14.8 environment with installed
PyTorch 2.14.1+cu132 and DOLFINx 0.11.0; no installation is required. Core imports
and default core tests do not import Torch/native frameworks. Explicit optional
Torch tests require the numerical marker command. Run from the repository root.
These actual commands returned 0; output paths now exist and must not be reused.
Preparation/training create ignored local artifacts, never environment snapshots.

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

Prepare freezes the exact twelve IDs before solving; train admits only their
qualified train/validation labels and training-only normalization. Maximum fit:
2000 updates, 600 s, cooperative 2 GiB RSS checks; outer timeout includes later
assessment/reload. CLI state creation is exclusive, not crash-atomic. No final or
OOD reader is opened. The train command launches four fresh `infer` processes
with checkpoint/query paths only, writes existing run-v1 manifests and reports
continuous-reference error separately from checkpoint selection.

For separately authorized new-query inference, the command form is below;
`NEW_PATH.json` must not exist. This example is not an additional executed run:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t005_deeponet.py infer --checkpoint .local/t005-cpu-01/training-01/checkpoint.pt --query .local/t005-cpu-01/training-01/query-8.json --output NEW_PATH.json
```

Actual results: 12 qualified labels, generation 4.51 s / 201780 KiB; fit 10.09 s,
complete training/assessment/reload 29.46 s / 975800 KiB. Full core 115 passed,
numerical 21 passed; Ruff and mypy pass. The 5% development target FAILED:
mean validation continuous relative L2 15.4532%, despite zero boundary error and
exact fresh-process agreement. Keep this result for owner review; do not silently
retrain or expand the budget. T005 records hashes, precise cost scopes and limits.
GPU, final/OOD quality, remote CI and production throughput remain unverified.

## T005–T008 autonomous mission evidence (2026-10-22)

The existing scientific-solvers environment is required: Python 3.14.8,
DOLFINx0.11.0 serial real-float64, installed PyTorch2.14.1+cu132. No installs,
Conda changes or uv. CPU remains default. Explicit `predict_field_cuda` copies a
CPU model to CUDA:0 and exports CPU-owned P1 fields; tested on one RTX3060 Laptop,
not CUDA training/GPU FEM/other platforms. Fresh source imports stay framework-free.

Actual regression commands, each exit 0:

```sh
ruff check .
ruff format --check .
ruff check --isolated --select E4,E7,E9,F,I scripts/autonomous_pipeline.py scripts/partition_study.py scripts/local_proposal_study.py scripts/delivery_evidence.py
ruff format --isolated --check scripts/autonomous_pipeline.py scripts/partition_study.py scripts/local_proposal_study.py scripts/delivery_evidence.py
python -m mypy
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider > .local/mission-core-verified.txt)
(set -C; PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' -s > .local/mission-numerical-verified.txt)
```

126 core passed /31 deselected; native/optional tier31 passed /126 deselected,
no skips (includes actual CUDA hardware test). Mypy33 files. Earlier failed
lint/type/test-first runs and the native owner-lifetime crash are retained in
the owning task/plan. Native global matrices retain their DOLFINx owners.
No broad cross-platform/clean scientific-environment claim follows.

Historical bounded commands below ran successfully except the explicitly named
calibration report-publication failure. Output paths already exist: never reuse
or overwrite them. These are frozen-method reproduction steps, not authorization
to tune on released final labels. New methods need a new protocol/test arrangement.

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python .local/t005-autonomous-01/resume.py > .local/t005-autonomous-01/stdout.txt 2> .local/t005-autonomous-01/time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/t005_deeponet.py infer --checkpoint .local/t005-autonomous-01/selected.pt --query .local/t005-cpu-01/training-01/query-8.json --output .local/t005-autonomous-01/fresh-8.json > .local/t005-autonomous-01/fresh.stdout.txt
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/autonomous_pipeline.py recover-calibration --output .local/t006-autonomous-03 > .local/t006-autonomous-03.recovery.stdout.txt 2> .local/t006-autonomous-03.recovery.time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion .local/t006-autonomous-03/criterion.json --output .local/t006-example-01
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/local_proposal_study.py --output .local/t007-local-02 > .local/t007-local-02.stdout.txt 2> .local/t007-local-02.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/partition_study.py --output .local/t007-transient-02 > .local/t007-transient-02.stdout.txt 2> .local/t007-transient-02.time.txt)
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/autonomous_pipeline.py compare --output .local/t008-comparison-01 > .local/t008-comparison-01.stdout.txt 2> .local/t008-comparison-01.time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python scripts/delivery_evidence.py summaries --output .local/t008-delivery-01
```

T005 continuation:11.72 s/975192 KiB, step720, validation mean6.2319% (5% unmet).
Calibration -01/-02 fail before generation; -03 creates valid criterion/data but
final report rejects tuples (exit1,8.31 s/988904 KiB). Corrected recovery returns0,
6.41 s/982960 KiB, without refitting/regenerating labels. Four calibration cases,
zero empirical false accepts/50% coverage, no population guarantee. Example
prints SUCCESS/PASS/UNVERIFIED; it opens no reference labels.

Local proposal:6.41 s/984124 KiB, all four genuine local proposals rejected; no
neural local benefit. Transient:2.40 s/195168 KiB, coarse heat/transport outputs
are coupling diagnostics, not qualified labels. Comparison:22.24 s/990456 KiB,
126 executions from7 independent groups x3 repeats x6 methods. Full hybrid has
zero observed false accepts and2/7 corrections, but is slower than classical.
No finite hybrid break-even under the explicit linear lifecycle scenario.
All failed/negative artifacts remain separate and immutable.

Private backup/restore and source-replay commands/results are recorded in T008
and the execution plan after execution. They use existing installed dependencies;
no clean-environment reconstruction, external publication or remote CI is implied.

## Isolated CPU reconstruction (T008)

Owner authorized a new isolated prefix; the working scientific-solvers environment
remains protected. The [pre-installation plan and exact executed command recipe](development/reconstruction.md)
records native artifact/transaction review, pip dry-runs, hash-pinned wheel
download/offline install, project wheel build/install and installed-wheel replay.
The new [CPU pip supplement](../environments/reconstruction-cpu-pip.txt) fills the
explicit Conda snapshot's missing pip packages only in a reviewed new prefix.

Final installed-wheel commands run through the private run_isolated.py wrapper,
which records literal vectors/exit codes/resources, uses source as cwd, clears
inherited import paths and sets private runtime/JIT caches:

```sh
reconstruction_root="$PWD/.local/t008-reconstruction-01"
reconstruction_python="$reconstruction_root/env/bin/python"
python "$reconstruction_root/run_isolated.py" core-tests-fixed "$reconstruction_python" -I -m pytest -q -p no:cacheprovider -o pythonpath=
python "$reconstruction_root/run_isolated.py" numerical-tests "$reconstruction_python" -I -m pytest -q -p no:cacheprovider -o pythonpath= -m 'integration and numerical' -s
python "$reconstruction_root/run_isolated.py" fresh-inference-complete "$reconstruction_python" -I scripts/t005_deeponet.py infer --checkpoint .local/t005-autonomous-01/selected.pt --query .local/t005-cpu-01/training-01/query-8.json --output .local/reconstructed-inference.json
python "$reconstruction_root/run_isolated.py" hybrid-inference "$reconstruction_python" -I examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion .local/t006-autonomous-03/criterion.json --output .local/reconstructed-hybrid
python "$reconstruction_root/run_isolated.py" poisson-example "$reconstruction_python" -I examples/poisson.py
```

All exit0:126 core,31 numerical/one CUDA-only skip; fresh neural/hybrid fields
exactly equal saved values; original four-grid Poisson errors/rates unchanged.
Both selected.pt and its required selected.json integrity sidecar must be copied.
All output paths above already exist; use new directories for any repeat, not
overwrite. This is installed-wheel CPU reconstruction, separate from earlier
same-environment source replay; no GPU/multi-rank/remote-CI certificate follows.

## Current source/evidence inventory checks

The [delivery procedure](delivery/README.md) defines the source-only/private-data
boundary and detached metadata hashes. Inventory generation and its independent
verification use new private task utilities, leaving implementation untouched:

```sh
python -B .local/t008-backup-03/prepare_evidence.py
python -B .local/t008-backup-03/build_inventory.py
python -B .local/t008-backup-03/verify_inventory.py
python scripts/check_context.py
git diff --check
```

Outputs already created by a successful execution must not be reused. Actual
statuses/counts/hashes are recorded in docs/delivery/verification.json; generation
alone is not proof of completeness. No installation, scientific rerun, rights
grant or publication is implied. Future snapshots require new destinations.

## December acceptance replay

The retained T005/T006 private research inputs and the existing serial CPU
reconstruction prefix are prerequisites. Run from the repository root. The
training command replays the original two-stage experiment into a new private
directory and verifies both checkpoint hashes. The notice command reads the
reconstruction package records and writes JSON to stdout.

```sh
cpu_prefix="$PWD/.local/t008-reconstruction-01/env"
PATH="$cpu_prefix/bin:$PATH" CONDA_PREFIX="$cpu_prefix" "$cpu_prefix/bin/python" -I -B scripts/replay_poisson_training.py --output .local/training-replay-NEW
python3 -B scripts/reconstruction_notices.py .local/t008-reconstruction-01
```

For the frozen hybrid example use `--criterion examples/poisson_criterion.json`
with the matching private checkpoint and sidecar. Actual commands and results
from the review are in the [December acceptance record](reports/2026-12-08-acceptance.md).

## Updating commands

Final private delivery commands (both executed, exit0; paths already exist):

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py backup --output .local/t008-backup-02
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py replay --output .local/t008-backup-02
```

Backup verifies679 restored file hashes. Replay runs core126/native32 tests,
independent inference, hybrid, context and source-origin checks, all exit0.
No dependencies are installed; this is existing-environment source replay.
Choose a new private directory for any repeat; never overwrite backup01/02.
The final CPU timing-scope regression is included; historical evidence retained.

Update this file with the configuration change. Include prerequisites, whether optional dependencies are required, and whether a check writes artifacts or changes the environment. Keep long validation details in the relevant task; do not duplicate this registry in `AGENTS.md`.
