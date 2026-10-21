# Current state

Baseline date: 2026-10-20. Local inventory updated: 2026-10-21. Update after a meaningful task outcome, not for every edit.

## Observed locally during T000
- Repository: `Scientific-Solvers`, branch `main`, base commit `8bec5e9` (`Initial commit`). Configured fetch/push remote: `git@github.com:escapetiger/Scientific-Solvers.git`. Personal ownership and independence are owner-confirmed; remote visibility was not checked.
- Entry Git state: 39 incoming files marked intent-to-add, plus untracked `environments/environment.yml` and `environments/conda-linux-64-explicit.txt`; no staged content changes. Existing work was preserved. Documentation, shared instructions and three utility scripts exist; `pyproject.toml`, source package, tests and CI workflow do not.
- Active Conda environment: `scientific-solvers`; Python 3.14.8; interpreter prefix matches `CONDA_PREFIX`. DOLFINx distribution metadata reports 0.11.0.
- Available tools: pytest 9.1.1, Ruff 0.17.1, mypy 2.4.0, pip 26.2.1, Conda 26.5.3, Codex CLI 0.163.0 and Claude Code 2.1.306. Hatchling is not installed as a Python distribution. No installation, upgrade or environment recreation was performed.
- Private `.local/environment-snapshots/baseline-01` exists and is ignored. Its capture report is `COMPLETE`; seven recorded exports returned zero and their output files exist. Raw snapshot contents remain private. This is metadata evidence, not a numerical or clean-reconstruction certificate.
- Shared instructions are in `AGENTS.md`; `CLAUDE.md` imports it. The Codex read-only entry review is available in the owner conversation. For local T000 acceptance, the owner's 2026-10-21 closure request confirms the earlier independent Claude entry review as available evidence. Its detailed report is not reproduced or independently rechecked here. A second Claude review was deliberately not required under the owner's resource-conscious workflow.
- No legacy `docs/reference/` or `docs/adr/` tree exists; no documentation migration is required. The context checker passes; detailed evidence and approved T001 choices are in [T000](tasks/T000-adopt-baseline.md).

## Owner-reported scientific evidence
The owner reports successful FEniCSx imports, mesh/function-space construction and single-process Poisson assembly/solve. These runs were not repeated during T000. The previous Poisson smoke test measured error against an interpolated analytical field; it supports a smoke-test claim, not a reference convergence certificate. The shipped validation utility and T002 use the continuous analytical expression instead.

## Not established
Remote visibility; Python compatibility beyond the tested 3.14.8 baseline; clean scientific-environment reconstruction; multi-rank MPI; GPU behavior; PyTorch/JAX/DeepXDE integrations; model training; calibrated reliability; end-to-end speedup; release/license authorization. Remote CI has not run. The T002 serial manufactured-problem study below establishes no broader numerical guarantee.

## T002 locally complete (2026-10-21)
The optional lazy FEniCSx adapter now solves the fixed unit-square manufactured Poisson problem with real-float64 P1 triangles and zero Dirichlet data. It returns detached nodal/triangle data, execution facts and a separate continuous-reference/boundary assessment. PETSc non-convergence/errors and non-finite fields do not return successful solutions. The public pilot API is documented in a new Proposed ADR-0003; accepted ADRs remain unchanged.

Executed locally with DOLFINx 0.11.0, NumPy 2.5.4, PETSc 3.25.6 and one MPI rank: 8/16/32/64 grids produced relative L2 errors approximately 0.04226555, 0.01075487, 0.00270087 and 0.000675985; rates 1.974492, 1.993493 and 1.998363 satisfy the predeclared last-two [1.7, 2.3] order-2 gate. Boundary max is zero, reference L2 norm is 0.5, and all KSP reasons are positive. The independent utility also passed as separate evidence; this does not replace adapter tests or recast earlier owner reports as script runs.

Core tests and nine backend-required numerical tests pass; missing native dependencies are errors for the dedicated integration command. Reports are under `.local/t002/`; existing environment snapshots are preserved. Exact commands, failure tests and verification limits are in the T002 card. No installation, native-stack change, multi-rank MPI/GPU support or remote CI run is claimed.

The owner explicitly accepted T002 locally on 2026-10-21. The saved four-grid errors and rates were checked against the recorded results and the rates recomputed exactly; the last-two [1.7,2.3] gate passes, boundary maxima are zero and PETSc reasons are positive. Context/whitespace checks passed during acceptance. The 18 core tests, nine numerical tests, Poisson example and failure-path results are prior executed evidence, not new runs during documentation-only acceptance. T002 uses `Progress: Done` with `Completion: Completed locally`. Remote GitHub Actions remains NOT RUN; Proposed ADR-0003 is not automatically accepted by task closure.

## T001 locally complete (2026-10-21)
The minimal Hatchling package now exists: `scientific-solvers` / `scientific_solvers`, version `0.1.0.dev0`, src layout, no core runtime dependencies and only pytest/Ruff/mypy in the development extra. Metadata permits Python `>=3.14,<3.15`; local verification used 3.14.8 only.

Ruff formatting/lint, strict mypy, the source smoke test and the private installed-wheel smoke test pass locally. The smoke test uses a fresh isolated subprocess with site packages disabled and checks that optional framework modules are absent. A normal dependency-checked wheel installation under `.local/t001/core-final` succeeded; its metadata and source version agree. Hatchling was provisioned only in pip's temporary build isolation; the active Conda environment and baseline snapshots were preserved.

One minimal CPU GitHub Actions workflow is configured with read-only permissions, disabled persisted checkout credentials, installed-package tests and the context checker. It was reviewed locally; remote CI is NOT RUN. The owner explicitly accepted T001 locally on 2026-10-21 using the recorded implementation and verification evidence. Source and existing installed-wheel smoke tests were rerun successfully for acceptance, together with context and whitespace checks. Exact commands, artifact paths, preservation evidence and verification limits are in [T001](tasks/T001-engineering-skeleton.md). Local completion does not claim a remote CI-passed gate.

## Active baseline and next action
See [ADR-0001](architecture/decisions/ADR-0001-baseline-decisions.md) for terminology and [ADR-0002](architecture/decisions/ADR-0002-repository-and-environment.md) for confirmed repository/environment facts. Concrete API fields and package compatibility remain task decisions.

T000 is complete with explicit owner local acceptance on 2026-10-21; its task card uses the supported `Done` progress value and records `Completion: Completed`. Closure checks passed: context structure/links, whitespace, private snapshot ignore/existence and explicit snapshot integrity. No scientific or clean-install gate is claimed.

The owner's follow-up closure request was verified again on 2026-10-21: all requested checks returned zero, all nine private snapshot files were unchanged across the verification, and the explicit Conda list still matched its recorded hash. No environment or T001 implementation work was performed.

T001 is locally complete with owner acceptance; its card uses `Progress: Done`. Remote GitHub Actions remains NOT RUN and requires separate authorization before execution or a CI-passed claim.

[T004 — benchmark specifications, references and isolated datasets](tasks/T004-benchmarks-and-data.md) is Done with the owner's bounded ACCEPT WITH EXPLICIT LIMITATIONS approval on 2026-10-21. Poisson Benchmark v1, Heat Benchmark v1, 1D Periodic Transport Benchmark v1 and Dataset Protocol v1 (including the concrete dataset-v1 schema) are approved for documented research and development. Next: [T005 — neural baseline](tasks/T005-neural-baseline.md) is ready to start; no T005 work has begun. [T003 — second producer, evaluation boundary and run records](tasks/T003-shared-contracts.md) is Completed locally with the owner's explicit acceptance on 2026-10-21; its card uses the supported `Progress: Done` value. The owner's earlier implementation request approved ADR-0003, which remains Accepted and unchanged. Earlier T002 references to its Proposed status describe the state at T002 acceptance. Approved scope remains compatible reference-free generation, minimal shared mappings, continuous P1 assessment, canonical-grid polynomial stub and strict exclusive-create manifests. No hierarchy, policy engine or neural framework is authorized.

T003's final review found one low-severity integrated-sum overflow exception mismatch. The focused fix translates math.fsum OverflowError into ValueError with the original cause; its finite-1.7e154 regression passes. Recorded post-fix results are 71 core tests passed with 15 numerical tests deselected, and a separate 15-pass native suite including all nine T002 tests. The focused regression, all 18 P1 contract tests, Ruff formatting/lint, strict mypy and whitespace checks pass. These are executed results from the preceding fix turn, not fresh test runs during documentation-only closure. The reference-free generation path preserves the legacy T002 API, boundary-only validation, report fields and exact recorded four-grid errors/rates. The evaluator's largest degree-8 versus degree-12 difference remains about 6.05e-13; its largest difference from UFL remains about 2.72e-13, below the bounded 1e-10 comparison criterion.

The two-producer example at n=32 produced FEniCSx SUCCESS/PASS (relative L2 0.0027008724971) and labelled polynomial-stub SUCCESS/FAIL (0.0851483060868) at the predeclared demonstration threshold 0.01. Both strict manifests round-tripped and their field artifact hashes matched. Full status-matrix, reference-isolation, malformed-field/grid, quadrature and no-overwrite/JSON safety tests pass. Reports are in `.local/t003/`; previous snapshots remain preserved.

Local acceptance covers the tested pilot and its recorded numerical settings: Duffy/tensor-Gauss degree 8 compared with 12, the 1e-10 comparison criterion, reference-norm floor 1e-12, coordinate roundoff tolerance 2e-14 and scale-aware determinant guard 1e-15/n^2 for native uniform grids. These remain bounded pilot settings, not general guarantees. The stub remains exactly canonical. No application-wide accuracy threshold is approved; 0.01 is only the example's declared criterion. Verified native behavior remains serial real-float64. Multi-rank MPI and GPU are unverified; remote GitHub Actions remains NOT RUN. No trained model or timeout/cancellation executor is claimed. Exclusive manifest creation is intentionally not crash-atomic. Closure modifies documentation only; accepted ADRs, implementation, dependencies, environment snapshots and Conda metadata are preserved. Do not recreate the repository, reinstall FEniCSx or downgrade Python.

T003 documentation closure checks were executed in the acceptance turn: `python scripts/check_context.py` returned 0 (37 Markdown files, 125 local links, nine task cards), and `git diff --check` returned 0 with no whitespace errors. Scientific acceptance rests on the recorded implementation/review/post-fix tests and owner approval, not these documentation checks alone.

## T004 development history before owner acceptance (2026-10-21)

The chronological entries below retain their original scope/status statements.
The completion record after this history governs current task and approval status.

Proposed Poisson, heat and periodic 1D transport specifications, common metrics,
leakage-safe group splits and a separately versioned dataset catalog are in
[the benchmark proposal](benchmarks/README.md). None is approved or implemented
as a new package API. The bounded diagnostic reused the existing environment
(Python 3.14.8, DOLFINx 0.11.0, NumPy 2.5.4), returning zero in 5.451754 s.
Poisson retained order-2 convergence at the existing parameter point; heat
showed order-1 modal time stepping and order-2 reference interpolation, not a
native heat solver; smooth upwind transport showed order-1 convergence in both
directions with mass drift below 3.166e-17. Exact commands, timings, accuracy
limits and private report path are in T004. No production data or neural
training was run. Dataset schema/reader, parameter/OOD checks and independent
native heat convergence remain pending. Owner approval is the next gate; T004 is not
complete. No environment, snapshot, accepted ADR or existing solver/test source
was modified. Multi-rank MPI/GPU are unverified; remote CI remains NOT RUN.

T004 refinement added a bounded native heat entry check: n=16, 32/64 steps,
all four checkpoints, positive KSP reasons, zero boundary values and decreasing
discrete energy; energy-balance residual <=1.687e-15. Final relative L2 errors
were 0.009390764919 and 0.011260950204; their increase under dt refinement shows
mixed space/time error, not a convergence certificate. A one-iteration solve
failed as expected with reason -3 and no candidate. The complete diagnostic
passed in 11.682855 s. Existing modal/interpolation evidence is unchanged.
Poisson remains the first formal candidate; all benchmark/protocol documents
remain Proposed. The review baseline specifies 80 instances per PDE (240 total),
balanced transport signs as ID, separate OOD transformations, train-only
normalization, frozen calibration/final-label boundaries and cost/hash records.
Counts support plumbing tests, not rare-failure or model-quality certification.
No full dataset, neural training, run-v1 change or accepted-ADR edit occurred.

T004 readiness review added capped native heat refinement: n=8/16/32/64 at
2048/4096 steps passed the spatial-rate and <=10% time-contribution checks
(last-two rates 2.001532,2.040617; max contribution 4.573%). A fixed n=64
temporal study against native Richardson extrapolation passed with last-two
rates 0.992646,0.996304 and reference discrepancy 1.841e-8. This extrapolation
method remains Proposed for owner approval; it does not establish the original
continuous-reference temporal-dominance alternative. Native parameter/OOD and
mid-trajectory failure remain pending. Independent transport studies are
defined but not run; Poisson's new parameter/OOD cases also remain unverified.
Ten DEVELOPMENT_ONLY dataset-fixture tests passed. An actual eight-instance
analytic-label batch, after canonical physical-identity refinement, wrote/read/verified
22 files, 107,797 bytes in 0.10 s
whole-process wall time; no full-pool throughput or memory claim is made.
Physical-ID checks ignore mesh/time-window derivatives; the earlier batch is
preserved separately. The production catalog, sampler, field normalization/calibration and final-label
access controls remain unimplemented. All cards/protocol stay Proposed, T004
stays In progress and owner decisions/generation authorization remain pending.

T004 final bounded work packages now add selected parameterized native Poisson
checks (35 nominal cases; five four-grid studies), fourteen native heat ID/OOD
trajectories, four finer heat reference-budget checks and two forced
mid-trajectory failures. Sixteen independent signed transport space/time cases
and twelve signed OOD cases were executed. Continuous references were checked
against the parameterized native PDE identities, with physical-domain metrics.
Coarse heat/transport diagnostics do not all meet proposed reference budgets;
selected finer cases pass, without certifying whole populations. Fixed-mesh heat
extrapolation remains only a temporal-discretization diagnostic.

Seven additional catalog-prototype tests pass. A tiny actual-solver batch has
nine development groups/eleven views, explicit one execution failure and one
accuracy failure, grouped mesh/window variants, training-only physical field/time
and parameter normalization, frozen calibration/final-access guards and hashed
artifacts. It wrote 45 files / 1,144,973 bytes in 3.40 s whole-process wall, peak
RSS 202,664 KiB. This supersedes the earlier fixture-only readiness limitations
for these bounded cases; production exact-count sampling, hardened final-label
storage, learned calibration, population-wide reference budgets and full-pool
cost remain unverified. No full dataset or training was run. Existing core suite
71 passed/15 deselected and numerical suite 15 passed; exact T002 four-grid
results are unchanged. T004 remains In progress and all benchmark/protocol
specifications Proposed. Owner review is next; no accepted ADR, package source,
environment or snapshot changed. Multi-rank MPI/GPU remain unverified; remote
GitHub Actions remains NOT RUN.

T004 now includes reusable bounded dataset infrastructure, beyond the earlier
prototype: standard-library dataset v1 catalog/reader/sampler, numerical producer
adapter, qualified-label/retry histories, training-only field/time/parameter
normalization, role/freeze access and per-attempt/instance/end-to-end costs.
Exact-count development roster metadata is sampled without generating a full
pool. A nine-instance batch recorded 18 attempts: one execution failure, eight
accuracy failures and nine retries, ending with nine qualified numerical labels
under unchanged 0.5% ID / 1% OOD gates. Whole-process wall 3.50 s, peak RSS
197,828 KiB; 53 files / 1,288,668 bytes. Initial and final run directories remain
separate under `.local/t004-infrastructure-01/`. Core suite: 103 passed,
16 deselected; numerical suite: 16 passed, 103 deselected, including exact legacy
Poisson results and the three-PDE deterministic replay/failure/retry integration.
Ruff/mypy pass. Runtime inputs remain reference-free; offline readers guard
training/validation/calibration/final roles and bind freezes to catalog and
normalization hashes. Functional access controls do not provide OS isolation.
No full production dataset, neural training, environment/accepted-ADR change,
snapshot overwrite, commit or push occurred. T004 remains In progress, all
benchmark specifications/protocol Proposed; T005 has not begun. Owner review
is required before completion. Multi-rank MPI/GPU and remote CI remain unverified
(remote CI NOT RUN).

## T004 completed locally; T005 ready (2026-10-21)

The owner explicitly accepted T004: ACCEPT WITH EXPLICIT LIMITATIONS. Progress
is Done for the bounded benchmark/reference/data-infrastructure deliverable;
no full production dataset is required or authorized by closure. All four v1
benchmark/protocol specifications and the concrete bounded dataset-v1 schema
are approved for their documented research and development scope. Equations,
parameter ranges, OOD definitions, quality thresholds, split semantics and
implementation/schema behavior are unchanged. Existing immutable development
catalogs retain protocol.status=PROPOSED; that serialized historical literal
does not negate the owner's documentation approval or authorize artifact changes.

Acceptance relies on recorded 103-pass core and 16-pass native suites and the
final read-only audit, including nine allowed/27 denied role reads and artifact/
source integrity checks; they were not rerun in this closure. Heat's fixed-mesh
extrapolation establishes temporal-discretization behavior, not the original
continuous-reference temporal-dominance condition, which remains unverified.
Access controls provide workflow-role isolation, not filesystem or hostile-process
isolation. Population-wide label accuracy, full-pool generation cost, sealed
final-reference storage, learned calibration, multi-rank MPI and GPU remain
unverified or deferred. Remote CI remains NOT RUN. Tiny-batch timings are not
full-pool performance guarantees; no unqualified label is promoted by acceptance.

T005 is ready to start under its own entry checks; it has not begun. Only owning
documentation/status records change in this closure. Existing implementation,
accepted ADRs, dependencies, Conda environment, snapshots and Git history are
preserved; no commit or push.

Documentation-only closure checks returned zero: `python scripts/check_context.py`
(PASS: 42 Markdown files, 145 local links, nine task cards) and `git diff --check`
(no whitespace errors). A before/after hash comparison found all 37 checked
implementation/test/script, environment-record, CI/configuration and decision
files unchanged. These checks do not replace the prior numerical/test evidence.

Current task progress and detailed evidence belong in the task card. T000 completion rests on the existing baseline evidence, the owner's explicit acceptance and the closure checks, not documentation checks alone.
