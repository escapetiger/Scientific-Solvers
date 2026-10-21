# T002: First FEniCSx adapter and independent Poisson verification

- Progress: Done
- Completion: Completed locally; owner accepted the recorded evidence on 2026-10-21. `Done` is the completion value supported by the workflow/context checker. Remote CI remains NOT RUN.
- Requirement IDs: R01, R03, R12
- Entry: T001 core skeleton and the existing FEniCSx environment

## Goal
Build the smallest real classical path through a clear mathematical problem, FEniCSx execution, Solution and SolveReport. Strengthen the owner's smoke test to independent numerical evidence. Do not implement a second FEM library or require a finite-difference detour.

## Read set
[Math/API](../context/math-api.md), [numerical](../context/numerical-methods.md), [adapters](../context/backends-and-adapters.md), [architecture](../architecture/overview.md), [ADR-0001](../architecture/decisions/ADR-0001-baseline-decisions.md), current package tests.

## Problem and scope
Use `-Delta u = f` on the unit square, zero Dirichlet data, continuous analytical `u = sin(pi*x) sin(pi*y)` and `f = 2*pi^2*u`. Use scalar first-order Lagrange elements on successively refined triangular meshes. This verification problem is not itself the final parameterized dataset.

Create only the needed problem/adapter/result files, one example and tests. Keep DOLFINx imports inside its integration boundary and preserve native object/communicator lifetime. Mathematical fields must not depend on concrete DOLFINx types merely for annotations.

## Implementation
1. Draft an API ADR (Proposed) for actual input/output shapes, representation, status ownership, sampling and native-resource lifecycle. Do not create every type in the conceptual vocabulary.
2. Use installed-version FEniCSx APIs. Give each PETSc solve an explicit options prefix; assert positive converged reason or enable error-on-nonconvergence. Record solve behavior; do not equate an import or returned array with convergence.
3. Enforce boundary conditions, finite output and precision. Keep the test in double precision; define whether only real scalars are supported. Reject unsupported cases explicitly.
4. Compute relative L2 error against the **continuous UFL expression**, with adequately accurate quadrature (start at degree 8), not an interpolant in the same trial space. Check boundary values and meaningful reference norm. Record mesh sizes and solver settings.
5. Use at least 8, 16, 32, 64 cells per coordinate, or an explained equivalent refinement sequence. Expect P1 L2 convergence near order 2 on this smooth problem. Declare a last-two-rate window such as 1.7–2.3 before inspecting the result; investigate quadrature/algebraic tolerance rather than widening it to hide a failure.
6. The shipped `scripts/validate_fenicsx.py` is an independent environment verification aid, not the toolbox adapter. Its passing result does not replace tests exercising the new adapter. Keep this comparison explicit.
7. Add core-without-FEniCSx import tests and a dedicated backend-required integration check. Non-convergence, invalid inputs and non-finite fields must not be marked successful. Multi-rank MPI is not part of this initial serial gate.

## Acceptance
Runnable adapter example; recorded continuous-reference error/refinement rates; explicit solver reason; boundary and failure tests; core-only import remains valid; exact integration command registered. A numerical run must produce real output before the gate passes; document preparation is not that output.

## Stop
Unexpected environment mutation, native-resource crashes, missing backend, undefined shape transfer, or failed convergence criteria. Preserve logs and narrow the cause; do not switch Python versions on speculation.

## Evidence and handoff

### Inventory and scope (2026-10-21)
- Base revision / branch: `8bec5e9` (`Initial commit`), `main`. Entry retained the 39 baseline intent-to-add files, modified root README, four untracked T001 implementation files and two untracked environment records. No staging, reset, clean, commit or push occurred.
- Read AGENTS, context map, current status, command registry, this card, math/API, numerical, backend, architecture and coding/environment guidance, accepted ADR-0001/0002, package metadata, source/import tests and the independent utility. T001 has owner local acceptance; remote CI remains NOT RUN.
- Existing environment reused: `scientific-solvers`, Python 3.14.8; actual native imports confirmed DOLFINx 0.11.0, NumPy 2.5.4, PETSc 3.25.6, real float64 and COMM_WORLD size 1. No packages were installed, upgraded or reconfigured.
- Added only `src/scientific_solvers/poisson.py`, `src/scientific_solvers/fenicsx.py`, `examples/poisson.py`, two focused Poisson test files and [Proposed ADR-0003](../architecture/decisions/ADR-0003-poisson-pilot-api.md).
- Updated `pyproject.toml` for example/type-check scope and optional native typing boundaries; extended the import smoke test; updated README, command registry, status, this card and the ADR index. Accepted ADR files, native environment recipes/exports, snapshots, CI workflow, T000/T001 evidence and existing utilities were preserved.

### Implementation and verification design
- `PoissonProblem` describes only the fixed unit-square homogeneous-Dirichlet manufactured problem. The adapter uses scalar P1 triangles, degree-8 quadrature and the continuous UFL expression `sin(pi*x)*sin(pi*y)` for the source and reference; error is not measured against a same-space interpolant.
- Optional NumPy/UFL/DOLFINx/MPI/PETSc imports are inside `solve_poisson`. Core imports and validation need only the standard library. Missing native dependencies raise, and dedicated integration tests never turn missing backends into skips.
- Returned Solution owns immutable coordinate/value/triangle tuples; no native array aliases or communicator escape. Shapes are (N,2), (N,) and (T,3), with node ordering checked by boundary, index and total-area tests. The installed DOLFINx high-level LinearProblem handles PETSc destruction; COMM_WORLD is borrowed, never freed. No general sampling, arbitrary PDE or universal solver architecture was added.
- SolveReport records execution separately from ValidationReport. A finite boundary-corrupted field retains positive KSP/SUCCESS but has FAIL validation. PETSc errors, non-convergence and non-finite fields return FAILED with no field/assessment. Invalid input and invalid reference/error norms raise explicitly. The single-solve PASS criterion is boundary/reference-measurement validity, not an L2 accuracy bound; the separate study checks convergence.
- CG/Jacobi settings: actual rtol=1e-12, atol=1e-14, maximum 1000 iterations, unique PETSc prefix per solve. Non-convergence is handled by inspecting the reason rather than requesting a native exception; there is no fallback. Actual settings are recorded in each report. A real max_iterations=1 solve returned reason -3 after one iteration, FAILED, no solution and no validation.
- Expected P1 L2 order 2 and last-two rate window [1.7,2.3] were declared before the first study; all four errors must be finite, positive and decreasing. The window was not widened after observing results.
- Native API/memory-management behavior was checked against installed source and [DOLFINx 0.11 documentation](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.fem.petsc.html). Native typing is deliberately excluded from mypy traversal because optional libraries may be absent in core CI; our own modules/tests/example remain strict-checked, and real backend tests validate the integration.

### Executed commands and outcomes
All final commands below returned exit status 0. They used the existing environment; no installation or environment transaction was attempted.

| Exact command | Actual result |
|---|---|
| `ruff check --fix src tests examples` | No lint errors |
| `ruff format src tests examples` | Initially formatted four files; final seven Python files formatted |
| `ruff format --check .` | Seven files already formatted |
| `ruff check .` | All checks passed |
| `python -m mypy` | Success: no issues found in seven source files |
| `python -m pytest` | 18 core tests passed; nine numerical integration tests deselected, none skipped |
| `python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s` | Nine tests passed, none skipped; printed actual adapter errors/rates |
| `(set -C; PYTHONPATH=src python examples/poisson.py > .local/t002/adapter-poisson-evidence.json)` | Final adapter study PASS; JSON created without clobbering existing reports |
| `python scripts/validate_fenicsx.py --output .local/t002/independent-poisson.json` | Independent utility PASS on the same four grids; reasons all 4 with preonly/LU |
| `python scripts/check_context.py` | PASS: 37 Markdown files, 122 local links, nine task cards; local document structure only |
| `git diff --check` | No whitespace errors |
| `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` | Existing private snapshot remains ignored |

An initial `python -m mypy` run returned 1 for the PETSc scalar-constructor annotation. The adapter now explicitly constructs NumPy float64 only after checking the PETSc dtype; final strict typing and numerical tests pass. Earlier six-test numerical runs passed before the final three guard cases were added; the final nine-test result above supersedes those intermediate counts. Core collection remains independent of installed native libraries.

Exact additional real non-convergence probe (exit 0; printed FAILED, reason -3, one iteration):

```sh
PYTHONPATH=src python -c 'from scientific_solvers.fenicsx import solve_poisson; from scientific_solvers.poisson import PoissonProblem; solution, report, validation = solve_poisson(PoissonProblem(16), max_iterations=1); print(report); assert solution is None and validation is None and report.status == "FAILED" and report.ksp_reason < 0'
```

The numerical suite also injects non-finite output, boundary corruption, PETSc error, zero reference norm, NaN/negative squared error and a mocked complex-scalar alias, all restored by pytest monkeypatch. The complex guard test rejects a mocked unsupported mode; it is not a real complex-build verification. Core cases reject invalid mesh/iteration inputs, malformed/non-finite refinement data, first-order/non-decreasing results and missing backend imports in an isolated interpreter.

### Actual numerical evidence
Final adapter report: `.local/t002/adapter-poisson-evidence.json`; independent report: `.local/t002/independent-poisson.json`. New `.local/t002/` was created only after a `test ! -e .local/t002` guard; all earlier diagnostic reports are retained. No environment snapshot was overwritten. Timing includes setup/JIT/assessment/copying and is not a speed benchmark.

| Cells per axis | Adapter relative L2 error | Rate from previous grid | KSP reason | CG iterations |
|---|---|---|---|---|
| 8 | 0.04226554694879725 | — | 3 | 6 |
| 16 | 0.010754870020024348 | 1.9744920307163027 | 3 | 26 |
| 32 | 0.0027008724971006475 | 1.993492649147392 | 2 | 56 |
| 64 | 0.0006759846696736724 | 1.9983631008333633 | 2 | 114 |

All adapter boundary maxima are exactly 0; reference L2 norms equal 0.5 to floating-point precision. The independent preonly/LU utility measured relative errors 0.04226554694879777, 0.01075487002002604, 0.002700872497107746 and 0.0006759846697167381, with rates 1.9744920307160938, 1.9934926491438274 and 1.9983631007452438. Both pass their declared continuous-reference criteria. Utility success is comparison evidence, not a substitute for adapter tests. Earlier owner-reported Poisson/import checks remain historical reports; these are newly executed script/test results.

### Preservation, limits and handoff
- Before/after `python -B` stdin SHA-256 inspection confirms only the seven existing files and six additions listed above changed (ignored tool caches excluded). Accepted ADR-0001/0002, environment intent/explicit list, all environment snapshots and active Conda metadata are unchanged. No dependency resolution, installation or native-stack mutation occurred. FEniCSx JIT and ordinary tool caches may be populated; no raw private exports were published.
- No multi-rank MPI, GPU, complex/single-precision solve, general meshes, custom forcing, neural integration, speedup, clean scientific reconstruction or remote CI was verified. Core dependency metadata remains empty. T001's historical wheel was preserved and lacks the new modules; its old installed-wheel command is explicitly historical in the registry, not a current T002 packaging claim.
- Proposed ADR-0003 remains a proposal for the bounded public shapes/ownership choices; local T002 acceptance does not silently approve it as a durable ADR. Accepted baseline ADRs were not modified. Numerical results certify only this serial smooth manufactured problem and the declared gate.
- Review findings: initial typing issue resolved; independent utility and adapter evidence kept distinct; execution/validation separation and no-backend imports tested. No remaining local test failure is known.
- Next task: T003, using the existing adapter and Proposed ADR-0003 under its bounded read set/scope, after owner assignment. No commit/push or accepted-ADR change is authorized by this handoff.
- Owner completion acceptance: explicitly granted by the owner's 2026-10-21 request to finalize local T002 acceptance using the recorded evidence. Local acceptance satisfies this task's serial gate, not a multi-rank/GPU/remote CI gate.

### Re-execution verification (owner follow-up, 2026-10-21)
The repeated T002 request was executed against the existing implementation. Before editing, reread the shared instructions, context map, status/commands, this task, relevant math/numerical/backend guidance, accepted ADRs and Proposed ADR-0003; inspected the package, tests, example, metadata and current dirty Git tree. No missing slice or source defect was found, so only this evidence section was changed. At that verification, status remained `Ready for review`, with owner acceptance pending; local acceptance is recorded below.

Actual native imports and interpreter/prefix assertions reconfirmed `scientific-solvers`, Python 3.14.8, DOLFINx 0.11.0, NumPy 2.5.4, PETSc 3.25.6, real float64 and one MPI rank. No reinstall, upgrade or environment reconfiguration occurred.

Commands actually rerun for this follow-up, all exit status 0:

| Exact command | Result |
|---|---|
| `ruff format --check .` | Seven files already formatted |
| `ruff check .` | All checks passed |
| `python -m mypy` | Success: no issues found in seven source files |
| `python -m pytest` | 18 passed, nine numerical tests deselected; no skips |
| `python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s` | Nine passed; reproduced the recorded four-grid errors/rates and exercised failure paths |
| `PYTHONPATH=src python examples/poisson.py` | PASS; JSON printed to stdout, no existing report file overwritten |
| `python scripts/check_context.py` | PASS: 37 Markdown files, 122 local links, nine task cards |
| `git diff --check` | No whitespace errors |
| `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` | Private snapshot remains ignored |

The fresh example reproduced relative errors 0.04226554694879725, 0.010754870020024348, 0.0027008724971006475 and 0.0006759846696736724; rates 1.9744920307163027, 1.993492649147392 and 1.9983631008333633. Reasons were 3, 3, 2 and 2, and boundary maxima were zero. The predeclared degree-8 continuous-reference, order-2/[1.7,2.3] gate passed unchanged. The independent utility's earlier report remains recorded evidence; it was not rerun during this follow-up.

Before/after SHA-256 inspection through `python -B` stdin confirms this task card is the only changed project file (ignored tool caches excluded); all private `.local/` artifacts/reports/snapshots and active Conda metadata are unchanged. Accepted ADRs and core dependency metadata were preserved. No multi-rank MPI, GPU, remote CI or broader PDE capability was newly verified or claimed; no commit or push occurred.

### Owner local acceptance (2026-10-21)
The owner explicitly approved finalizing local acceptance from the existing implementation and recorded evidence. All T002 acceptance criteria are satisfied: runnable Poisson example; four-grid continuous-reference measurements and declared rate gate; positive PETSc reasons and real failure handling; boundary/non-finite/invalid-input tests; clean core imports; and a registered backend-required integration command. This closes T002 locally without broadening its scope.

During acceptance, a standard-library `python -B` stdin verification read `.local/t002/adapter-poisson-evidence.json`, compared all four saved errors with the exact values in the table above, recomputed the three rates using log(error ratios)/log(mesh ratios), and checked exact agreement with the saved/reported rates. It exited 0: PASS. Errors decrease strictly; the last two rates 1.993492649147392 and 1.9983631008333633 satisfy [1.7,2.3]. Saved reasons are 3,3,2,2 with SUCCESS execution, PASS boundary assessment and zero boundary maxima.

Accepted test evidence remains the recorded exit-0 runs: `python -m pytest` (18 passed, nine numerical tests deselected), `python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s` (nine passed, no skips), and `PYTHONPATH=src python examples/poisson.py` (PASS). These include the real max_iterations=1 PETSc failure (reason -3, no solution/validation), injected failure checks, and fresh core-only subprocess imports. Numerical tests, solves, Ruff and mypy were not rerun during this documentation-only acceptance; the saved-report comparison and document checks were actually executed now.

Acceptance checks executed now:
- `python scripts/check_context.py` — exit 0; PASS: 37 Markdown files, 122 local links, nine task cards.
- `git diff --check` — exit 0; no whitespace errors.
- Before/after SHA-256 inspection through `python -B` stdin — only this card and `docs/STATUS.md` changed; solver/source/configuration, accepted ADRs, all private artifacts/snapshots and active Conda metadata remain unchanged.

Verified scope is serial real-float64 DOLFINx 0.11.0 on Python 3.14.8 for this fixed manufactured P1 problem. Multi-rank MPI, GPU, complex/single-precision solves, broader PDE/platform compatibility and remote CI remain unverified; GitHub Actions is explicitly NOT RUN and no CI-passed gate is claimed. Earlier owner-reported FEniCSx checks remain distinct from the adapter/utility results. No package installation, environment mutation, snapshot overwrite, commit, push or T003 implementation occurred. Proposed ADR-0003 retains its status.
