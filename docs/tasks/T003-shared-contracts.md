# T003: Second producer, evaluation boundary and run records

- Progress: Done
- Completion: Completed locally; owner accepted the reviewed implementation and recorded post-fix evidence on 2026-10-21. `Done` is the completion value supported by the workflow/context checker. Remote CI remains NOT RUN.
- Requirement IDs: R01, R05, R07, R12
- Entry: T002 adapter and owner-approved ADR-0003 design

## Goal / read set
Exercise the actual result contracts with another producer and explicitly separate execution from quality assessment. Read [math/API](../context/math-api.md), [hybrid](../context/hybrid-solving.md), [evidence](../context/experiments-and-evidence.md), [ADR-0001](../architecture/decisions/ADR-0001-baseline-decisions.md) and the T002 proposal.

## Scope and implementation
Use a deterministic surrogate/stub, not a purported trained neural model. A coarse-grid solve with declared transfer or an input-driven deterministic approximation is sufficient. The runtime producer must not obtain the analytical/reference solution from an evaluation store; a test fixture may construct a known candidate separately to exercise statuses.

Reuse the relevant Problem/Solution/SolveReport contract; do not force all internal algorithms to match. Add offline reference assessment and a minimal JSON manifest with source revision/dirty state, configuration, versions, producer ID, timestamps or elapsed times, seeds where used, execution and validation outcomes. Do not serialize native solver objects or invent a database.

Test distinct combinations: execution success with acceptable accuracy; execution success with failed accuracy; execution success with unknown reference error; non-finite output; non-convergence. Unknown accuracy is not itself execution failure. A failed/cancelled/timed-out execution is never reported as an accepted final solve.

Create an offline evaluator that can see reference data and a runtime boundary that cannot. A guard/spying reference provider should raise if the runtime path tries to access it. Perturb held-out labels and verify fixed runtime outputs/actions remain unchanged. Training/calibration use of designated reference data remains legal; tests must not accidentally prohibit supervised learning.

## Acceptance
Two real producers traverse the relevant shared contract; stub is labeled; independent status tests and no-reference-access tests pass; manifest JSON round-trips with no NaN masquerading as valid JSON; optional core imports remain clean. Update the API proposal with observed requirements and obtain owner acceptance before broadening it.

## Stop
Reference/error fields leak into runtime inputs, uncontrolled aliasing/ownership, a stub is advertised as a neural baseline, or generalization forces many unrelated modules. Reduce the public abstraction rather than expanding the framework.

## Evidence and handoff

### Approval, scope and inventory (2026-10-21)
- Base revision / branch: `8bec5e9` (`Initial commit`), `main`, with the pre-existing baseline intent-to-add files, modified README and untracked T001/T002 files/environment records. No staging, stash, reset, clean, commit or push occurred.
- Owner approval: the explicit request to finalize the latest reviewed ADR-0003 and implement the five T003 increments. Saved that reviewed design to [ADR-0003](../architecture/decisions/ADR-0003-poisson-pilot-api.md), marked Accepted with this approval provenance and updated the decision index. ADR-0001/0002 are unchanged. Numerical candidates and actual results remain for owner review, not silently promoted to broader guarantees.
- Read shared instructions, context map/status, this card, mathematical/hybrid/evidence/coding/workflow guidance, accepted baseline ADRs, existing proposal, package metadata, Poisson source/tests and utility evidence. Reused the existing `scientific-solvers` Python 3.14.8 environment; native tests confirm DOLFINx 0.11.0, real float64 PETSc and one MPI rank. No dependency resolution/install/update was attempted.
- New source: `contracts.py`, `p1.py`, `assessment.py`, `stub.py`, `manifest.py` under `src/scientific_solvers/`; new example `examples/poisson_records.py`; tests `test_generation.py`, `test_p1_contracts.py`, `test_manifest.py`.
- Existing files changed: `fenicsx.py`, import smoke test, README, command registry, status, this card, ADR-0003 and the ADR index. `poisson.py`, original T002 core/numerical tests, examples/poisson.py, pyproject/dependencies, CI workflow, environment files, earlier task evidence and all other pre-existing files were preserved.

### Small increments and test evidence
1. Wrote generation isolation/compatibility tests first: exit 1, three expected failures for the missing entry point. Added a shared private execution primitive and separate `generate_poisson`, which does not call the legacy combined function or assemble reference-error forms. Generation returns a validated finite candidate/SUCCESS or no candidate/FAILED; input/backend precondition exceptions remain explicit.
2. Added typed execution/assessment mappings and explicit status vocabularies, projecting native reports without modifying legacy dataclasses. Timing scope is required explicitly when projecting execution; legacy elapsed time still includes assessment. Existing SolveReport/ValidationReport field lists and solve_poisson keyword-only signature have regression tests. Boundary-only PASS is never projected as reference-error PASS.
3. Wrote core field/stub/assessment contracts before implementation: exit 2 for the missing assessment module. Added a bounded uniform-grid P1 validator, exact canonical supplied-grid stub checks and offline triangle integration. The core tests then passed. The first native comparison exposed native coordinates just outside [0,1] by roundoff; validation now consistently uses its documented 2e-14 coordinate tolerance. The exact canonical stub requirement was not relaxed. The comparison target 1e-10 was never widened.
4. Added the fixed polynomial nodal stub, labelled `deterministic-polynomial-stub`, accepting only geometry-only canonical grids. It emits no PETSc diagnostics, trained-model claim or analytical solution. Canonical coordinates/connectivity, positive area, exact expected cell coverage, duplicates/gaps, malformed fields, orientation, ordering and non-finite data are exercised. No general mesh framework was introduced.
5. Wrote manifest tests first: exit 2 for the missing module. Added schema-version-1 validation/read/write. Final tests cover nested non-finite values, overflowed JSON numbers, exact version types, missing/extra fields, duplicate keys, all 12 execution/validation combinations, action invariants, validation-before-creation, round-trips, existing-path and competing-writer refusal. Simulated interrupted I/O raises and may leave an incomplete file; publication deliberately remains non-crash-atomic.

Intermediate Ruff/mypy findings (formatting/imports, annotations, one redundant cast) were resolved; final checks below pass. Initial red tests and the coordinate guard failure are development evidence, not final acceptance failures. No unapproved environment mutation occurred.

### Pre-review implementation commands and outcomes
All commands below returned exit status 0. Tests used existing installed tools; optional/native tests do not skip missing backends.

| Exact command | Actual result |
|---|---|
| `ruff format --check .` | 16 files already formatted |
| `ruff check .` | All checks passed |
| `python -m mypy` | Success: no issues found in 16 source files |
| `python -m pytest -q` | 70 core tests passed, 15 numerical integration tests deselected; no skips |
| `python -m pytest -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s` | 15 passed, including all nine unchanged T002 numerical tests and six generation/assessment tests; no skips |
| `PYTHONPATH=src python examples/poisson.py` | PASS; original T002 errors, rates and KSP reasons reproduced exactly |
| `PYTHONPATH=src python examples/poisson_records.py --output-dir .local/t003/records-01` | Two actual producers, separate offline assessments, strict manifests written/read back successfully |
| `python scripts/check_context.py` | PASS: 37 Markdown files, 124 local links, nine task cards; local structure only |
| `git diff --check` | No whitespace errors |

The numerical suite was also saved with `(set -C; python -m pytest -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s > .local/t003/numerical-tests.log)`; exit 0, 15 passed. The example output-directory guard `test ! -e .local/t003/records-01` returned 0 before execution. Existing outputs are never reused or overwritten.

Additional `python -B` stdin checks (exit 0) verified matching active Conda prefix/Python 3.14.8, both manifest artifact hashes, native n=32 node-coordinate roundoff and preservation hashes. Standard-library Gauss quadrature and JSON/exclusive-create behavior were checked against primary references: [NIST DLMF](https://dlmf.nist.gov/3.5#v), [Python JSON](https://docs.python.org/3/library/json.html), [Python open](https://docs.python.org/3/library/functions.html#open). These sources do not substitute for the tests.

### Numerical findings and provisional parameters
The offline evaluator uses an affine P1 interpolant and a Duffy-mapped tensor Gauss-Legendre rule. For requested polynomial degree d, order ceil((d+2)/2) handles the Duffy (1-r) Jacobian; degrees 8 and 12 use 5x5 and 7x7 points. Reference-triangle weights sum to 1/2; multiply by the absolute physical determinant with no extra area factor. Monomials through each declared degree, affine fields, orientation reversal and physical-domain normalization pass core tests.

| Grid | New degree-8 relative L2 | Degree-12 relative L2 | Legacy UFL relative L2 | abs(8-12) | abs(8-UFL) |
|---|---|---|---|---|---|
| 8 | 0.042265546949068894 | 0.042265546948464169 | 0.04226554694879725 | 6.047e-13 | 2.716e-13 |
| 16 | 0.010754870020025313 | 0.010754870020022964 | 0.010754870020024348 | 2.349e-15 | 9.645e-16 |
| 32 | 0.0027008724971005959 | 0.0027008724971005456 | 0.0027008724971006475 | 5.031e-17 | 5.161e-17 |
| 64 | 0.00067598466967362224 | 0.0006759846696735702 | 0.0006759846696736724 | 5.204e-17 | 5.020e-17 |

Both comparisons satisfy the predeclared 1e-10 candidate criterion on all four grids. Legacy rates remain exactly 1.9744920307163027, 1.993492649147392 and 1.9983631008333633; boundary maxima remain zero and reasons 3,3,2,2. T002's [1.7,2.3] gate and original numerical fields/criteria are unchanged.

The n=32 example uses a predeclared demonstration tolerance 0.01. FEniCSx: SUCCESS/PASS, relative L2 0.002700872497100596. Polynomial stub: SUCCESS/FAIL, relative L2 0.08514830608681553. Both have reference norm approximately 0.5 and independently generated candidates. No reference data were passed to either producer; no runtime actions were selected. Label perturbation alters only offline measurements, while candidates/execution outcomes remain unchanged. A raising reference path is not accessed on unsuccessful execution; generation tests block both combined legacy solving and native reference assembly.

Numerical choices presented for owner review were degree-8/12 quadrature and the bounded 1e-10 comparison criterion; norm floor 1e-12 (zero and 1e-13 references give UNVERIFIED with absent relative metric); native-grid coordinate tolerance 2e-14 (observed n=32 deviation 2.220446049250313e-16), determinant guard 1e-15/n^2; and any production accuracy threshold. Local acceptance below covers the tested pilot and its recorded limits, not a general production threshold. The example's 0.01 is not a general accepted target. Stub coordinates/connectivity remain exact canonical values, with no relaxed coverage check.

### Artifacts, invariants and limits
- New private directory `.local/t003/records-01/` contains `fenicsx-poisson-field.json`, `fenicsx-poisson-run.json`, `deterministic-polynomial-stub-field.json` and `deterministic-polynomial-stub-run.json`. Both run records round-trip and SHA-256 hashes match their field files. Numerical comparison log: `.local/t003/numerical-tests.log`.
- Manifests contain revision/dirty state, relevant versions, method settings, declared criterion, producer IDs, artifact identities/hashes, seed=null, explicit timing scopes, execution and assessments, actions=[]. They reject unknown schema versions, non-finite/overflowed numbers and contradictory statuses. Serialization/validation precedes exclusive file creation; no atomic-publication/durability/recovery claim is made. A partial file from failed I/O must not be treated as success.
- Fresh core-only subprocess tests import all new modules without FEniCSx, MPI/PETSc, NumPy, neural or plotting imports. Native dependencies remain optional and unchanged. Non-finite candidates, PETSc failure and malformed geometry cannot become successful final solutions. Missing reference data produce UNVERIFIED rather than validation success or execution failure.
- Before/after SHA-256 inspection verifies the eight existing files and nine additions listed above are the only project changes (ordinary ignored caches excluded). All pre-existing private artifacts, environment snapshots, environment intent/explicit exports, original T002 tests/data classes and active Conda metadata are unchanged. Only the new `.local/t003/` outputs were created; no snapshot was overwritten.
- Verified scope remains serial real-float64 Poisson, the declared uniform triangular representations and standard-library offline assessment. No general mesh validator, trained neural model, Solver hierarchy or policy engine was added. TIMED_OUT/CANCELLED are contract/schema-tested outcomes, not implemented native timeout/cancellation services. No multi-rank MPI, GPU, broader PDE/platform accuracy, speedup, clean scientific reconstruction or remote CI was verified. Remote GitHub Actions is NOT RUN.
- Next safe action: T004 is ready for owner assignment, beginning with bounded benchmark specifications and reference-accuracy criteria. No dataset generation, package installation, commit or push is authorized by this closure.
- Owner completion acceptance: the owner's explicit 2026-10-21 request to finalize local T003 acceptance based on the review and recorded post-fix evidence; completion is local only.

### Review finding, post-fix evidence and local acceptance (2026-10-21)
The final read-only review found one low-severity defect: finite nodal values of 1.7e154 on a valid canonical n=2 grid, assessed against constant reference 1.0, caused `math.fsum` to raise `OverflowError` before the documented `ValueError` rejection. The focused fix catches only overflow from the two integrated sums and raises `ValueError("Overflow in integrated measurement.") from exc`. No overflow is converted to zero, null or UNVERIFIED. The regression `test_finite_candidate_fsum_overflow_is_value_error` in `tests/test_p1_contracts.py` reproduces the case and verifies the original exception is retained as the cause.

The following commands were actually executed during the preceding fix turn. Their outputs are recorded in the owner conversation; they were reconciled with the source/test fix during this documentation-only closure, not rerun here. The original saved `.local/t003/numerical-tests.log` remains pre-fix evidence and was not overwritten or relabeled as a post-fix log.

| Exact post-fix command | Actual result / exit status |
|---|---|
| `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_p1_contracts.py::test_finite_candidate_fsum_overflow_is_value_error` | Before the source fix: one failure with OverflowError, exit 1. After the fix: one passed, exit 0; cause assertion passed |
| `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_p1_contracts.py` | 18 passed, exit 0 |
| `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider` | 71 core tests passed, 15 numerical integration tests deselected, no skips, exit 0; not a combined core/native run |
| `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider -m 'integration and numerical' tests/test_generation.py tests/test_poisson_fenicsx.py -s` | 15 passed, no skips, exit 0; includes all nine T002 numerical tests |
| `ruff format --check src/scientific_solvers/assessment.py tests/test_p1_contracts.py` | Two files already formatted, exit 0 |
| `ruff check --no-cache src/scientific_solvers/assessment.py tests/test_p1_contracts.py` | All checks passed, exit 0 |
| `python -m mypy --no-incremental` | No issues found in 16 source files, exit 0 |
| `git diff --check` | No whitespace errors, exit 0 |

Post-fix native output reproduces every relative L2 value in the four-grid table above and the legacy rates 1.9744920307163027, 1.993492649147392 and 1.9983631008333633 exactly. The unchanged last-two [1.7,2.3] convergence gate passes; degree-8/12 and UFL comparison maxima remain 6.047e-13 and 2.716e-13, respectively.

Acceptance criteria are satisfied by the combined implementation, review and post-fix evidence: both actual producers exercise the shared records; the stub is explicitly labelled; independent statuses, failure/non-finite handling, reference isolation and label perturbation pass; continuous P1 assessment agrees within the declared bounded comparison tolerance; manifest round-trips, strict number/schema rejection and exclusive creation pass; and fresh core imports exclude scientific frameworks. No orchestration policy was introduced: label tests demonstrate unchanged producer candidates and execution outcomes with no runtime actions selected, not validation of a future policy engine.

The owner has accepted this bounded local implementation. T003 is Completed locally (`Progress: Done`); T004 is ready to start when assigned. Serial real-float64 behavior is verified. Multi-rank MPI, GPU and remote CI are unverified; remote GitHub Actions remains NOT RUN. Timeout/cancellation are schema outcomes only, and exclusive manifest writing is not crash-atomic. Numerical defaults remain bounded pilot settings, not broader mathematical or production guarantees. This closure changes only this card and `docs/STATUS.md`; implementation, accepted ADRs, dependencies, environment snapshots and Conda metadata are untouched. No commit or push occurred.

Documentation closure checks actually executed in this acceptance turn:

| Exact command | Actual result / exit status |
|---|---|
| `python scripts/check_context.py` | PASS: 37 Markdown files, 125 local links, nine task cards; exit 0. Local structure/links only, not scientific validation |
| `git diff --check` | No output or whitespace errors; exit 0 |

The earlier 37-file/124-link context result above belongs to pre-review implementation evidence. The closure adds the T004 status link, giving 125 links. No post-fix test-turn context run is claimed; the checker was run afresh for this documentation closure.
