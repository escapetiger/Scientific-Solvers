# T000: Adopt shared context and capture the current baseline

- Progress: Done
- Completion: Completed; locally accepted by the owner on 2026-10-21. `Done` is the completion value supported by the current workflow and context checker.
- Requirement IDs: R01, R03, R12
- Entry: an existing Scientific-Solvers worktree and `scientific-solvers` environment reported by the owner

## Goal
Bring the live repository's documented state into agreement with observed facts. This is not a repository-creation, reinstall or broad implementation task.

## Read set
[STATUS](../STATUS.md), [engineering context](../context/engineering-baseline.md), [environment](../development/environment.md), [ADR-0002](../architecture/decisions/ADR-0002-repository-and-environment.md), [commands](../COMMANDS.md).

## Permitted work
Inspect repository files and existing checks; integrate this documentation baseline after reviewing conflicts. Write task/status/environment evidence locally. No dependency changes, remote writes, license changes, PDE API implementation or unrelated repositories. Preserve unknown files and user edits.

## Steps
1. Inspect working tree, current branch, repository root and existing metadata. Confirm the configured remote points to the personal account without printing credentials; do not assume a username or home path. Note whether the Python package/CI already exists.
2. Review incoming documentation changes and the retirement of unmodified old `docs/reference/` copies. Leave modified legacy files for explicit review; do not let them continue as current authority. Merge README/ignore rules without discarding user text.
3. Run the context checker. Confirm `.local/` is ignored, then capture the active environment into a new local snapshot directory. Do not claim that capture proves numerical compatibility.
4. Start Codex and Claude Code separately from the root. Ask each, read-only, to identify shared instructions, confirmed facts, pending decisions and the T001 read set. Record installed tool versions and observed results. An agent's self-report is an operational smoke check, not proof of perfect compliance; investigate unexpected global/local overrides without modifying them automatically.
5. Inspect installed developer tools. Record the intended local distribution/import names (suggested `scientific-solvers` / `scientific_solvers`), build backend, one static checker, and basic CI approach. Resolve only choices needed for T001. Public package ownership, license and GPU support need not block local package tests.
6. Update current state with observed repository facts; preserve the distinction between owner-reported earlier runs and newly captured evidence.

## Acceptance
`python scripts/check_context.py` passes; both agent entry tests are recorded; captured snapshots exist privately; no environment installation/downgrade occurred; no external-project dependency appears; next package task has enough concrete configuration to proceed.

## Stop
Unexplained user changes, unsafe remote/account ambiguity, active concurrent writers, capture interpreter mismatch, or conflicting existing instructions. Report the specific issue; do not wipe the tree or environment.

## Evidence and handoff

### Inventory and provenance (2026-10-21)
- Base revision / branch: `8bec5e9` (`Initial commit`), `main`, existing `Scientific-Solvers` worktree. Fetch/push remote is `git@github.com:escapetiger/Scientific-Solvers.git`; personal-account ownership is owner-confirmed; visibility was not queried.
- Entry dirty state: 39 incoming files marked intent-to-add (` A`), two untracked environment files, and no staged content changes. These are pre-existing owner changes, not 39 files authored by this task. No reset, stash, staging, commit or push was performed.
- Actual tree: shared instructions, documentation and three utility scripts; no package metadata, source package, tests or CI workflow. No legacy `docs/reference/` or `docs/adr/` tree needs migration. Root README and existing ignore rules were preserved.
- Active environment: `scientific-solvers`, Python 3.14.8; interpreter prefix matches `CONDA_PREFIX`. DOLFINx metadata reports 0.11.0; earlier numerical successes remain owner-reported, not rerun here.
- Existing private capture: `.local/environment-snapshots/baseline-01`, captured at `2026-10-21T03:43:04.065975+00:00`. Report status `COMPLETE`, zero failed exports, all seven recorded command return codes zero, all output files present. This task inspected only summary metadata for reporting, retained raw contents privately, and did not repeat capture. Snapshot metadata is not numerical validation.

### Entry review evidence
- Codex: the latest read-only entry review in the owner conversation inspected the shared instructions, both accepted ADRs, state, pending decisions and T001 read set. It reported missing inventory/handoff evidence, the reused snapshot destination, misleading migration reference, existing prefixed environment intent, and unresolved tool choices. These documentation findings are addressed here. Its context check passed: 36 Markdown files, 111 local links, nine task cards.
- Claude Code: the owner's 2026-10-21 closure request confirms the earlier independent Claude entry review as the available evidence and explicitly accepts its use for local T000 closure. The review text/artifact is not reproduced in this session, so detailed findings, launch context and override checks are not independently asserted here. A second Claude review was deliberately not required under the project's resource-conscious workflow, as directed by the owner; no new Claude review was run or claimed. This owner confirmation resolves the evidence-provenance item left pending in the preceding handoff.
- Current observed versions: Codex CLI 0.163.0; Claude Code 2.1.306. The previous Codex review observed Claude Code 2.1.304; this task did not upgrade it. Agent self-reports are operational evidence, not proof of perfect compliance.

### Owner-approved T001 choices
Approval source: the owner's explicit 2026-10-21 request to complete T000 documentation only. This records the bounded choices delegated by ADR-0002; it does not rewrite that accepted record or authorize publication.

| Choice | Approved value / observed availability |
|---|---|
| Distribution / import package | `scientific-solvers` / `scientific_solvers`; no claim of PyPI ownership |
| Build backend | Hatchling; not installed as a Python distribution; installation remains a separate approved action |
| Tests | pytest; 9.1.1 available |
| Formatting / lint | Ruff; 0.17.1 available |
| Static typing | mypy; 2.4.0 available; no competing checker selected |
| CI | Minimal CPU GitHub Actions workflow; not implemented or run |
| Development Python | Existing Conda Python 3.14.8; wider compatibility untested |

### Changes and review disposition
- Changed files in this task only: `docs/STATUS.md`, this card, `docs/development/environment.md`, `docs/COMMANDS.md`, `docs/README.md`, and `environments/environment.yml`.
- Replaced the capture registry's existing `baseline-01` destination with a timestamp/process-ID destination; the utility also refuses an existing output path. No new capture was needed or run.
- Removed the nonexistent migration-guide reference; no legacy migration is needed.
- Preserved the environment intent dependency list, removed its machine prefix and declared `conda-forge` before `defaults`. This edits a recipe only, without changing Conda configuration, channels or installed packages. No clean reconstruction is claimed.
- Preserved `environments/conda-linux-64-explicit.txt`; its SHA-256 is `4dd68daf1427055583ad365aad0dc163270d2c9806826f6010948c9977f79f2b`. `.local/` remains ignored and private. The active environment and all other pre-existing files are preserved.
- T001's read set remains the shared entry documents, applicable ADRs, engineering context, coding standards, environment guide, command registry and this recorded evidence; use the workflow guide for review/handoff. Its package/code/CI work was not started.

### Commands and outcomes
Inspection ran from the repository root. The inventory, version, environment-intent and snapshot-export results in this section were recorded during the preceding T000 work; they were not all rerun at closure. Checks actually rerun at closure are listed separately below.

| Command / inspection | Outcome |
|---|---|
| `git status --short --untracked-files=all` | Exit 0; dirty state recorded above |
| `git log -1 --oneline` | Exit 0; `8bec5e9 Initial commit` |
| `git remote -v` | Exit 0; configured personal-account remote recorded above |
| `git diff --stat` and `git diff --cached --stat` | Exit 0; 39 incoming files; no staged content changes |
| `ruff --version` | Exit 0; `ruff 0.17.1` |
| `codex --version` | Exit 0; `codex-cli 0.163.0` |
| `claude --version` | Exit 0; `2.1.306 (Claude Code)` |
| `conda --version` | Exit 0; `conda 26.5.3` |
| `python -B` inspection via stdin | Exit 0; checked interpreter/prefix, installed distribution metadata, snapshot summary/return codes/file existence, channel labels, legacy directory absence and explicit snapshot hash; no raw snapshot contents reported |
| `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` | Exit 0; private snapshot path ignored |

Final checks (all exit 0):
- `python scripts/check_context.py` — PASS: 36 Markdown files, 113 local links, nine task cards; local structure/links only.
- `git diff --check` — no whitespace errors.
- `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` — reports the ignored snapshot path.
- `sha256sum environments/conda-linux-64-explicit.txt` — matches the hash recorded above.
- `python --version` — Python 3.14.8.
- `python scripts/capture_environment.py --help` — CLI available, destination documented as a NEW directory; does not capture or change the environment.
- The exact environment-intent check below — PASS: prefix removed, channels corrected, all 24 dependency entries preserved.
- A before/after SHA-256 comparison through `python -B` stdin — exactly the six listed task files changed, no files added, all unrelated files unchanged; private `.local/` content and active Conda metadata digests unchanged. An initial attempt to return every individual Conda-file hash exceeded the tool output limit; the subsequent aggregate-digest comparison succeeded and supplies the preservation evidence.

```sh
python -B -c 'from pathlib import Path; import yaml; data = yaml.safe_load(Path("environments/environment.yml").read_text()); assert "prefix" not in data; assert data["channels"] == ["conda-forge", "defaults"]; assert data["dependencies"] == ["pip", "python=3.14", "numba", "jupyterlab", "sympy", "pyyaml", "matplotlib", "pytest", "numpy", "tqdm", "pandas", "scipy", "scikit-learn", "h5py", "ipykernel", "meshio", "hypothesis", "rich", "ruff", "ipython", "pytest-cov", "mypy", "pyvista", "fenics-dolfinx"]; print("PASS: prefix removed, channels corrected, all 24 dependency entries preserved")'
```

### Limits and next step
- Local T000 acceptance is satisfied by the recorded inventory, independent entry-review evidence (Claude provenance confirmed by the owner), private completed capture, unchanged environment, project independence and approved T001 choices, together with the successful closure checks below. This is local baseline acceptance, not package or scientific certification.
- NOT RUN: new environment capture, dependency installation, clean reconstruction, FEniCSx numerical validation, package/core tests and remote CI. No T001 implementation or source code was created. No unrelated repositories were inspected.
- Next task: T001 is ready to start under its existing agreed scope and read set; implementation was not started by this closure. Hatchling availability must be resolved through an authorized installation/test plan during T001, without rewriting the native stack. No package, solver, neural, orchestration or CI scope was expanded.
- Owner completion acceptance: explicit local acceptance in the owner's 2026-10-21 request to close T000 using existing verification evidence and the earlier independent Claude review. No commit, push or publication authorization is implied.

### Closure verification (2026-10-21)
The following commands were actually executed during this closure turn, all with exit status 0. Context and whitespace checks were also rerun after the closure edits. Other results above remain previously recorded evidence.

| Exact command | Result |
|---|---|
| `python scripts/check_context.py` | PASS: 36 Markdown files, 113 local links, nine task cards; documentation structure and local links only |
| `git diff --check` | No whitespace errors |
| `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` | Reports the ignored snapshot path |
| `test -d .local/environment-snapshots/baseline-01` | Existing private snapshot directory confirmed |

Exact explicit-snapshot integrity command (exit 0; printed the expected SHA-256):

```sh
python -B -c 'from pathlib import Path; import hashlib; actual = hashlib.sha256(Path("environments/conda-linux-64-explicit.txt").read_bytes()).hexdigest(); assert actual == "4dd68daf1427055583ad365aad0dc163270d2c9806826f6010948c9977f79f2b"; print(actual)'
```

Closure edits are limited to this task card and `docs/STATUS.md`. Snapshot paths, explicit export, environment intent, source/scripts and agreed T001 scope are unchanged. Earlier FEniCSx successes remain owner-reported; the context checker and capture scripts do not establish numerical correctness.

### Closure reconfirmation (owner follow-up, 2026-10-21)
The owner repeated explicit approval to finish T000. The current task, status, command registry and environment guide were reread; the recorded facts and review provenance remain valid. T000 remains Completed (`Progress: Done` is the checker's supported spelling); T001 remains ready and unimplemented.

Commands actually rerun for this follow-up, each with exit status 0:
- `python scripts/check_context.py` — PASS: 36 Markdown files, 113 local links, nine task cards.
- `git diff --check` — no whitespace errors.
- `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` — snapshot path ignored.
- `test -d .local/environment-snapshots/baseline-01` — directory exists.
- `sha256sum environments/conda-linux-64-explicit.txt` — matches the previously recorded SHA-256.
- `python -B` via stdin, with an in-memory before/after SHA-256 comparison — all nine private snapshot files and the explicit package list are unchanged; the explicit list also matches the historical hash above. No raw snapshot contents were reported or overwritten. This verifies preservation during the follow-up, not clean environment reproduction.

No dependency/environment changes, new scientific runs, repeat Claude review, T001 implementation, commit or push occurred. Existing owner-reported FEniCSx evidence and verification limits remain unchanged.
