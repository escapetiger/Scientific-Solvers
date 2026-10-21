# T001: Establish the minimal installable and testable package

- Progress: Done
- Completion: Locally complete; owner accepted the recorded implementation and local verification evidence on 2026-10-21. Remote CI remains NOT RUN.
- Requirement IDs: R01, R12
- Entry: T000 inventory and owner-approved package/tool choices

## Goal and read set
Provide a small reproducible engineering skeleton, not a PDE framework. Read [engineering](../context/engineering-baseline.md), [coding](../development/coding-standards.md), [environment](../development/environment.md), [commands](../COMMANDS.md) and T000's recorded evidence.

## Scope
Inspect before creating `pyproject.toml`, `src/<confirmed_import_name>/__init__.py`, import tests and one CPU CI workflow. Reuse existing valid configuration. No numerical/neural/orchestration directories merely to match an architecture diagram. No project license selection or PyPI publication.

## Steps
1. Use a src layout and standard package metadata. Propose the Python support range consistent with actual tests; distinguish working Python 3.14 from all-version compatibility. Keep the import package name stable once confirmed.
2. Configure Ruff and pytest. Select one static checker using T000's decision; avoid competing toolchains. Do not install extra tools silently. Record exact commands only after they work.
3. The initial runtime dependency set is minimal. NumPy may be the baseline; add SciPy only when used. Keep DOLFINx, MPI/PETSc, torch, JAX and plotting out of mandatory core imports and install requirements. Do not imply `pip install [fenicsx]` provisions the native stack.
4. Add a fresh-subprocess import test. Assert core import does not import optional framework modules. Test a core-only environment or CI job; an environment already containing all dependencies is not sufficient evidence of minimal installation.
5. Register testing categories before use. Ordinary core tests exclude optional numerical/FEM work; dedicated integration commands later require their backend and cannot silently skip everything.
6. Create a minimal GitHub Actions job with read-only repository permissions unless a justified action needs more. Check current official action references at implementation time; do not invent version pins or run secrets-bearing jobs on untrusted code. Record local verification separately from an actual remote workflow run.
7. Produce a reviewed human-maintained environment intent file from the local capture without private prefixes or credentials. Do not reinstall the owner environment merely to test clean installation; use an authorized isolated test environment/CI.
8. Update README and command registry; include the context checker in CI. Do not pretend the examples/tests of future tasks exist.

## Acceptance
An authorized clean core install/import works; local formatting/lint/test checks run; optional imports remain absent; source and metadata agree; documentation links pass. CI configuration is reviewed, and remote success is required before reporting a CI-passed gate. If remote execution is not authorized, report that subcheck as NOT RUN rather than complete.

## Stop
An install plan would rewrite the working native stack; package identity unresolved; existing project configuration contradicts assumptions; unavailable tool installation lacks permission. No hidden `--no-deps` workaround for missing third-party dependencies.

## Evidence and handoff

### Scope and inventory (2026-10-21)
- Base revision / branch: `8bec5e9` (`Initial commit`), `main`. Entry had 39 incoming files marked intent-to-add plus two untracked environment files; no staged content changes. Existing user work was preserved; no staging, commit or push was performed.
- Read the shared instructions, context map, status, command registry, coding/environment/engineering guides, this card, accepted ADR-0001/0002, T000 evidence and collaboration workflow before implementation. T000 is locally accepted; its owner-approved package/tool choices are used unchanged.
- Active interpreter: existing `scientific-solvers` Conda Python 3.14.8 with matching `CONDA_PREFIX`. Available tools: pytest 9.1.1, Ruff 0.17.1, mypy 2.4.0 and pip 26.2.1. Hatchling was absent from that environment; pip's temporary PEP 517 isolation supplied it without installing it into Conda.
- New files: `pyproject.toml`, `src/scientific_solvers/__init__.py`, `tests/test_import.py`, `.github/workflows/ci.yml`.
- Updated files: `README.md`, `docs/COMMANDS.md`, `docs/STATUS.md` and this card. AGENTS already routes commands to the registry and needed no duplicate command list. Environment intent/export files, T000, accepted ADRs, existing scripts and all unrelated documentation were preserved.

### Implementation and review
- Hatchling builds distribution `scientific-solvers`, import package `scientific_solvers`; version `0.1.0.dev0` comes from `__init__.py` via Hatchling's version reader. There are no mandatory runtime dependencies; the `dev` extra contains only pytest, Ruff and mypy. No license or package-publication decision was made.
- Python metadata is conservatively `>=3.14,<3.15`; only Python 3.14.8 was actually tested. No broader platform/Python compatibility is claimed.
- Pytest uses `src/` by default, registers `core`, `integration` and `numerical`, and excludes the latter two by default. The single core test finds the selected package root, then launches `python -I -S` from a temporary working directory with only that root added to the standard-library search path. It asserts import/version availability and absence of NumPy, SciPy, FEM/MPI/PETSc, neural and plotting modules. Overriding `pythonpath` to the private wheel target reuses the same test against the installed artifact.
- Ruff formatting/lint applies to the new package/tests and package TOML; existing standalone scripts are deliberately outside this change. Strict mypy checks `src/` and `tests/`. No numerical, neural, orchestration or speculative contract modules were created.
- One CPU workflow installs the package and dev extra on Python 3.14.8, checks formatting/lint/types, tests the installed package (`-o pythonpath=` removes the source override), and runs the context checker. It has `contents: read`, disabled credential persistence, a ten-minute timeout, push/pull-request events and no secret-dependent steps or uploads.
- Official action documentation inspected at implementation time: [checkout](https://github.com/actions/checkout) and [setup-python](https://github.com/actions/setup-python) both show `@v7`; those actual references are used. [Hatchling configuration](https://hatch.pypa.io/latest/config/build/) was also consulted. Workflow YAML and the job/security settings were reviewed locally; this is not an executed GitHub Actions run.
- Step 7's environment intent was already reviewed in T000. It was reused without modification. No native dependency transaction, environment recreation, uv, optional scientific dependency installation or snapshot overwrite occurred.

### Exact commands and local results
All commands below ran from the repository root and exited 0. Source checks used the existing Conda tools. Pip build/install commands below write only temporary build environments, caches and new private `.local/t001/` artifacts; there is no editable or global installation and no `--no-deps` workaround.

| Command | Actual result |
|---|---|
| `ruff format src tests` | Two files already formatted |
| `ruff check --fix src tests` | Fixed one import-order issue before validation; zero remaining |
| `ruff format --check .` | Two files already formatted |
| `ruff check .` | All checks passed |
| `python -m mypy` | Success: no issues found in two source files |
| `python -m pytest` | One test passed on Python 3.14.8 |
| `python -m pip wheel --wheel-dir .local/t001/wheels .` | Initial isolated Hatchling build succeeded |
| `python -m pip install --no-index --no-compile --target .local/t001/core .local/t001/wheels/scientific_solvers-0.1.0.dev0-py3-none-any.whl` | Initial private core installation succeeded |
| `python -m pytest -o pythonpath=.local/t001/core` | One installed-wheel test passed |
| `python -m pip wheel --wheel-dir .local/t001/final-wheels .` | Rebuilt after the README update; wheel succeeded |
| `python -m pip install --no-index --no-compile --target .local/t001/core-final .local/t001/final-wheels/scientific_solvers-0.1.0.dev0-py3-none-any.whl` | Final private core installation succeeded with normal dependency checking |
| `python -m pytest -o pythonpath=.local/t001/core-final` | One installed-wheel test passed; child interpreter has no site packages |
| `python scripts/check_context.py` | PASS: 36 Markdown files, 119 local links, nine task cards; documentation structure only |
| `git diff --check` | No whitespace errors |
| `git check-ignore .local/environment-snapshots/baseline-01/capture-report.json` | Existing private snapshot path remains ignored |
| `sha256sum environments/conda-linux-64-explicit.txt` | Unchanged: `4dd68daf1427055583ad365aad0dc163270d2c9806826f6010948c9977f79f2b` |

The `test ! -e .local/t001` and `test ! -e .local/t001/core-final` guards also returned 0 before creating new verification outputs. Private artifacts: `.local/t001/wheels/`, `.local/t001/core/`, `.local/t001/final-wheels/`, `.local/t001/core-final/`. Final wheel: `scientific_solvers-0.1.0.dev0-py3-none-any.whl`, SHA-256 `704392c1c871c2b2f90ffc7ce1e557e316b0ef6bea8e60c93843043633884e57`.

Installed core-only metadata/import verification (exit 0; printed PASS and only three dev-extra requirements):

```sh
python -I -S - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import sys

root = Path('.local/t001/core-final').resolve()
sys.path.insert(0, str(root))
import scientific_solvers

package = metadata.distribution('scientific-solvers')
assert Path(scientific_solvers.__file__).resolve().is_relative_to(root)
assert package.version == scientific_solvers.__version__ == '0.1.0.dev0'
assert package.metadata['Requires-Python'] == '<3.15,>=3.14'
requirements = package.requires or []
assert len(requirements) == 3
assert all('extra == \'dev\'' in item for item in requirements)
print('PASS: isolated wheel import, version and metadata agree; no mandatory dependencies')
print('Requires-Dist:', requirements)
PY
```

Workflow parsing/review command (exit 0; printed PASS):

```sh
python -B - <<'PY'
from pathlib import Path
import yaml

workflow = yaml.load(Path('.github/workflows/ci.yml').read_text(), Loader=yaml.BaseLoader)
assert set(workflow['on']) == {'push', 'pull_request'}
assert workflow['permissions'] == {'contents': 'read'}
assert list(workflow['jobs']) == ['core']
job = workflow['jobs']['core']
assert job['runs-on'] == 'ubuntu-latest'
steps = job['steps']
assert steps[0]['uses'] == 'actions/checkout@v7'
assert steps[0]['with']['persist-credentials'] == 'false'
assert steps[1]['uses'] == 'actions/setup-python@v7'
assert steps[1]['with']['python-version'] == '3.14.8'
assert any(step.get('run') == 'python scripts/check_context.py' for step in steps)
assert any(step.get('run') == 'python -m pytest -o pythonpath=' for step in steps)
print('PASS: YAML parsed; one CPU job, read-only permissions, no persisted credentials, context checker and installed-package test configured')
PY
```

Preservation verification: `python -B` via stdin calculated SHA-256 hashes before/after the work. Exactly the four existing files listed above changed and the four implementation files were added (ordinary ignored tool caches excluded). Every other pre-existing file, all contents of `.local/environment-snapshots/baseline-01/`, and active Conda metadata are unchanged. No raw snapshot contents were published.

### Acceptance and next step
- Local acceptance evidence: dependency-checked isolated core installation/import, fresh-process optional-import absence, source/metadata agreement, Ruff, mypy, pytest, context links and local workflow review all passed. Existing environment/snapshots are preserved.
- Remote CI: NOT RUN; no commit/push or remote execution was authorized. Local completion does not satisfy or claim a remote CI-passed gate.
- NOT RUN: PDE/numerical integration, multi-rank MPI, GPU, neural training, other Python/platforms, scientific-environment reconstruction, package publication. Earlier FEniCSx successes remain owner-reported T000 evidence.
- Next task: T002 is ready to start under its existing read set and scope, after owner assignment; no T002 implementation was performed here. Commit/push and a real remote CI run require separate authorization; record that run before claiming CI passed.
- Owner completion acceptance: explicitly granted in the owner's 2026-10-21 request to finalize local acceptance using the recorded implementation and test evidence. `Done` denotes locally accepted completion; remote CI remains NOT RUN.

### Local acceptance verification (2026-10-21)
This acceptance changes only this card and `docs/STATUS.md`. It relies on the previously recorded isolated Hatchling build, dependency-checked private wheel installation, source/metadata agreement, optional-import absence, Ruff, strict mypy and workflow review. Those build/lint/type/review checks were not rerun or reclassified as remote CI during this acceptance turn.

Checks actually executed for local acceptance (all exit 0):

| Exact command | Result |
|---|---|
| `python -m pytest` | One source import smoke test passed on Python 3.14.8 |
| `python -m pytest -o pythonpath=.local/t001/core-final` | One existing installed-wheel smoke test passed; fresh child interpreter excludes site packages and optional framework imports |
| `python scripts/check_context.py` | PASS: 36 Markdown files, 119 local links, nine task cards |
| `git diff --check` | No whitespace errors |

A `python -B` stdin inspection compared before/after SHA-256 hashes: only this card and `docs/STATUS.md` changed; all other project files, existing private `.local/` artifacts (including environment snapshots and installed-wheel evidence), and active Conda metadata were preserved. No packages were installed or updated, no environment changes or snapshot overwrites occurred, and no commit/push was performed.

Limits remain explicit: remote GitHub Actions NOT RUN; no remote CI-passed gate, numerical/FEniCSx adapter validation, scientific-environment reconstruction, GPU/MPI/neural capability, other-platform support or publication is established by this local acceptance. Earlier FEniCSx successes remain owner-reported evidence, not new script-executed scientific checks.
