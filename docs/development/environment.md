# Environment baseline and change control

## Current working baseline
Continue using `scientific-solvers` (Conda). T000 inspected the active interpreter on 2026-10-21: Python 3.14.8, with its prefix matching `CONDA_PREFIX`; installed DOLFINx distribution metadata reports 0.11.0. The owner reports imports, mesh/space creation and a single-process Poisson solve passed; these numerical checks were not rerun for T000. See [STATUS](../STATUS.md) for evidence limits and [ADR-0002](../architecture/decisions/ADR-0002-repository-and-environment.md) for scope.

Do not reinstall or downgrade this working environment as a bootstrap step. Python 3.14.8 is the owner-approved development baseline, not a tested general support range. No uv workflow, inherited external-project environment, hard-coded home directory, CUDA version or neural framework compatibility is implied.

Available tools observed by T000: pytest 9.1.1, Ruff 0.17.1, mypy 2.4.0, pip 26.2.1, Conda 26.5.3, Codex CLI 0.163.0 and Claude Code 2.1.306. The earlier Codex entry review observed Claude Code 2.1.304; the later version is a fresh observation, not an upgrade performed by this task. Hatchling is owner-approved for T001 but is not installed as a Python distribution. No tools were installed or upgraded.

## Capture before changing
Run the shipped capture utility through [COMMANDS](../COMMANDS.md). It verifies that the active interpreter matches the Conda environment, then collects history/full exports, exact Conda records and pip metadata into a new private directory. It installs nothing and sends no network requests. Raw outputs can contain local paths, private package URLs or credentials; review them locally before sharing or committing.

Conda history export is a portable **intent** starting point, not a complete lock. A Conda explicit export records platform-specific Conda artifacts, not all pip packages, system/GPU drivers or hardware. Record pip-origin packages separately and do not replay an entire `pip freeze` over Conda-managed NumPy/PETSc/MPI. [Official references](../references/sources.md) document the export mechanisms.

The existing private `.local/environment-snapshots/baseline-01` capture reports `COMPLETE` (2026-10-21); all seven recorded exports returned zero and their files exist. `.local/` is ignored. This task reused that evidence without creating another snapshot or publishing raw contents. Capture proves metadata collection, not import/ABI/numerical compatibility.

T000 reviewed the existing `environments/environment.yml`, removed its machine-specific prefix, and declared `conda-forge` before `defaults`, matching the documented channel sources and giving the observed scientific package source priority in the intent file. Its existing dependency list and Python 3.14 intent are preserved. This is a human-maintained development intent file, not a minimal core dependency list or tested reconstruction recipe; no Conda configuration or active environment channels were changed. The existing `environments/conda-linux-64-explicit.txt` is preserved byte-for-byte as historical platform-specific evidence, not a newly certified lock. T001 should inspect and reuse these files rather than overwrite them. Do not commit machine prefixes or credentials.

## Change policy
- Use the current environment for approved checks. Inspect installed packages and project metadata before adding tools.
- Propose and inspect the solver transaction before any install/update. Do not upgrade HDF5, BLAS, VTK, MPI, PETSc or CUDA incidentally to add an unrelated tool.
- Prefer conda-forge with strict priority for future controlled scientific-environment recipes; the current log also lists defaults. Channel cleanup or a clean single-channel reconstruction is a separate tested task, not a silent change to this environment.
- Keep one MPI implementation for an integration path. Do not add GPU-aware MPI/NCCL/runtime packages merely because an installation message advertised them.
- Do not force-install third-party binary dependencies with pip `--no-deps`. For the local project's editable install, disabling dependency resolution is permissible only after its actual runtime/build dependencies are verified; document the reason and check the resulting installation.
- Add one neural backend at a time with actual driver/hardware checks. Installed CPU/FEM capabilities do not establish GPU or PyTorch/JAX compatibility.

## Compatibility and quality claims
The current developer interpreter is not automatically the minimum supported package version. A build string containing `py312` is not by itself proof of incompatibility with the working interpreter. Check package metadata and actual imports/solves rather than enforcing identical text labels.

The stronger shipped Poisson utility uses a continuous exact field, explicit quadrature, PETSc convergence checks and a refinement study. It is supplied for local execution, not claimed as already run. Multi-rank MPI, general meshes, transient solves and GPU integrations each require their own tests.

## Isolated reconstruction evidence

The owner-authorized T008 CPU reconstruction is documented in
[the plan and results](reconstruction.md). The original environment declaration
and explicit Conda snapshot remain unchanged. Use the separately reviewed
[CPU pip supplement](../../environments/reconstruction-cpu-pip.txt) only in a new
prefix after the explicit native snapshot; it is not an instruction to alter the
working environment. Installed-wheel core/native/CPU neural/hybrid replay passes.
CUDA environment reconstruction, other platforms and release rights are separate.
