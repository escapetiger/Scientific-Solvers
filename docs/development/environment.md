# Environment and change control

Use the existing `scientific-solvers` Conda environment. Python 3.14.8 and DOLFINx 0.11.0 are the verified development baseline. See [ADR-0002](../architecture/decisions/ADR-0002-repository-and-environment.md) for the approved scope. Inspect versions and actual imports before making compatibility claims.

## Evidence and declarations

- [environment.yml](../../environments/environment.yml) records development intent. The [explicit Linux list](../../environments/conda-linux-64-explicit.txt) records platform-specific native artifacts. Neither captures all pip and host requirements.
- See the [isolated reconstruction](reconstruction.md) for the CPU supplement, observed host dependencies and replay limits.
- Before an authorized change, use the [capture utility](../COMMANDS.md) with a new ignored destination. Preserve existing snapshots. Exports can contain private paths and credentials. Never publish raw files or replay pip exports over the native stack.

## Change policy
- Use the current environment for approved checks. Inspect installed packages and project metadata before adding tools.
- Propose and inspect the solver transaction before any install/update. Do not upgrade HDF5, BLAS, VTK, MPI, PETSc or CUDA incidentally to add an unrelated tool.
- Prefer conda-forge with strict priority for future controlled scientific-environment recipes; the current log also lists defaults. Channel cleanup or a clean single-channel reconstruction is a separate tested task, not a silent change to this environment.
- Keep one MPI implementation for an integration path. Do not add GPU-aware MPI/NCCL/runtime packages merely because an installation message advertised them.
- Do not force-install third-party binary dependencies with pip `--no-deps`. For the local project's editable install, disabling dependency resolution is permissible only after its actual runtime/build dependencies are verified; document the reason and check the resulting installation.
- Add one neural backend at a time with actual driver/hardware checks. Installed CPU/FEM capabilities do not establish GPU or PyTorch/JAX compatibility.
