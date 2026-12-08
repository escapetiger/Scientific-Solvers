# Scientific-Solvers
A scientific computing toolbox integrating classical numerical PDE solvers, neural operators, and hybrid solving.

The `scientific_solvers` core has no mandatory runtime dependencies. An optional
FEniCSx adapter now solves and verifies a manufactured unit-square Poisson
problem with P1 triangles. Optional DeepONet, calibrated residual-based hybrid control and fixed-partition
Schwarz experiments are now implemented. These bounded pilots do not establish
a general PDE solver framework.

Development uses the existing `scientific-solvers` Conda environment with Python
3.14.8. Package metadata currently permits the 3.14 series only; other Python
versions have not been verified. Do not recreate or upgrade the native scientific
environment to run these checks.

```sh
conda activate scientific-solvers
ruff format --check .
ruff check .
python -m mypy
python -m pytest
python scripts/check_context.py
```

Tests use the source tree by default. The import smoke test launches a fresh
isolated interpreter without site packages and checks that optional scientific
frameworks are not imported. Ruff covers the package, tests, example and package
configuration; the existing standalone utilities are outside that scope.

With the existing DOLFINx 0.11.0, real-float64 PETSc and one MPI rank, run:

```sh
PYTHONPATH=src python examples/poisson.py
python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s
```

The example checks continuous-reference relative L2 errors on grids 8/16/32/64,
requiring decreasing errors and the last two rates in [1.7, 2.3] for expected
order 2. Default core tests exclude these backend-required tests; a missing
backend fails the dedicated numerical command. No multi-rank MPI/GPU support is claimed.

T003 adds reference-free candidate generation, offline continuous P1 assessment,
a labelled deterministic polynomial stub, and strict versioned run manifests.
For the two-producer demonstration, choose an unused output directory:

```sh
PYTHONPATH=src python examples/poisson_records.py --output-dir .local/t003/records-01
```

The run compares both candidates against an explicitly supplied offline
reference; successful execution and acceptable accuracy remain separate.
Existing output paths are refused. Manifest writes prevent overwrite but do not
guarantee crash-atomic publication. T003 is locally accepted. Later bounded neural/hybrid evidence is described below;
no multi-rank or remote CI capability is implied.

Hatchling builds the package; pytest, Ruff and mypy are the `dev` extra. The CPU
GitHub Actions workflow installs the package with that extra and tests the
installed wheel. Local checks passed on Python 3.14.8; remote CI has not run.
Build and isolated-install commands, effects and prerequisites are in the
[command registry](docs/COMMANDS.md). See the [context map](docs/README.md),
[current state](docs/STATUS.md) and [T001 evidence](docs/tasks/T001-engineering-skeleton.md).


## Bounded neural and hybrid research

The CPU-float64 DeepONet preserves independent PyTorch/FEniCSx boundaries and
explicit forcing preprocessing/checkpoint versions. Raw forcing is still the
default; conductivity scaling is opt-in and restored from checkpoint metadata.
The selected continuation misses the 5% development target (6.2319% mean on four
validation groups). It must not be advertised as a generalization certificate.

`PoissonSystem` lazily assembles the parameterized native FEM system and supplies
algebraic-residual/boundary evidence, bounded CG correction and full fallback.
`run_hybrid` accepts callbacks and a separately calibrated criterion; runtime
PASS is distinct from reference-error validation. `solve_schwarz` uses two fixed
overlapping strips of the same conforming FEM system. Classical heat/transport
partition extensions are tested; no trained transient neural model is provided.

With the retained private checkpoint and its JSON sidecar, run the example in a
new output directory. The supplied criterion contains the frozen policy settings
for this model and mesh. It contains no calibration observations.

```sh
PYTHONPATH=src python examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion examples/poisson_criterion.json --output .local/hybrid-NEW
```

The example reads no reference labels and writes explicit status/trace/cost data.
Calibration gives no universal error bound. The frozen seven-instance comparison
found reliable bounded hybrid outputs but higher cost than classical solving.
See [the research report](docs/reports/t005-t008-research.md),
[execution plan](docs/tasks/execution-plan.md) and [commands](docs/COMMANDS.md).
An explicit CUDA float64 neural inference adapter was verified on one RTX 3060
Laptop GPU, including transfers and detached CPU P1 export. Same-host serial Linux
x86_64 CPU reconstruction and replay passed. CUDA training, GPU FEM, other
platforms, multi-rank MPI and remote CI remain unverified. The December review
accepted the reproducible Poisson baseline with its missed development target
and withheld external delivery. See the [acceptance record](docs/reports/2026-12-08-acceptance.md).
