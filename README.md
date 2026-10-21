# Scientific-Solvers
A scientific computing toolbox integrating classical numerical PDE solvers, neural operators, and hybrid solving.

The `scientific_solvers` core has no mandatory runtime dependencies. An optional
FEniCSx adapter now solves and verifies a manufactured unit-square Poisson
problem with P1 triangles. Neural operators and hybrid execution remain future
work; this pilot does not establish a general PDE solver framework.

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
guarantee crash-atomic publication. Numerical defaults and results await T003
owner review; no neural, policy, MPI/GPU or remote CI capability is implied.

Hatchling builds the package; pytest, Ruff and mypy are the `dev` extra. The CPU
GitHub Actions workflow installs the package with that extra and tests the
installed wheel. Local checks passed on Python 3.14.8; remote CI has not run.
Build and isolated-install commands, effects and prerequisites are in the
[command registry](docs/COMMANDS.md). See the [context map](docs/README.md),
[current state](docs/STATUS.md) and [T001 evidence](docs/tasks/T001-engineering-skeleton.md).
