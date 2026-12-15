# Installation and runtime checks

S04 · Local inventory on 14 December 2026. Target hardware and permissions for the client remain open under [A5](../project/decision-log.md). These observations cover the development host.

## Use the existing environment

Activate `scientific-solvers` in a Conda-enabled shell and work from the project root. For source checks the pytest configuration adds `src`. Examples require the source path shown below. No installation is needed for either path. Follow the [command registry](../COMMANDS.md) for all runs.

```sh
conda activate scientific-solvers
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
PYTHONPATH=src python examples/poisson.py
```

The core requires Python 3.14 and the standard library. The [isolated import tests](../../tests/test_import.py) disable site packages in a child interpreter. Calling the FEM generator there must identify the missing DOLFINx dependency. The independent polynomial stub must still return its 25 nodal values when called separately. A numerical job needs the real backends.

## Install into an authorized fresh target

1. Confirm Python 3.14, platform and wheel identity. In a separate target with a reviewed project wheel, use `python -m pip install "$wheel"` where `wheel` is the absolute local wheel path. The core wheel declares no required third-party runtime dependency. A source build needs Hatchling 1.27 or later. This development prefix lacks Hatchling.
2. For the numerical workflows, provision the separately reviewed native dependencies and selected neural backend in the target. For a Linux CPU replay follow the [reconstruction procedure](reconstruction.md) using the [native list](../../environments/conda-linux-64-explicit.txt) and [CPU supplement](../../environments/reconstruction-cpu-pip.txt). The [environment declaration](../../environments/environment.yml) alone omits PyTorch and host libraries.
3. In the target with pytest and a matching test tree, use `python -m pytest -o pythonpath=` to exercise the installed package. Follow with the numerical selection and retain all failures and skips. These installation and installed-wheel steps are NOT RUN in S04. Do not apply a target recipe over the working prefix.

## Measured local inventory

Linux x86_64 under WSL, glibc 2.43, 16 logical processors and about 15 GiB RAM visible. The driver reports a GeForce RTX 3060 Laptop GPU with 6144 MiB and driver 617.42. Local PyTorch reports CUDA 13.2 support and an available device. These observations establish no dedicated capacity or client support.

| Component | Version | Licence field in installed metadata |
|---|---|---|
| Python | 3.14.8 | Python-2.0 |
| DOLFINx, libdolfinx, FFCx | 0.11.0 | LGPL-3.0-or-later |
| UFL | 2026.1.0 | LGPL-3.0-or-later |
| Basix | 0.11.0 | MIT |
| PETSc and petsc4py | 3.25.6 | BSD-2-Clause |
| Open MPI and mpi4py | 5.0.11 and 4.1.2 | BSD-3-Clause |
| HDF5, NumPy, SciPy | 1.14.6, 2.5.4, 1.18.1 | BSD-3-Clause |
| PyTorch | 2.14.1+cu132 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| Triton | 3.8.0 | MIT |
| pytest, Ruff, mypy | 9.1.1, 0.17.1, 2.4.0 | MIT |
| libptscotch | 7.0.11 | Missing from installed metadata |

The native stack reported one MPI rank and real float64 PETSc scalars. Before PyTorch import the process already mapped `libcudart.so.13.3.29`, `libhdf5.so.310.5.1`, `libmpi.so.40.40.8` and `libpetsc.so.3.25.6`. PyTorch also mapped `libcudart.so.13`. Check the actual target loader and driver, even on a CPU replay. CUDA-free hosts, other operating systems, multi-rank MPI, client replay and a fresh GPU reconstruction remain unverified.

One of 425 native package records lacks a licence field. The [earlier review](../reports/2026-12-08-acceptance.md) describes the libptscotch parent recipe. Inventory the actual artifacts and notices again for delivery. The earlier CPU wheel inventory cannot cover the installed CUDA build.
