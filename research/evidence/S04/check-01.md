# S04 · Local runtime and absence checks

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `c7c8c25e66d440fb5bfe41bc3cb5b313e88564af6040b4d580dfad8731af12d3`.

```sh
set -eo pipefail
uname -sm
nproc
free -h | head -2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -I -B - <<'PY'
import importlib.metadata as md
import json, platform, sys
from pathlib import Path
import dolfinx, numpy
from mpi4py import MPI
from petsc4py import PETSc

def libraries():
    return sorted({Path(line.split()[-1]).name for line in Path('/proc/self/maps').read_text().splitlines()
                   if any(x in line for x in ('libcudart.so', 'libpetsc.so', 'libmpi.so', 'libhdf5.so'))})

print(platform.python_version(), platform.libc_ver(), dolfinx.__version__, numpy.__version__)
print(MPI.get_vendor(), MPI.COMM_WORLD.size, PETSc.Sys.getVersion(), numpy.dtype(PETSc.ScalarType))
print('Before torch', libraries())
records = [json.loads(p.read_bytes()) for p in (Path(sys.prefix) / 'conda-meta').glob('*.json')]
print('native count',len(records),'missing licence', [r['name'] for r in records if not r.get('license')])
for r in sorted(records, key=lambda x:x['name']):
    if r['name'] in {'python','numpy','fenics-dolfinx','fenics-libdolfinx','fenics-ufl','fenics-ffcx','fenics-basix','openmpi','mpi4py','petsc','petsc4py','hdf5','libptscotch','scipy','pytest','mypy','ruff'}:
        print(r['name'],r['version'],r.get('license'))
import torch
print('After torch',libraries())
print('Torch build', torch.__version__, torch.version.cuda, torch.cuda.is_available())
for name in ['torch','triton','hatchling']:
    try:
        m=md.metadata(name)
        print(name,m['Version'],(m.get('License-Expression') or m.get('License') or 'undeclared'))
    except md.PackageNotFoundError:
        print(name, 'not installed')
PY
python -m pytest -q -p no:cacheprovider
PYTHONPATH=src python examples/poisson.py | python -c "import json,sys; print(str(json.load(sys.stdin))[-320:])"
ruff format --check .
ruff check .
python -m mypy
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
```

All commands through the whitespace check returned 0. The final global validation returned 2 because the changed import test was an input to S03. Its previous credit was withdrawn. S04 depends on S01 only. Reopen S03 and repeat its checks before any downstream scientific task.

- C1 · Compared the source selections and example with the registry. Core passed 137 tests with 39 deselected in 3.60 s. Two child processes isolated the core and the missing FEM backend. The backend call raised ModuleNotFoundError for dolfinx and the explicit stub subsequently returned SUCCESS with 25 values. Poisson example rates were 1.974492, 1.993493 and 1.998363. Formatting, lint, typing and the document check passed. The clean installation and client replay procedures are NOT RUN.
- C2 · Observations match the [runtime checklist](../../../docs/development/runtime-checklist.md). One rank, real PETSc float64, 425 native records with one missing licence field. The CPU numerical stack mapped libcudart.so.13.3.29 before torch loaded. The current GPU-enabled package differs from the earlier CPU replay. Hardware is local only. No raw export, environment change or transfer.
