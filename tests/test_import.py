"""Verify the core import in a fresh interpreter without site packages."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.core


def run_without_site_packages(code: str, tmp_path: Path) -> str:
    spec = importlib.util.find_spec("scientific_solvers")
    assert spec is not None and spec.origin is not None
    package_root = Path(spec.origin).resolve().parents[1]
    setup = "import sys\nsys.path.insert(0, sys.argv[1])\n"
    return subprocess.run(
        [sys.executable, "-I", "-S", "-c", setup + code, str(package_root)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout


def test_core_import_in_fresh_subprocess(tmp_path: Path) -> None:
    code = """
import json
import scientific_solvers
import scientific_solvers.poisson
import scientific_solvers.fenicsx
import scientific_solvers.contracts
import scientific_solvers.p1
import scientific_solvers.stub
import scientific_solvers.assessment
import scientific_solvers.manifest
import scientific_solvers.deeponet
import scientific_solvers.hybrid
import scientific_solvers.poisson_runtime
import scientific_solvers.schwarz
import scientific_solvers.transient_partition

optional = {
    "numpy", "scipy", "dolfinx", "basix", "ufl", "ffcx", "mpi4py", "petsc4py",
    "torch", "jax", "jaxlib", "deepxde", "matplotlib", "pyvista",
}
loaded = sorted(optional.intersection(name.split(".")[0] for name in sys.modules))
print(json.dumps({
    "name": scientific_solvers.__name__,
    "version": scientific_solvers.__version__,
    "optional_imports": loaded,
}))
"""
    payload = json.loads(run_without_site_packages(code, tmp_path))
    assert payload["name"] == "scientific_solvers"
    assert payload["version"]
    assert payload["optional_imports"] == []


def test_missing_fem_backend_is_explicit_and_core_still_works(tmp_path: Path) -> None:
    code = """
from scientific_solvers.fenicsx import generate_poisson
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import PoissonProblem
from scientific_solvers.stub import generate_polynomial_stub

try:
    generate_poisson(PoissonProblem(4))
except ModuleNotFoundError as exc:
    print(exc.name)
else:
    raise AssertionError("Missing FEM backend silently returned a result")
field, report = generate_polynomial_stub(4, *canonical_grid(4))
print(report["status"], len(field.values))
"""
    output = run_without_site_packages(code, tmp_path)
    assert output.splitlines() == ["dolfinx", "SUCCESS 25"]
