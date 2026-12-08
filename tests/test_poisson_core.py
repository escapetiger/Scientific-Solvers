"""Input and refinement-gate tests with no scientific backend imports."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scientific_solvers.fenicsx import solve_poisson
from scientific_solvers.poisson import MESHES, PoissonProblem, refinement_rates

pytestmark = pytest.mark.core


@pytest.mark.parametrize("n", [True, 1, 257, 2.5, float("nan")])
def test_invalid_mesh(n: int) -> None:
    with pytest.raises(ValueError, match="cells_per_axis"):
        PoissonProblem(n)


@pytest.mark.parametrize("limit", [False, 0, -1, 1.5])
def test_invalid_iteration_limit_before_backend_import(limit: int) -> None:
    with pytest.raises(ValueError, match="max_iterations"):
        solve_poisson(PoissonProblem(), max_iterations=limit)


def test_missing_backend_is_an_error_in_core_only_process(tmp_path: Path) -> None:
    spec = importlib.util.find_spec("scientific_solvers")
    assert spec is not None and spec.origin is not None
    root = Path(spec.origin).resolve().parents[1]
    # A wheel lives beside optional backends in site-packages. Expose only the
    # package under test, so -S genuinely excludes those backends in either layout.
    isolated_root = tmp_path / "package-only"
    shutil.copytree(root / "scientific_solvers", isolated_root / "scientific_solvers")
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from scientific_solvers.fenicsx import solve_poisson
from scientific_solvers.poisson import PoissonProblem
try:
    solve_poisson(PoissonProblem())
except ModuleNotFoundError as exc:
    assert exc.name == 'dolfinx', exc
else:
    raise AssertionError('Missing backend did not raise an error')
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(isolated_root)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_second_order_gate() -> None:
    assert refinement_rates(MESHES, (1 / 64, 1 / 256, 1 / 1024, 1 / 4096)) == (
        2.0,
        2.0,
        2.0,
    )


@pytest.mark.parametrize(
    "errors",
    [(1.0, 0.5, 0.25, 0.125), (1.0, 1.0, 1.0, 1.0)],
)
def test_failed_refinement_gate(errors: tuple[float, ...]) -> None:
    with pytest.raises(RuntimeError):
        refinement_rates(MESHES, errors)


@pytest.mark.parametrize(
    "errors",
    [(1.0, 0.1), (1.0, 0.1, float("nan"), 0.001), (1.0, 0.1, 0.01, 0.0)],
)
def test_invalid_refinement_errors(errors: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        refinement_rates(MESHES, errors)


def test_invalid_refinement_meshes() -> None:
    with pytest.raises(ValueError, match="increasing"):
        refinement_rates((8, 16, 16, 64), (1.0, 0.25, 0.0625, 0.015625))
