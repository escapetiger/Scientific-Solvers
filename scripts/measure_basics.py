"""Short CPU comparisons for this checkout or the 0.4.0.dev0 snapshot.

Report the first call and median of subsequent calls. Inputs and assembly
are included in each solve. Mesh construction and all I/O are excluded.
The advection integrators differ between releases. Timing one implementation
against the other does not imply they have identical errors.
"""

import argparse
import json
from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np

from scientific_solvers import (
    ALL_EQUATIONS,
    FEM_METHODS,
    Problem,
    __version__,
    make_mesh,
    solve,
)
from scientific_solvers.comparison import compare_analytic


def measure[T](label: str, action: Callable[[], T], repeats: int) -> T:
    samples = []
    for _ in range(repeats + 1):
        start = perf_counter()
        result = action()
        samples.append((perf_counter() - start) * 1000)
    print(
        json.dumps(
            dict(
                version=__version__,
                operation=label,
                first_ms=samples[0],
                median_ms=median(samples[1:]),
                repeat_ms=samples[1:],
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    return result


def check(
    family: str, n: int, method: str, degree: int, frames: int, repeats: int
) -> None:
    baseline = "cg" not in FEM_METHODS
    if (
        family not in ALL_EQUATIONS
        or baseline
        and degree > 1
        and family.endswith("_cfd")
    ):
        return
    name = f"{family}/{method}{degree}/{n}"
    problem = Problem(
        family, end=0.012 if family.endswith("_cfd") or family == "ns_incom" else None
    )
    mesh = make_mesh(problem.bounds, n, kind="structured")
    variant = {"cg": "h1", "dg": "sipg"}[method] if baseline and degree > 1 else method
    order = None if baseline and degree == 1 else degree
    sol = measure(
        name + "/solve",
        lambda: solve(problem, mesh, method=variant, degree=order, frames=frames),
        repeats,
    )
    if (
        not np.all(np.isfinite(sol.values))
        or int(sol.diagnostics["spatial_dofs"]) > 100_000
    ):
        raise ValueError(f"Invalid or oversized result for {name}.")
    if degree > 1:
        field = sol.native
        assert field is not None
        cells = np.arange(len(mesh.cells))
        indices = range(len(sol.times))
        values = measure(
            name + "/vertices",
            lambda: field.vertices(mesh, mesh, cells, indices),
            repeats,
        )
        np.testing.assert_allclose(sol.values, values, rtol=1.0e-10, atol=1.0e-12)
        measure(name + "/probe", lambda: field.probe_samples(mesh, 0), repeats)
        measure(name + "/view", sol.visualization, repeats)
        if not family.endswith("_cfd"):
            errors = measure(name + "/error", lambda: compare_analytic(sol), repeats)
            assert errors and all(
                np.isfinite(float(entry["l2"] or 0)) for entry in errors.values()
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, choices=range(1, 20), default=5)
    options = parser.parse_args()
    for case in (
        ("advection", 128, "cg", 1, 21),
        ("advection", 128, "dg", 1, 21),
        ("poisson_2d", 16, "cg", 3, 1),
        ("poisson_2d", 16, "dg", 3, 1),
        ("heat_2d", 14, "cg", 3, 21),
        ("wave_2d", 14, "dg", 3, 21),
        ("burgers", 96, "dg", 1, 11),
        ("2d_cfd", 10, "dg", 1, 3),
        ("ns_incom", 10, "cg", 1, 3),
        ("advection_2d", 10, "dg", 3, 11),
        ("advection_3d", 3, "cg", 3, 5),
        ("2d_cfd", 8, "dg", 3, 3),
        ("3d_cfd", 3, "dg", 3, 3),
    ):
        check(*case, options.repeats)


if __name__ == "__main__":
    main()
