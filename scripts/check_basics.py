"""Measure orders on analytic Basics models or run full multiphysics applications.

Each pass uses generated fields, no labels or trained models. Each line is
an independent JSON record. Use --transport for oblique translations,
--degrees for all fixed-mesh studies or --applications for full-duration
nonlinear benchmark examples.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scientific_solvers import (
    BASIC_EQUATIONS,
    MESHES,
    PDEBENCH_EQUATIONS,
    Problem,
    Solution,
    compare_analytic,
    formulations_for,
    make_mesh,
    methods_for,
    observed_order,
    solve,
)
from scientific_solvers.discretizations import (
    degree_minimum,
    requires_grid,
    uses_balance_law,
)
from scientific_solvers.studies import Record, run_study


def print_record(**values: object) -> None:
    print(json.dumps(values, allow_nan=False), flush=True)


def check_size(result: Solution) -> None:
    if int(result.diagnostics["spatial_dofs"]) > 100_000:
        raise ValueError("Exceeded the verification budget.")
    assert result.native and np.all(np.isfinite(result.native.coefficients))


def convergence(family: str, kind: str, method: str, degree: int) -> None:
    """Measure final-time scalar L² on successively finer meshes."""
    problem = Problem(family)
    previous = None
    integrator = "radau" if problem.model in ("heat", "wave") else None
    samples = []
    first = 0.0
    d = problem.equation.dimension
    resolutions = ((4, 8, 16, 32), (4, 8, 16), (2, 3, 4))[d - 1]
    for n in resolutions:
        m = make_mesh(problem.bounds, n, kind=kind, seed=5)
        s = solve(
            problem, m, method=method, degree=degree, integrator=integrator, frames=3
        )
        check_size(s)
        measurement = compare_analytic(s)
        assert measurement
        error = measurement["u"]["l2"]
        norm = measurement["u"]["reference_l2"]
        assert error is not None and norm is not None
        if not previous:
            order = None
            first = error
        else:
            order = observed_order(
                previous[0], m.diameter, previous[1], error, scale=norm
            )
        previous = (m.diameter, error)
        drift = (
            abs(s.integral("u") - s.integral("u", frame=0))
            if problem.model == "advection"
            else None
        )
        if drift is not None and drift > 1e-10:
            raise ValueError(
                f"Conservation drift for {family} {method} degree {degree}."
            )
        samples.append(
            dict(
                intervals=n,
                cells=len(m.cells),
                h=m.diameter,
                error=error,
                order=order,
                mass_drift=drift,
                steps=s.diagnostics["steps"],
                dofs=s.diagnostics["spatial_dofs"],
            )
        )
    print_record(
        family=family,
        method=method,
        mesh=kind,
        degree=degree,
        field="u",
        samples=samples,
    )
    assert error is not None
    if error >= first and error > 1.0e-11 and d == 1:
        raise ValueError(
            f"No error reduction for {family} {kind} {method} degree {degree}."
        )
    # Centered transport can lose an order. Velocities in the wave
    # problem have a separate convergence rate. Record these without
    # imposing an unsupported general p+1 threshold.
    if (
        d == 1
        and kind == "structured"
        and (
            problem.model == "burgers"
            or (problem.model == "advection" and method in ("dg", "supg"))
        )
    ):
        if order is None or order < degree + 0.65:
            raise ValueError(f"Unexpected rate for {family} {method} degree {degree}.")


def degree_study(family: str, kind: str, folder: Path) -> None:
    """Compare final errors and spatial costs on one fixed mesh, including vectors."""
    problem = Problem(family)
    d = problem.equation.dimension
    methods = [m for m in methods_for(family) if m in ("cg", "dg", "nd", "rt")]
    if kind == "structured":
        methods += [
            m for m in formulations_for(family) if m in ("q_h1", "q_dg", "q_nd", "q_rt")
        ]
    degrees = list(range(1, (6, 4, 3)[d - 1] + 1))
    setup: Record = {
        "problem": {"family": family},
        "mesh": {"kind": kind, "resolution": (6, 4, 2)[d - 1], "seed": 5},
        "convergence": {"degrees": degrees},
        "frames": 3 if problem.end else 1,
        **({"method": methods[0]} if len(methods) == 1 else {"methods": methods}),
    }
    if problem.model in ("heat", "wave"):
        setup["fem"] = {k: {"integrator": "radau"} for k in methods}
    result = run_study(setup, folder / f"{family}-{kind}.zip")
    assert result["status"] == "success", result.get("failures")
    assert len(result["results"]) == len(degrees) * len(methods)
    for k in methods:
        rows = [r for r in result["results"] if r["method"] == k]
        dofs = [r["diagnostics"]["spatial_dofs"] for r in rows]
        assert [r["diagnostics"]["degree"] for r in rows] == degrees
        assert all(r["h"] == rows[0]["h"] and not r["orders"] for r in rows)
        assert all(a < b for a, b in zip(dofs, dofs[1:])) and dofs[-1] <= 100_000
        errors = [
            {c: r["analytic"][c]["l2"] for c in problem.equation.fields} for r in rows
        ]
        total = [float(np.linalg.norm(list(e.values()))) for e in errors]
        print_record(
            family=family,
            method=k,
            mesh=kind,
            degrees=degrees,
            dofs=dofs,
            components=errors,
            l2=total,
        )
        if total[-1] >= total[0] and total[-1] > 1.0e-11:
            raise ValueError(f"No reduction in combined error for {family} {kind} {k}.")


def applications(folder: Path) -> None:
    """CG and DG through the default duration, with native archive verification."""
    path = folder / "field.npz"
    for degree in (2, 3):
        for kind in MESHES:
            for name in PDEBENCH_EQUATIONS:
                if not uses_balance_law(name):
                    continue
                p = Problem(name)
                m = make_mesh(
                    p.bounds, (24, 6, 3)[p.equation.dimension - 1], kind=kind, seed=2
                )
                for method in ("cg", "dg"):
                    start = perf_counter()
                    s = solve(p, m, method=method, degree=degree, frames=5)
                    check_size(s)
                    assert s.native and s.times[-1] == p.end
                    s.save(path)
                    restored = Solution.load(path)
                    assert restored.native
                    np.testing.assert_array_equal(restored.values, s.values)
                    np.testing.assert_array_equal(
                        restored.native.coefficients, s.native.coefficients
                    )
                    balance = s.diagnostics.get("balance_drift")
                    if balance is not None and float(balance) > 1.0e-8:
                        raise ValueError(
                            f"Conservation drift in {name} {method} degree {degree}."
                        )
                    print_record(
                        family=name,
                        mesh=kind,
                        method=method,
                        degree=degree,
                        duration=p.end,
                        seconds=perf_counter() - start,
                        steps=s.diagnostics["steps"],
                        dofs=s.diagnostics["spatial_dofs"],
                        balance_drift=balance,
                        minimum=float(s.native.coefficients.min()),
                        maximum=float(s.native.coefficients.max()),
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--transport",
        action="store_true",
        help="Measure mass conservation and oblique transport in two and three dimensions.",
    )
    which.add_argument(
        "--degrees",
        action="store_true",
        help="Measure errors at increasing degrees on every default Basics problem.",
    )
    which.add_argument(
        "--applications",
        action="store_true",
        help="Run 72 full-duration degree-two and degree-three balance law cases.",
    )
    args = parser.parse_args()
    if args.transport:
        for d in (2, 3):
            family = f"advection_{d}d"
            for kind in MESHES:
                for method in formulations_for(family):
                    if requires_grid(method) and kind == "unstructured":
                        continue
                    lowest = degree_minimum(family, method)
                    highest = 3 if d == 3 and method.startswith("q_") else 4
                    for degree in range(lowest, highest + 1):
                        convergence(family, kind, method, degree)
    elif args.degrees:
        with TemporaryDirectory() as folder:
            for family in BASIC_EQUATIONS:
                for kind in MESHES:
                    degree_study(family, kind, Path(folder))
    elif args.applications:
        with TemporaryDirectory() as folder:
            applications(Path(folder))
    else:
        for model in ("advection", "poisson", "heat", "wave", "burgers"):
            methods = (
                ("cg", "dg", "supg", "central")
                if model == "advection"
                else ("cg", "dg")
            )
            for kind in MESHES:
                for method in methods:
                    for degree in range(1, 7):
                        convergence(model + "_1d", kind, method, degree)


if __name__ == "__main__":
    main()
