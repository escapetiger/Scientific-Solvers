"""Reproducible manufactured-solution checks with native finite element quadrature."""

from collections.abc import Callable
from math import pi
from typing import NamedTuple

import numpy as np

from scientific_solvers import Problem, fem, formulations_for, make_mesh, solve
from scientific_solvers.mesh import Array


class Measurement(NamedTuple):
    error: float
    unknowns: int
    residual: float | None = None


def check(
    name: str,
    degree: int,
    minimum: float,
    series: Callable[[int], Measurement],
    levels: tuple[int, ...] = (4, 8, 16),
) -> None:
    rows = [series(n) for n in levels]
    errors = np.asarray([r.error for r in rows])
    rates = np.log2(errors[:-1] / errors[1:])
    residual = max((r.residual or 0.0) for r in rows)
    print(
        f"{name:25} {degree:2d} {rows[-1].unknowns:6d} "
        + " ".join(f"{e:10.4e}" for e in errors)
        + "  "
        + " ".join(f"{r:5.2f}" for r in rates)
        + (f"  {residual:9.2e}" if rows[0].residual is not None else "          —"),
        flush=True,
    )
    if not (
        np.all(rates > minimum)
        and residual < 5e-9
        and np.all(errors > 0.0)
        and max(r.unknowns for r in rows) < 100000
    ):
        raise AssertionError(
            f"Convergence, residual or resource check failed for {name}."
        )


def sine(x: Array) -> Array:
    return np.asarray(np.prod(np.sin(x * np.pi), axis=-1))


def pressure(n: int, method: str, p: int, flux: bool = False) -> Measurement:
    problem = Problem("poisson_2d", parameters={"source": 2 * pi**2})
    result = solve(problem, make_mesh(problem.bounds, n), method=method, degree=p)
    assert result.native
    if flux:

        def exact(x: Array) -> Array:
            return np.asarray(-pi * np.cos(pi * x) * np.sin(pi * x[..., ::-1]))

        assert result.native.flux
        error = result.native.flux.l2_error(exact, degree=12)
    else:
        field = result.finite_element()
        error = (
            field.l2_error(sine, order=8)
            if isinstance(field, fem.NURBSField)
            else field.l2_error(sine, degree=12)
        )
    return Measurement(
        error,
        int(result.diagnostics["retained_dofs"]),
        float(result.diagnostics["residual"]),
    )


def vector(n: int, name: str, tensor: bool) -> Measurement:
    mesh = make_mesh([(0.0, 1.0)] * 2, n)

    def exact(x: Array) -> Array:
        if name == "elasticity" or name == "DG elasticity":
            return np.stack((sine(x), sine(x * np.array([2.0, 1.0]))), axis=-1)
        return np.asarray(np.sin(pi * (x[..., ::-1] if name == "Maxwell" else x)))

    def source(x: Array) -> Array:
        u = exact(x)
        if name == "elasticity" or name == "DG elasticity":
            z = pi * x
            cx = np.cos(z[..., 0])
            c2x = np.cos(2 * z[..., 0])
            cy = np.cos(z[..., 1])
            return np.asarray(
                pi**2
                * np.stack(
                    (4 * u[..., 0] - 4 * c2x * cy, 7 * u[..., 1] - 2 * cx * cy), axis=-1
                )
            )
        return np.asarray((pi**2 + 1) * u)

    if name == "Maxwell":
        r = fem.maxwell(mesh, source, degree=2, tensor=tensor)
    elif name == "grad-div":
        r = fem.grad_div(mesh, source, degree=2, tensor=tensor)
    else:
        r = fem.linear_elasticity(
            mesh,
            source,
            degree=2,
            tensor=tensor,
            method="cg" if name == "elasticity" else "sipg",
        )
    return Measurement(r.field.l2_error(exact, degree=12), r.system_size, r.residual)


def transient(n: int, name: str, method: str) -> Measurement:
    p = Problem(name, end=0.25, profile="sine")
    mesh = make_mesh(p.bounds, n)
    r = solve(
        p,
        mesh,
        method=method,
        degree=2,
        frames=5,
        dt=0.25 / n**2 if name != "advection" else None,
    )
    if name == "advection":

        def advected(x: Array) -> Array:
            return np.asarray(np.sin(2 * pi * (x[..., 0] - 0.25)))

        error = r.finite_element().l2_error(advected)
        if abs(r.integral("u") - r.integral("u", 0)) > 1.0e-11:
            raise AssertionError("Mass drift in periodic transport.")
    else:
        # Measure displacement for the wave equation, temperature for heat.
        w = r.finite_element()
        assert isinstance(w, fem.Field) and isinstance(w.space, fem.Space)
        v = fem.Space(mesh, w.space.family, 2)
        u = fem.Field(v, w.coefficients[:: len(r.fields)])
        scale = (
            np.cos(np.sqrt(2.0) * pi * p.end)
            if name == "wave_2d"
            else np.exp(-0.2 * pi * pi * p.end)
        )
        error = u.l2_error(lambda x: scale * sine(x))
    return Measurement(error, int(r.diagnostics["retained_dofs"]))


def main() -> None:
    print(
        "Problem and method         p   free     L2 (n)    L2 (2n)    L2 (4n)    rate1 rate2   residual"
    )
    for method in formulations_for("poisson_2d"):
        p = {"cr": 1, "condensed": 3}.get(method, 2)
        floor = {
            "mixed": 1.7,
            "hybrid": 1.7,
            "q_mixed": 1.7,
            "cr": 1.6,
            "nipg": 1.3,
            "iipg": 1.3,
            "condensed": 3.4,
            "iga": 2.5,
            "dpg": 2.3,
        }.get(method, 2.4)
        check("Poisson " + method, p, floor, lambda n: pressure(n, method, p))
        if method in ("mixed", "hybrid", "q_mixed"):
            check("Flux " + method, p, 1.7, lambda n: pressure(n, method, p, flux=True))
    for name in ("Maxwell", "grad-div", "elasticity", "DG elasticity"):
        for tensor in (False, True):
            check(
                name + (" boxes" if tensor else " triangles"),
                2,
                1.65 if name in ("Maxwell", "grad-div") else 2.4,
                lambda n: vector(n, name, tensor),
            )
    for name in ("heat_2d", "wave_2d", "advection"):
        methods = (
            ("cg", "dg", "central", "supg") if name == "advection" else ("cg", "dg")
        )
        for method in methods:
            check(
                name + " " + method,
                2,
                1.5 if name == "advection" else 2.15,
                lambda n: transient(n, name, method),
                levels=(12, 24, 48) if name == "advection" else (4, 8, 16),
            )


if __name__ == "__main__":
    main()
