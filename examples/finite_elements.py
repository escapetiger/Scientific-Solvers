"""Run independent finite element examples on CPU without any external data."""

import numpy as np

from scientific_solvers import Mesh, Problem, fem, make_mesh, solve
from scientific_solvers.comparison import MatchedFields, compare_analytic
from scientific_solvers.mesh import Array


def robin(mesh: Mesh) -> None:
    """A polynomial patch test for Dirichlet, Neumann and Robin data.

    The exact solution u = x² + y solves -Δu = -2 on the unit square.
    Impose u on the left, its outward derivative on bottom and top,
    and ∂ₙu + 3u = 5 + 3y on the right.
    """
    v = fem.Space(mesh, "H1", degree=2)
    a = fem.diffusion(v).assemble() + fem.boundary_mass(v, 3.0, tags=(1,)).assemble()
    b = fem.load(v, -2.0).assemble()
    b += fem.boundary_load(v, -1.0, tags=(-2,)).assemble()
    b += fem.boundary_load(v, 1.0, tags=(2,)).assemble()
    b += fem.boundary_load(v, lambda x: 5 + 3 * x[..., 1], tags=(1,)).assemble()
    fixed = fem.essential(v, lambda x: x[..., 1], tags=(-1,))
    answer = fem.solve_linear(a, b, essential=fixed)
    u = fem.Field(v, answer.x)
    error = u.l2_error(lambda x: x[..., 0] ** 2 + x[..., 1])
    print(f"Mixed boundary data     L2 error {error:.3e}")
    if error > 1.0e-10:
        raise ArithmeticError("Mixed boundary patch test failed.")


def conservation(mesh: Mesh) -> None:
    """Compare a saddle-point solve to its hybridized reconstruction."""
    mixed = fem.mixed_darcy(mesh, 1.0, degree=2)
    hybrid = fem.mixed_darcy(mesh, 1.0, degree=2, hybridize=True)
    if hybrid.flux is None or hybrid.trace is None:
        raise ArithmeticError("Incomplete hybrid reconstruction.")
    np.testing.assert_allclose(
        mixed.field.coefficients, hybrid.field.coefficients, atol=1e-10
    )
    outward = fem.boundary_load(hybrid.flux.space, 1.0, trace="normal")
    flux = outward.assemble() @ hybrid.flux.coefficients
    print(
        f"Mixed and hybrid       {mixed.system_size} and {hybrid.system_size} global unknowns"
    )
    print(f"Net outward flux       {flux:.12f}")
    np.testing.assert_allclose(flux, mesh.volumes.sum(), atol=1.0e-10)


def adaptive() -> None:
    """Watch local residuals and the independently known error decrease."""
    mesh = make_mesh([(0.0, 1.0)] * 2, 2)

    def exact(x: Array) -> Array:
        return np.prod(np.sin(x * np.pi), axis=-1)

    for method in ("cg", "dpg"):
        sequence = fem.adaptive_poisson(
            mesh, lambda x: 2 * np.pi**2 * exact(x), cycles=3, method=method
        )
        for step in sequence:
            if step.indicators is None:
                raise ArithmeticError("Missing error indicators.")
            indicator = np.linalg.norm(step.indicators)
            error = step.field.l2_error(exact)
            print(
                f"{method.upper():3} {len(step.indicators):3} cells          indicator {indicator:.4f}    L2 error {error:.6f}"
            )


def curved_patch() -> None:
    """Two radii and a rational quadratic arc describe a quarter annulus."""
    patch = (
        fem.NURBSPatch(
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
            (1, 2),
            [[[r, 0.0], [r, r], [0.0, r]] for r in (1.0, 2.0)],
            [[1.0, np.sqrt(0.5), 1.0]] * 2,
        )
        .refine(0, [0.25, 0.5, 0.75])
        .refine(1, [0.25, 0.5, 0.75])
    )
    # The harmonic coordinate x also interpolates its boundary trace.
    u = fem.iga_poisson(patch, 0.0, dirichlet=lambda x: x[..., 0])
    area = fem.NURBSField(patch, np.ones(patch.ndofs)).integral()[0]
    print(
        f"Quarter annulus        area {area:.12f}    u(1,1) {u.field.at([1.0, 1.0])[0]:.10f}"
    )
    np.testing.assert_allclose(area, 0.75 * np.pi, atol=1.0e-10)
    np.testing.assert_allclose(u.field.at([1.0, 1.0]), [1.0], atol=1.0e-10)


def compare_methods(mesh: Mesh) -> None:
    """Solve the same query and separate pairwise distances from errors."""
    p = Problem("poisson_2d")
    results = [
        solve(p, mesh, method="cg", assembly="partial", degree=3),
        solve(p, mesh, method="dg", degree=2),
        solve(p, mesh, method="mixed", degree=2),
        solve(p, mesh, method="dpg", degree=2),
    ]
    matched = MatchedFields(results)
    _, gaps = matched.metrics("u")
    baseline = matched.names[0]
    for key, result in zip(matched.names, results, strict=True):
        obs = compare_analytic(result)
        if obs is None:
            raise ArithmeticError("Expected the sine solution.")
        print(
            f"{key:7} L2 gap from {baseline} {gaps[key][baseline]:.4e}"
            f"    L2 error {obs['u']['l2']:.4e}"
        )


def main() -> None:
    mesh = make_mesh([(0.0, 1.0)] * 2, 6, kind="unstructured", seed=3)
    robin(mesh)
    conservation(mesh)
    adaptive()
    curved_patch()
    compare_methods(mesh)


if __name__ == "__main__":
    main()
