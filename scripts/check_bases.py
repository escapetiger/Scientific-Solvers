"""Cross-check local polynomial spaces against an optional Basix installation."""

from importlib import import_module

import numpy as np

from scientific_solvers import fem, make_mesh
from scientific_solvers.mesh import Array


def flatten(x: Array) -> Array:
    """Rows index sites and components, columns index basis functions."""
    return np.moveaxis(x, 1, -1).reshape(-1, x.shape[1])


def compare_basis(d: int, box: bool, family: str, p: int) -> tuple[int, float, float]:
    """Fit one basis change, then test values and physical derivatives at other sites."""
    ref = import_module("basix")
    name = (
        ("interval", "quadrilateral", "hexahedron")
        if box
        else ("interval", "triangle", "tetrahedron")
    )[d - 1]
    cell = getattr(ref.CellType, name)
    ref_family = {"ND": "N1E", "RT": "RT", "CR": "CR"}.get(family, "P")
    variant = (
        ref.LagrangeVariant.unset if family == "CR" else ref.LagrangeVariant.equispaced
    )
    reference = ref.create_element(
        getattr(ref.ElementFamily, ref_family),
        cell,
        p,
        variant,
        discontinuous=family == "L2",
    )
    m = make_mesh(
        [(-0.2, 1.3 + 0.1 * j) for j in range(d)],
        2,
        kind="structured" if box else "unstructured",
        seed=52,
    )
    v = (fem.TensorSpace if box else fem.Space)(m, family, p)
    if reference.dim != v.local_size:
        raise AssertionError(f"Local dimensions disagree for {family} {name} {p}")
    index = 1
    corners = m.points[m.cells[index]]
    J = (
        np.diag(v.lengths[index])
        if isinstance(v, fem.TensorSpace)
        else (corners[1:] - corners[0]).T
    )
    inv = np.linalg.inv(J)
    piola = {"ND": inv, "RT": J.T / np.linalg.det(J)}.get(family, np.eye(1))
    fit, _ = ref.make_quadrature(cell, 2 * p + 2)
    random = np.random.default_rng(77)
    other = (
        random.random((71, d))
        if box
        else random.dirichlet(np.ones(d + 1), size=71)[:, 1:]
    )

    def points(x: Array) -> Array:
        return x if box else np.column_stack((1 - x.sum(1), x))

    # The DOFs and their ordering differ. A single invertible change of
    # coordinates must reproduce the whole span at independent test points.
    A = flatten(reference.tabulate(0, fit)[0] @ piola)
    B = flatten(v.tabulate(points(fit), cells=[index])[0])
    change, _, rank, _ = np.linalg.lstsq(A, B, rcond=None)
    if rank != v.local_size or np.linalg.matrix_rank(change) != v.local_size:
        raise AssertionError(f"Rank loss for {family} {name} {p}")
    tab = reference.tabulate(1, other) @ piola
    value = flatten(tab[0]) @ change
    grad = flatten(np.moveaxis(tab[1:], 0, -1) @ inv) @ change

    def error(expected: Array, operator: str) -> float:
        observed = flatten(v.tabulate(points(other), operator, cells=[index])[0])
        return float(
            np.linalg.norm(expected - observed) / max(np.linalg.norm(observed), 1.0)
        )

    return v.local_size, error(value, "value"), error(grad, "grad")


def main() -> None:
    ref = import_module("basix")
    print(f"Basix {ref.__version__}")
    values = []
    for box in (False, True):
        for d in (1, 2, 3):
            for family in ("H1", "L2", "CR", "ND", "RT"):
                if family == "CR" and box or d == 1 and family not in ("H1", "L2"):
                    continue
                for p in range(int(family != "L2"), 2 if family == "CR" else 5):
                    n, v, g = compare_basis(d, box, family, p)
                    print(
                        d,
                        "tensor" if box else "simplex",
                        family,
                        p,
                        n,
                        f"{v:.4g}",
                        f"{g:.4g}",
                    )
                    values.append((v, g))
    peak = np.max(values, axis=0)
    print(f"{len(values)} spans checked. Peak relative defects {peak}.")
    if not np.all(peak < 1e-10):
        raise AssertionError("An independent basis check failed.")


if __name__ == "__main__":
    main()
