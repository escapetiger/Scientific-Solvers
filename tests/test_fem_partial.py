"""Quadrature data, transposes, local diagonals and matrix-free solves."""

import numpy as np
import pytest

from scientific_solvers import Mesh, Problem, make_mesh, solve
from scientific_solvers import fem as fe
from scientific_solvers.mesh import Array


def check_action(partial: fe.PartialForm, full: fe.ElementMatrix) -> None:
    rng = np.random.default_rng(42)
    n, m = partial.shape
    x = rng.normal(size=(m, 2))
    y = rng.normal(size=(n, 3))
    mat = full.assemble()
    operator = partial.as_operator()
    np.testing.assert_allclose(operator @ x, mat @ x, atol=2.0e-11, rtol=2.0e-12)
    np.testing.assert_allclose(operator.T @ y, mat.T @ y, atol=2.0e-11, rtol=2.0e-12)
    np.testing.assert_allclose(
        partial.apply(x[:, 0]), mat @ x[:, 0], atol=2.0e-11, rtol=2.0e-12
    )
    if partial.trial is partial.test:
        np.testing.assert_allclose(
            partial.diagonal(), mat.diagonal(), atol=2.0e-11, rtol=2.0e-12
        )
    assert not partial.data.flags.writeable
    assert not partial.points.flags.writeable


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("basis", (fe.Space, fe.TensorSpace))
@pytest.mark.parametrize("degree", (1, 3))
def test_scalar_actions(
    d: int, basis: type[fe.Space] | type[fe.TensorSpace], degree: int
) -> None:
    m = make_mesh(
        [(-1.0, 1.0 + i * 0.3) for i in range(d)],
        2,
        kind="structured" if basis == fe.TensorSpace else "unstructured",
    )
    h = basis(m, "H1", degree)
    lower = basis(m, "L2", 1)

    def density(x: Array) -> Array:
        return np.asarray(1.0 + np.sum(x**2, axis=-1))

    def matrix(x: Array) -> Array:
        return density(x)[..., None, None] * (np.arange(d * d).reshape(d, d) + 1)

    check_action(fe.PartialForm(h, coefficient=density), fe.mass(h, density))
    check_action(fe.PartialForm(h, lower, degree=9), fe.bilinear(h, lower, degree=9))
    check_action(
        fe.PartialForm(h, trial_op="grad", test_op="grad", coefficient=matrix),
        fe.diffusion(h, matrix),
    )
    velocity = np.arange(1, d + 1)
    check_action(
        fe.PartialForm(h, trial_op="grad", coefficient=velocity),
        fe.convection(h, velocity),
    )


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("basis", (fe.Space, fe.TensorSpace))
def test_vector_actions(d: int, basis: type[fe.Space] | type[fe.TensorSpace]) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2)
    u = basis(m, "H1", 2, components=d)
    nd = basis(m, "ND", 2)
    rt = basis(m, "RT", 2)
    p = basis(m, "L2", 1)
    check_action(fe.PartialForm(nd, test_op="curl", trial_op="curl"), fe.curl_curl(nd))
    check_action(fe.PartialForm(rt, test_op="div", trial_op="div"), fe.div_div(rt))
    check_action(
        fe.PartialForm(rt, p, trial_op="div"), fe.bilinear(rt, p, trial_op="div")
    )
    check_action(
        fe.PartialForm(u, trial_op="symgrad", test_op="symgrad"),
        fe.bilinear(u, trial_op="symgrad", test_op="symgrad"),
    )


def test_split_coefficients_and_periodic_diagonal() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 2)
    h = fe.TensorSpace(m, "H1", 3)
    material = fe.CellData(np.arange(1.0, len(m.cells) + 1), on_simplices=True)
    check_action(
        fe.PartialForm(h, trial_op="grad", test_op="grad", coefficient=material),
        fe.diffusion(h, material),
    )
    one = Mesh(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        [[0, 1, 3], [0, 3, 2]],
        kind="structured",
    )
    for basis in (fe.Space, fe.TensorSpace):
        v = basis(one, "H1", 2, periodic=(0, 1))
        check_action(fe.PartialForm(v), fe.mass(v))


def test_partial_memory_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    m = make_mesh([(0.0, 1.0)] * 3, 2)
    h = fe.TensorSpace(m, "H1", 4)
    form = fe.PartialForm(h, trial_op="grad", test_op="grad")
    assert form.data.size == len(h.dofs) * h.local_size
    with pytest.raises(ValueError):
        form.apply(np.zeros(h.ndofs - 1))
    with pytest.raises(ValueError):
        fe.PartialForm(h, fe.Space(m))
    with pytest.raises(ValueError):
        fe.PartialForm(h, trial_op="div")
    with pytest.raises(ValueError):
        fe.PartialForm(h, coefficient=np.ones((2, 2)))
    with pytest.raises(ValueError):
        fe.PartialForm(h, fe.TensorSpace(m, "L2")).diagonal()

    # Tensor action must not call dense basis tabulation or matrix assembly.
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("dense assembly or evaluation")

    monkeypatch.setattr(fe.TensorSpace, "tabulate", forbidden)
    monkeypatch.setattr(fe.ElementMatrix, "assemble", forbidden)
    np.testing.assert_allclose(form.apply(np.ones(h.ndofs)), 0.0, atol=1.0e-12)


@pytest.mark.parametrize(
    "pde,method",
    [
        ("poisson_1d", "h1"),
        ("poisson_2d", "h1"),
        ("poisson_3d", "q_h1"),
        ("darcy", "q_h1"),
        ("darcy", "h1"),
        ("maxwell_2d", "nd"),
        ("maxwell_3d", "q_nd"),
        ("grad_div_3d", "rt"),
        ("grad_div_2d", "q_rt"),
        ("elasticity_2d", "h1"),
        ("elasticity_3d", "q_h1"),
    ],
)
def test_matrix_free_studies(
    pde: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = Problem(pde)
    m = make_mesh(p.bounds, 2 if len(p.bounds) == 3 else 3)
    degree = 1 if len(p.bounds) == 3 else 2
    exact = solve(p, m, method=method, degree=degree)

    def forbid(*args: object, **kwargs: object) -> None:
        pytest.fail("assembled dense element blocks during a partial solve")

    monkeypatch.setattr(fe.ElementMatrix, "__init__", forbid)
    computed = solve(p, m, method=method, degree=degree, assembly="partial")
    assert computed.diagnostics["assembly"] == "partial"
    assert computed.diagnostics["solver"] == "cg"
    assert computed.native and exact.native
    np.testing.assert_allclose(
        computed.native.coefficients,
        exact.native.coefficients,
        rtol=1.0e-7,
        atol=1.0e-9,
    )
    assert float(computed.diagnostics["residual"]) < 1.0e-9


def test_partial_boundary_lifting_and_rejections() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 3, kind="unstructured")

    def linear(x: Array) -> Array:
        return np.asarray(2.0 + x[..., 0] + 0.5 * x[..., 1])

    solution = fe.poisson(
        m, 0.0, dirichlet=linear, assembly="partial", degree=2, solver="gmres"
    )
    assert solution.field.l2_error(linear) < 1.0e-8
    for name in ("sipg", "mixed", "condensed"):
        with pytest.raises(ValueError, match="assembly"):
            fe.poisson(m, method=name, assembly="partial")
    with pytest.raises(ValueError, match="Krylov"):
        fe.maxwell(m, [1.0, 1.0], solver="direct", assembly="partial")
    for pde, method in [
        ("poisson_2d", "sipg"),
        ("darcy", "noem"),
        ("heat_2d", "h1"),
        ("maxwell_2d", "condensed"),
    ]:
        with pytest.raises(ValueError):
            solve(Problem(pde), m, method=method, assembly="partial")
