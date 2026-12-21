"""Manufactured solutions, conservation and cross-method verification."""

import numpy as np
import pytest

from scientific_solvers import fem as fe
from scientific_solvers import make_mesh
from scientific_solvers.mesh import Array


def quadratic(x: Array) -> Array:
    return np.asarray(np.sum(x * x, axis=-1))


def sine(x: Array) -> Array:
    return np.asarray(np.prod(np.sin(np.pi * x), axis=-1))


@pytest.mark.numerical
@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize(
    "method", ("cg", "sipg", "iipg", "nipg", "dpg", "hdg", "condensed")
)
def test_quadratic_patch(d: int, method: str) -> None:
    mesh = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    result = fe.poisson(
        mesh,
        -2 * d,
        degree=d + 1 if method == "condensed" else 2,
        method=method,
        dirichlet=quadratic,
    )
    assert result.field.l2_error(quadratic) < 2.0e-12
    assert result.field.l2_error(lambda x: 2 * x, "grad") < 5.0e-11
    if method == "dpg":
        assert (
            result.indicators is not None and np.linalg.norm(result.indicators) < 1e-10
        )
        assert result.trace is not None
        faces = mesh.faces
        vertices = mesh.cells[faces.left[:, None], faces.left_nodes]
        x = mesh.points[vertices].mean(axis=1)
        midpoints = result.trace.evaluate(np.full((1, d), 1 / d))
        np.testing.assert_allclose(
            midpoints[:, 0], 2 * np.sum(faces.normals * x, axis=1), atol=5.0e-11
        )
    if method == "hdg":
        assert result.trace is not None
        np.testing.assert_allclose(
            result.trace.coefficients, quadratic(result.trace.space.nodes), atol=1.0e-11
        )


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("degree", (1, 2))
def test_mixed_hybrid_flux_and_cell_balance(d: int, degree: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    k = fe.CellData(np.where(m.centers[:, 0] > 0.4, 10.0, 0.125))
    a = fe.mixed_darcy(m, 1.5, conductivity=k, degree=degree, dirichlet=quadratic)
    h = fe.mixed_darcy(
        m, 1.5, conductivity=k, degree=degree, dirichlet=quadratic, hybridize=True
    )
    assert a.flux and h.flux and h.trace
    np.testing.assert_allclose(a.field.coefficients, h.field.coefficients, atol=1.0e-11)
    np.testing.assert_allclose(a.flux.coefficients, h.flux.coefficients, atol=2.0e-10)
    assert h.system_size < a.system_size
    b, w = fe.quadrature(d, degree + 1)
    for result in (a, h):
        assert result.flux is not None
        div = result.flux.evaluate(b, "div")[..., 0]
        np.testing.assert_allclose(div @ w, 1.5, atol=2.0e-10)
        boundary = fe.boundary_load(result.flux.space, 1.0, trace="normal")
        np.testing.assert_allclose(
            boundary.assemble() @ result.flux.coefficients, 1.5, atol=1.0e-11
        )


@pytest.mark.numerical
@pytest.mark.parametrize(
    "method",
    (
        "cg",
        "cr",
        "sipg",
        "iipg",
        "nipg",
        "mixed",
        "hybrid",
        "dpg",
        "hdg",
        "condensed",
        "iga",
    ),
)
def test_sine_convergence(method: str) -> None:
    errors = []
    for n in (3, 6, 12):

        def forcing(x: Array) -> Array:
            return 2 * np.pi**2 * sine(x)

        if method == "iga":
            result = fe.iga_poisson(fe.NURBSPatch.box([(0.0, 1.0)] * 2, n), forcing)
            errors.append(result.field.l2_error(sine))
        else:
            m = make_mesh([(0.0, 1.0)] * 2, n)
            solution = fe.poisson(
                m, forcing, method=method, degree=3 if method == "condensed" else 1
            )
            errors.append(solution.field.l2_error(sine))
    rates = np.log2(np.array(errors[:-1]) / errors[1:])
    minimum = {
        "mixed": 0.84,
        "hybrid": 0.84,
        "condensed": 3.4,
        "iga": 2.5,
        "nipg": 1.1,
        "iipg": 1.1,
    }.get(method, 1.6)
    assert np.min(rates) > minimum, (method, errors, rates)


@pytest.mark.parametrize("d", (2, 3))
def test_vector_fields(d: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")

    def rotation(x: Array) -> Array:
        v = np.zeros_like(x)
        v[..., 0] = -x[..., 1]
        v[..., 1] = x[..., 0]
        return v

    def normal(x: Array) -> Array:
        return np.asarray(np.all(x > 1e-10, axis=-1), dtype=np.float64)

    def displacement(x: Array) -> Array:
        return np.asarray(x**2)

    a = fe.maxwell(m, rotation, tangent=rotation, degree=2)
    b = fe.grad_div(m, lambda x: x, normal=normal, degree=2)
    c = fe.linear_elasticity(m, np.full(d, -6.0), dirichlet=displacement, degree=2)
    assert a.field.l2_error(rotation) < 1.0e-11
    assert b.field.l2_error(lambda x: x) < 1.0e-11
    assert c.field.l2_error(displacement) < 1.0e-11
    if d == 2:
        for solution in (
            fe.maxwell(m, rotation, tangent=rotation, degree=2, condense=True),
            fe.grad_div(m, lambda x: x, normal=normal, degree=2, condense=True),
        ):
            direct = a if solution.method == "maxwell" else b
            assert solution.system_size < direct.system_size
            np.testing.assert_allclose(
                solution.field.coefficients, direct.field.coefficients, atol=1e-11
            )


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("p", (0, 1, 2))
def test_conservative_dg_transport(d: int, p: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")
    v = fe.Space(m, "L2", p, periodic=tuple(range(d)))
    state = np.random.default_rng(42).standard_normal(v.ndofs)
    for flux in ("upwind", "central"):
        a, g = fe.dg_advection(v, np.ones(d), flux=flux)
        np.testing.assert_allclose(a @ np.ones(v.ndofs), 0.0, atol=1.0e-13)
        np.testing.assert_allclose(a.T @ np.ones(v.ndofs), 0.0, atol=1.0e-13)
        assert not g.any()
        energy = state @ a @ state
        assert abs(energy) < 1.0e-12 if flux == "central" else energy > 0.0
    v = fe.Space(m, "L2", p)
    a, g = fe.dg_advection(v, np.arange(1, d + 1), inflow=2.0)
    np.testing.assert_allclose(a @ np.full(v.ndofs, 2.0), g, atol=1.0e-13)


def test_invalid_discretizations() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 2)
    with pytest.raises(ValueError, match="Conductivity"):
        fe.poisson(m, conductivity=-0.5)
    with pytest.raises(ValueError, match="positive"):
        fe.poisson(m, conductivity=lambda x: -x[..., 0])
    with pytest.raises(ValueError, match="penalty"):
        fe.poisson(m, method="sipg", penalty=0.0)
    with pytest.raises(ValueError, match="enrichment"):
        fe.poisson(m, method="dpg", enrichment=0)
    with pytest.raises(ValueError, match="interior"):
        fe.poisson(m, method="condensed", degree=2)
    with pytest.raises(ValueError, match="saddle"):
        fe.mixed_darcy(m, solver="cg")
    with pytest.raises(ValueError, match="method"):
        fe.poisson(m, method="unknown")
    with pytest.raises(ValueError, match="L2"):
        fe.dg_advection(fe.Space(m), [1.0, 2.0])
    with pytest.raises(ValueError, match="L2"):
        fe.dg_diffusion(fe.Space(m))


def test_data_defined_only_on_boundary() -> None:
    def boundary(x: Array) -> Array:
        assert np.all(np.any(np.isclose(x, 0.0) | np.isclose(x, 1.0), axis=-1))
        return np.asarray(np.exp(x[..., 0] + x[..., 1]))

    m = make_mesh([(0.0, 1.0)] * 2, 3, kind="unstructured")
    for method in ("cg", "cr", "sipg", "hdg", "dpg"):
        a = fe.poisson(
            m, dirichlet=boundary, degree=1 if method == "cr" else 2, method=method
        )
        assert np.isfinite(a.field.coefficients).all()
    full = fe.mixed_darcy(m, degree=2, dirichlet=boundary)
    hybrid = fe.mixed_darcy(m, degree=2, dirichlet=boundary, hybridize=True)
    assert full.flux and hybrid.flux and hybrid.trace
    np.testing.assert_allclose(
        full.field.coefficients, hybrid.field.coefficients, atol=2e-12
    )
    np.testing.assert_allclose(
        full.flux.coefficients, hybrid.flux.coefficients, atol=2e-11
    )
    fixed, values = fe.trace_projection(hybrid.trace.space, boundary, tags=(-1, 2))
    np.testing.assert_allclose(hybrid.trace.coefficients[fixed], values, atol=1e-14)
    with pytest.raises(ValueError, match="nonsymmetric"):
        fe.poisson(m, method="nipg", solver="minres")
    with pytest.raises(ValueError, match="enrichment"):
        fe.poisson(m, enrichment=3)


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("method", ("sipg", "iipg", "nipg"))
def test_dg_displacement_and_traction(d: int, tensor: bool, method: str) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="structured" if tensor else "unstructured")
    result = fe.linear_elasticity(
        m,
        np.full(d, -6.0),
        dirichlet=lambda x: x**2,
        degree=2,
        tensor=tensor,
        method=method,
    )
    assert result.field.l2_error(lambda x: x**2) < 1e-11
    v = result.field.space
    a, b = fe.dg_elasticity(v, scheme=method)
    assert np.all(b == 0.0)
    assert (np.abs(a - a.T).max() < 2e-12) == (method == "sipg")
    with pytest.raises(ValueError, match="bulk modulus"):
        fe.dg_elasticity(v, lam=-3.0)
    with pytest.raises(ValueError, match="continuous"):
        fe.linear_elasticity(m, np.ones(d), method=method, condense=True)


@pytest.mark.numerical
@pytest.mark.parametrize("tensor", (False, True))
@pytest.mark.parametrize("method", ("cg", "sipg", "iipg", "nipg"))
@pytest.mark.parametrize("degree", (1, 2, 4))
def test_nonzero_transmission_flux_at_a_material_jump(
    tensor: bool, method: str, degree: int
) -> None:
    """Across x=1/2, k jumps by 1000 and k du/dx remains continuous."""
    mesh = make_mesh(((0.0, 1.0),) * 2, (4, 3))
    contrast = 1_000.0
    k = fe.CellData(
        np.where(mesh.centers[:, 0] < 0.5, 1.0, contrast), on_simplices=tensor
    )

    def exact(x: Array) -> Array:
        s = x[..., 0] - 0.5
        w = s if degree == 1 else s + 0.4 * s**degree
        return np.asarray(0.125 + w / np.where(s < 0, 1.0, contrast))

    def source(x: Array) -> Array:
        if degree == 1:
            return np.zeros_like(x[..., 0])
        return np.asarray(
            -0.4 * degree * (degree - 1) * (x[..., 0] - 0.5) ** (degree - 2)
        )

    def derivative(x: Array) -> Array:
        s = x[..., 0] - 0.5
        normal = (
            np.ones_like(s) if degree == 1 else 1.0 + 0.4 * degree * s ** (degree - 1)
        )
        return np.stack(
            (normal / np.where(s < 0, 1.0, contrast), np.zeros_like(s)), axis=-1
        )

    data = fe.poisson(
        mesh,
        source,
        conductivity=k,
        dirichlet=exact,
        degree=degree,
        method=method,
        tensor=tensor,
    )
    assert data.field.l2_error(exact) < 1.0e-11
    assert data.field.l2_error(derivative, "grad") < 2.0e-10

    # Check both traces at every interface midpoint, including the side
    # where a small gradient error would be magnified by the conductivity.
    space = data.field.space
    faces = mesh.facets()
    vertices = mesh.points[mesh.cells[faces.left[:, None], faces.left_nodes]]
    interface = np.flatnonzero(np.all(vertices[..., 0] == 0.5, axis=1))
    assert len(interface) == 3
    for face in interface:
        midpoint = vertices[face].mean(axis=0)
        for simplex in (faces.left[face], faces.right[face]):
            assert simplex >= 0
            cell = int(
                space.cell_boxes[simplex]
                if isinstance(space, fe.TensorSpace)
                else simplex
            )
            coefficient = 1.0 if mesh.centers[simplex, 0] < 0.5 else contrast
            gradient = data.field.at(midpoint, cell=cell, operator="grad")
            assert abs(coefficient * gradient[0] - 1.0) < 1.0e-8
            assert abs(data.field.at(midpoint, cell=cell)[0] - 0.125) < 1.0e-10
