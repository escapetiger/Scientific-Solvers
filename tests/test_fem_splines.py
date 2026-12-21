"""Rational geometry, knot insertion and isogeometric integration tests."""

import numpy as np
import pytest

from scientific_solvers import fem as fe
from scientific_solvers import make_mesh
from scientific_solvers.mesh import Array


def annulus() -> fe.NURBSPatch:
    control = np.array([[[r, 0], [r, r], [0, r]] for r in (1, 2)])
    return fe.NURBSPatch(
        [[0, 0, 1, 1], [0, 0, 0, 1, 1, 1]],
        (1, 2),
        control,
        [[1.0, np.sqrt(0.5), 1.0]] * 2,
    )


def test_quarter_annulus() -> None:
    patch = annulus()
    uv = np.random.default_rng(42).random((100, 2))
    t = patch.tabulate(uv)
    np.testing.assert_allclose(
        np.linalg.norm(t.points, axis=-1), 1 + uv[:, 0], atol=2.0e-15
    )
    np.testing.assert_allclose(t.values.sum(1), 1, atol=2.0e-15)
    np.testing.assert_allclose(t.gradients.sum(1), 0, atol=2.0e-14)
    np.testing.assert_allclose(patch.coordinates(t.points), uv, atol=1.0e-13)
    refined = patch.refine(0, [0.4]).refine(1, [0.25, 0.25, 0.5])
    assert refined.ndofs > patch.ndofs
    np.testing.assert_allclose(refined.tabulate(uv).points, t.points, atol=2.0e-15)
    linear = fe.iga_poisson(refined, 0.0, dirichlet=lambda x: x[..., 0])
    assert linear.field.l2_error(lambda x: x[..., 0]) < 1.0e-13
    assert linear.field.l2_error([1.0, 0.0], "grad") < 1.0e-12
    np.testing.assert_allclose(linear.field.at([1.0, 1.0]), [1.0])
    np.testing.assert_allclose(
        linear.field.at([1.0, 1.0], operator="grad"), [1.0, 0.0], atol=1.0e-12
    )
    constant = fe.NURBSField(refined, np.ones(refined.ndofs))
    np.testing.assert_allclose(constant.integral(), [0.75 * np.pi], atol=1.0e-12)
    with pytest.raises(ValueError, match="outside"):
        linear.field.at([-1.0, 0.0])


@pytest.mark.parametrize("d", (1, 2, 3))
def test_isogeometric_polynomial(d: int) -> None:
    domain = [(-0.25, 1.1)] * d
    patch = fe.NURBSPatch.box(domain, 2, degree=2)
    mesh = make_mesh(domain, 2)

    def exact(x: Array) -> Array:
        return np.asarray((x * x).sum(-1))

    u = fe.iga_poisson(patch, -2 * d, dirichlet=exact)
    v = fe.iga_poisson(patch, -2 * d, dirichlet=exact, integration_mesh=mesh)
    assert u.field.l2_error(exact) < 1.0e-12
    assert v.field.l2_error(exact) < 1.0e-12
    np.testing.assert_allclose(u.field.coefficients, v.field.coefficients, atol=1.0e-12)
    np.testing.assert_allclose(
        u.field.evaluate(patch.greville)[:, 0], exact(patch.greville), atol=1.0e-12
    )


def test_span_integration_respects_triangle_permeability() -> None:
    mesh = make_mesh([(0.0, 1.0)] * 2, 2)
    patch = fe.NURBSPatch.box(mesh.bounds, 2, degree=2)
    k = fe.CellData(np.arange(1.0, 9.0))
    a, m, b = fe.iga_forms(patch, conductivity=k, integration_mesh=mesh)
    assert len(a.rows) == len(mesh.cells)
    x = patch.control[..., 0].ravel()
    np.testing.assert_allclose(x @ a.apply(x), mesh.volumes @ k.values)
    np.testing.assert_allclose(m.apply(np.ones(patch.ndofs)), b.assemble(), atol=1e-14)
    zero = fe.iga_poisson(patch, source=0.0, conductivity=k, integration_mesh=mesh)
    assert not zero.field.coefficients.any()


def test_patch_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        fe.NURBSPatch([[0, 0, 1, 1]], 1, [[0], [1]], [1, 0])
    with pytest.raises(ValueError, match="clamped"):
        fe.NURBSPatch([[0, 1, 1]], 1, [[0], [1]])
    with pytest.raises(ValueError, match="inverted"):
        fe.NURBSPatch([[0, 0, 1, 1]], 1, [[1], [0]]).tabulate([[0.5]])
    with pytest.raises(ValueError, match="knots"):
        annulus().refine(0, [0.2, 0.2])
    with pytest.raises(ValueError, match="outside"):
        annulus().tabulate([[0.0, 2.0]])
    with pytest.raises(ValueError, match="Cartesian"):
        fe.iga_forms(annulus(), integration_mesh=make_mesh([(0, 1)] * 2, 2))
    with pytest.raises(ValueError, match="structured"):
        fe.iga_forms(
            annulus(), integration_mesh=make_mesh([(0, 1)] * 2, 2, kind="unstructured")
        )
