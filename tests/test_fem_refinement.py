"""Local subdivision, shared subfaces, transfer and residual-driven refinement."""

import numpy as np
import pytest

from scientific_solvers import fem as fe
from scientific_solvers import make_mesh
from scientific_solvers.mesh import Array


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize("kind", ("structured", "unstructured"))
def test_bisection_and_measure(d: int, kind: str) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 3, kind=kind)
    for selected in (np.arange(0, len(m.cells), 5), np.arange(len(m.cells))):
        child, ids = fe.refine(m, selected)
        again, _ = fe.refine(m, selected[::-1])
        assert child.fingerprint == again.fingerprint
        assert np.all(np.bincount(ids)[selected] == 2**d)
        np.testing.assert_allclose(
            np.bincount(ids, weights=child.volumes), m.volumes, rtol=1.0e-13
        )
        assert not ids.flags.writeable
        for tag in (*range(-d, 0), *range(1, d + 1)):
            assert (
                abs(float(child.faces.areas[child.faces.tags == tag].sum()) - 1) < 1e-13
            )
    uniform, parents = fe.refine(m)
    assert uniform.fingerprint == child.fingerprint
    np.testing.assert_equal(ids, parents)


@pytest.mark.parametrize("d", (2, 3))
@pytest.mark.parametrize("family", ("H1", "L2", "RT", "ND"))
def test_polynomial_prolongation(d: int, family: str) -> None:
    m = make_mesh([(-1.0, 1.0)] * d, 2, kind="unstructured")
    s = fe.Space(m, family, 2, components=d if family in ("H1", "L2") else 1)
    rng = np.random.default_rng(535)
    u = fe.Field(s, rng.normal(size=s.ndofs))
    refined, p = fe.refine(m, [0, 3, 4])
    v = fe.prolong(u, refined, p)
    np.testing.assert_allclose(v.integral(), u.integral(), atol=5.0e-13)
    for op in ("value", {"ND": "curl", "RT": "div"}.get(family, "grad")):
        np.testing.assert_allclose(
            u.l2_error(operator=op), v.l2_error(operator=op), rtol=1e-12
        )
        for i in np.linspace(0, len(p) - 1, 10, dtype=int):
            x = refined.centers[i]
            np.testing.assert_allclose(
                u.at(x, cell=int(p[i]), operator=op),
                v.at(x, cell=int(i), operator=op),
                atol=1e-11,
            )


@pytest.mark.numerical
@pytest.mark.parametrize("d", (1, 2, 3))
def test_adaptive_dpg(d: int) -> None:
    def sine(x: Array) -> Array:
        return np.asarray(np.prod(np.sin(x * np.pi), axis=-1))

    m = make_mesh([(0.0, 1.0)] * d, 3 if d < 3 else 2, kind="unstructured")
    errors = []
    for level in range(3):
        result = fe.poisson(m, lambda x: np.pi**2 * d * sine(x), method="dpg")
        eta = result.indicators
        assert eta is not None
        errors.append((result.field.l2_error(sine), np.linalg.norm(eta)))
        active = fe.mark(eta, 0.4)
        goal = 0.4 * (eta @ eta)
        assert np.sum(eta[active] ** 2) >= goal > np.sum(eta[active[:-1]] ** 2)
        if level < 2:
            child, ids = fe.refine(m, active)
            assert len(m.cells) < len(child.cells) < len(m.cells) * 2**d
            m = child
    assert np.all(np.diff(errors, axis=0) < 0)


def test_refinement_contract() -> None:
    m = make_mesh([(0.0, 1.0)] * 2, 2)
    assert not len(fe.mark(np.zeros(3)))
    np.testing.assert_equal(fe.mark([5.0, 5.0, 4.0], 0.5), [0, 1])
    np.testing.assert_equal(fe.mark([0.0, 1.0, 1.0], 1.0), [1, 2])
    same, ids = fe.refine(m, fe.mark(np.zeros(len(m.cells))))
    assert same is m
    with pytest.raises(ValueError, match="nonnegative"):
        fe.mark([1.0, -2.0])
    with pytest.raises(ValueError, match="fraction"):
        fe.mark([1.0, 2.0], 1.2)
    with pytest.raises(ValueError, match="distinct"):
        fe.refine(m, [2, 2])
    with pytest.raises(ValueError, match="nested"):
        fe.prolong(fe.interpolate(fe.Space(m, "CR"), 1.0), m, ids)
    with pytest.raises(ValueError, match="child"):
        fe.prolong(fe.interpolate(fe.Space(m), 1.0), m, ids[::-1])


@pytest.mark.parametrize("method", ["cg", "dpg"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_adaptive_cycles(d: int, method: str) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2)

    def exact(x: Array) -> Array:
        return np.prod(np.sin(x * np.pi), axis=-1)

    def rhs(x: Array) -> Array:
        return exact(x) * np.pi**2 * d

    history = list(fe.adaptive_poisson(m, rhs, cycles=3, method=method))
    assert len(history) == 3
    cells = []
    eta = []
    errors = []
    for r in history:
        assert r.indicators is not None
        cells.append(len(r.field.space.mesh.cells))
        assert cells[-1] == len(r.indicators)
        eta.append(np.linalg.norm(r.indicators))
        errors.append(r.field.l2_error(exact))
    assert cells[0] < cells[1] < cells[2]
    assert eta[0] > eta[1] > eta[2]
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("d", [1, 2, 3])
def test_strong_residual_and_coefficient_transfer(d: int) -> None:
    m = make_mesh([(0.0, 1.0)] * d, 2, kind="unstructured")

    def polynomial(x: Array) -> Array:
        return np.sum(0.5 * x**2, axis=-1)

    u = fe.interpolate(fe.Space(m, "H1", 3), polynomial)
    np.testing.assert_allclose(
        fe.residual_indicators(u, -2.0 * d, conductivity=2.0), 0.0, atol=5.0e-13
    )
    k = fe.CellData(np.arange(len(m.cells)) % 2 + 1.0)
    f = fe.CellData(np.ones(len(m.cells)))
    assert len(list(fe.adaptive_poisson(m, f, conductivity=k, cycles=2))) == 2
    assert len(list(fe.adaptive_poisson(m, 0.0, cycles=4))) == 1
    assert len(list(fe.adaptive_poisson(m, 1.0, cycles=4, tolerance=10.0))) == 1
    with pytest.raises(ValueError, match="constant"):
        fe.residual_indicators(u, 1.0, conductivity=lambda x: x[..., 0] + 1.0)
    with pytest.raises(ValueError, match="limit"):
        list(fe.adaptive_poisson(m, max_cells=len(m.cells)))
    with pytest.raises(ValueError, match="fraction"):
        list(fe.adaptive_poisson(m, fraction=2.0))
