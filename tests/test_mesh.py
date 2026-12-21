"""Affine exactness, face matching, periodic identification and invalid topology."""

from pathlib import Path

import numpy as np
import pytest

from scientific_solvers import MESHES, Mesh, Problem, Solution, make_mesh
from scientific_solvers.mesh import Array
from scientific_solvers.numerical.space import Space


@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_affine_geometry_and_periodic_faces(kind: str, d: int) -> None:
    box = ((-1.0, 1.0), (0.0, 2.5), (-1.0, 3.0))[:d]
    m = make_mesh(box, (4, 3, 3)[:d], kind=kind, seed=711)
    assert m.volumes.min() > 0.0
    assert m.volumes.sum() == pytest.approx(np.prod([hi - lo for lo, hi in box]))
    assert np.allclose(m.gradients.sum(axis=1), 0.0)
    assert np.allclose(m.points[m.cells].transpose(0, 2, 1) @ m.gradients, np.eye(d))
    assert (
        m.fingerprint == make_mesh(box, (4, 3, 3)[:d], kind=kind, seed=711).fingerprint
    )
    assert not m.points.flags.writeable and not m.cells.flags.writeable
    axes = tuple(range(d))
    f = m.facets(axes)
    assert (f.right >= 0).all() and (f.tags == 0).all()
    ids = m.identify(axes)
    assert np.array_equal(
        ids[m.cells[f.left[:, None], f.left_nodes]],
        ids[m.cells[f.right[:, None], f.right_nodes]],
    )
    normal = np.zeros((len(m.cells), d))
    np.add.at(normal, f.left, f.normals * f.areas[:, None])
    np.add.at(normal, f.right, -f.normals * f.areas[:, None])
    assert np.max(np.abs(normal)) < 1e-12
    if kind == "unstructured":
        axis = sorted(np.unique(m.points[:, 0]))
        assert not np.allclose(np.diff(axis), np.diff(axis)[0])


@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_periodic_forms_conserve_constants(dg: bool, d: int) -> None:
    m = make_mesh(((0.0, 1.0),) * d, 3, kind="unstructured")
    s = Space(m, tuple(range(d)), dg=dg)
    v = np.ones(s.size)
    assert s.size == (m.cells.size if dg else len(np.unique(s.view)))
    assert np.allclose(s.consistent @ v, s.mass)
    for c in s.derivative:
        assert np.allclose(c @ v, 0.0)
        assert np.max(abs((c + c.T).data), initial=0.0) < 2e-14
    k = s.stiffness(np.linspace(0.1, 2.0, len(m.cells)))
    assert np.allclose(k @ v, 0.0)
    assert np.max(abs((k - k.T).data), initial=0.0) < 1.0e-12
    if d < 3:
        eig = np.linalg.eigvalsh(k.toarray())
        assert abs(eig[0]) < 1e-11 and eig[1] > 1e-6


@pytest.mark.parametrize("dg", [False, True])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_graph_uses_both_directions_of_the_derivative(dg: bool, d: int) -> None:
    mesh = make_mesh(((0.0, 1.0),) * d, 2, kind="unstructured")
    space = Space(mesh, dg=dg)
    derivatives = np.stack([c.toarray() for c in space.derivative])
    lengths = np.linalg.norm(derivatives, axis=0)
    expected = np.triu(np.maximum(lengths, lengths.T), k=1)
    i, j, weights = space.graph()
    assert np.all(i < j)
    actual = np.zeros_like(expected)
    np.add.at(actual, (i, j), weights)
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_import_mixed_orientation_and_copy_semantics(tmp_path: Path) -> None:
    pytest.importorskip("meshio")
    x: Array = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    m = Mesh(x, [[0, 1, 2], [0, 3, 2]])
    x[:] = 7
    assert m.points[0, 0] == 0.0
    path = tmp_path / "domain.vtu"
    m.write(path)
    restored = Mesh.read(path)
    assert restored.fingerprint == m.fingerprint
    with pytest.raises(ValueError):
        m.cells.setflags(write=True)


def test_periodic_mesh_requires_congruent_opposite_faces() -> None:
    m = Mesh(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [1.0, 1.0], [0.0, 1.0]],
        [[0, 1, 2], [0, 2, 4], [4, 2, 3]],
    )
    assert m.volumes.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="periodic"):
        m.facets((0,))


def test_reject_invalid_geometry() -> None:
    x = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
    for t in (
        [[0, 0, 1], [1, 2, 3]],
        [[0, 1, 2], [0, 1, 2]],
        [[0, 1, 2], [1, 2, 4]],
        [[0, 1, 2], [0, 1, 3]],
    ):
        with pytest.raises(ValueError):
            Mesh(x, t)
    with pytest.raises(ValueError):
        Mesh(x, [[0.0, 1.0, 2.0], [0.0, 2.0, 3.0]])
    with pytest.raises(ValueError):
        Mesh([[0.0], [np.nan], [1.0]], [[0, 1], [1, 2]])
    with pytest.raises(ValueError):
        make_mesh(((0.0, 1.0),), True)
    with pytest.raises(ValueError):
        make_mesh(((0.0, 1.0),), 4, kind="cloud")
    with pytest.raises(ValueError):
        make_mesh(((0.0, 1.0),), 4).subdivide([0, 0])


@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_workbench_file_roundtrip(tmp_path: Path, kind: str, d: int) -> None:
    m = make_mesh(((0.0, 1.0),) * d, 3, kind=kind, seed=93)
    path = tmp_path / "domain.json"
    m.write(path)
    restored = Mesh.read(path)
    assert restored.fingerprint == m.fingerprint and restored.kind == kind
    path.write_text('{"cells": [], "resolution": 4}')
    with pytest.raises(ValueError, match="mesh JSON"):
        Mesh.read(path)


@pytest.mark.parametrize("dimension", [2, 3])
def test_tensor_import(tmp_path: Path, dimension: int) -> None:
    meshio = pytest.importorskip("meshio")
    ref = make_mesh(((0.0, 1.0),) * dimension, 2)
    order = np.random.default_rng(16).permutation(len(ref.points))
    points = ref.points[order] ** 2  # Nonuniform tensor coordinates.
    cartesian = np.arange(len(ref.points)).reshape((3,) * dimension)
    # meshio uses a cyclic order around each quadrilateral face.
    offsets = [(0, 0), (1, 0), (1, 1), (0, 1)]
    corners = (
        offsets if dimension == 2 else [(x, y, z) for z in [0, 1] for x, y in offsets]
    )
    indices = [
        [
            cartesian[tuple(a + b for a, b in zip(start, corner, strict=True))]
            for corner in corners
        ]
        for start in np.ndindex((2,) * dimension)
    ]
    blocks = np.argsort(order)[indices]
    if dimension == 2:
        blocks[1::2] = blocks[1::2, ::-1]
    else:
        blocks[1::2] = blocks[1::2][:, [1, 2, 3, 0, 5, 6, 7, 4]]
    name = "quad" if dimension == 2 else "hexahedron"
    path = tmp_path / "tensor.vtu"
    meshio.write_points_cells(
        path, np.pad(points, ((0, 0), (0, 3 - dimension))), [(name, blocks)]
    )
    mesh = Mesh.read(path)
    assert mesh.kind == "structured"
    np.testing.assert_array_equal(order[mesh.cells], ref.cells)
    assert np.all(mesh.facets(tuple(range(dimension))).right >= 0)
    assert mesh.volumes.sum() == pytest.approx(1.0)

    blocks[0, [0, 1]] = blocks[0, [1, 0]]
    meshio.write_points_cells(
        path, np.pad(points, ((0, 0), (0, 3 - dimension))), [(name, blocks)]
    )
    with pytest.raises(ValueError, match="axis-aligned"):
        Mesh.read(path)


@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("method", ("cg", "dg"))
@pytest.mark.parametrize("d", [1, 2, 3])
def test_sample_affine_grid(kind: str, method: str, d: int) -> None:
    bounds = ((-1.0, 1.0), (0.1, 2.5), (-1.0, 2.0))[:d]
    p = Problem(f"{d}d_cfd", bounds=bounds)
    m = make_mesh(bounds, (4, 3, 2)[:d], kind=kind, seed=612)
    n = len(p.equation.fields)
    slope = np.arange(1, d * n + 1, dtype=float).reshape(d, n) / n
    x = m.points[m.cells.ravel()] if method == "dg" else m.points
    base = 100.0 + x @ slope
    sol = Solution(p, m, method, np.array([0.0, p.end]), np.stack((base, base + 1.0)))
    # The tetrahedral queries span multiple batches. One-point axes and
    # nonuniform target spacing must also work.
    axes = tuple(
        a + (b - a) * np.linspace(0.0, 1.0, k) ** 1.5
        for (a, b), k in zip(bounds, (31, 23, 21)[:d], strict=True)
    )
    expected = 100.0 + np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) @ slope
    first = sol.on_grid(axes, frame=0)
    np.testing.assert_allclose(first, expected, rtol=0.0, atol=2e-12)
    single = sol.on_grid([axis[[0]] for axis in axes])
    np.testing.assert_allclose(single.ravel(), expected.reshape(-1, n)[0] + 1.0)
    first[...] = -1.0
    assert sol.values.min() > 0


def test_discontinuous_grid_averages_only_incident_traces() -> None:
    p = Problem("advection")
    m = Mesh([[1.0], [0.0], [0.25]], [[2, 0], [2, 1]])
    v = np.array([[7.0, 9.0, 3.0, 1.0], [8.0, 10.0, 4.0, 2.0]])
    sol = Solution(p, m, "dg", np.array([0.0, p.end]), v[..., None])
    axis = [0.0, 0.125, 0.25, 0.625, 1.0]
    np.testing.assert_allclose(sol.on_grid([axis]).ravel(), [2.0, 3.0, 6.0, 9.0, 10.0])
    assert sol.at([0.25], cell=0)[0] == 8.0
    assert sol.at([0.25], cell=1)[0] == 4.0
    invalid: tuple[list[list[float]], ...] = (
        [],
        [[]],
        [[0.0, 0.0]],
        [[0.5, -1.0]],
        [[np.inf]],
        [[1.01]],
        [[0.0], [0.0]],
    )
    for axes in invalid:
        with pytest.raises(ValueError):
            sol.on_grid(axes)
