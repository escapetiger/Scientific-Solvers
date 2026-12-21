"""An insulated ring in heterogeneous meshes and real connectivity on export."""

from collections import Counter
from hashlib import sha256
from math import hypot, pi
from pathlib import Path
from typing import Any

import pytest
from examples.perforated import walls, write_report, write_vtk

from scientific_solvers.elements import LAYERS, RAYS
from scientific_solvers.neural.ring import RingNetwork, fit_ring
from scientific_solvers.numerical.perforated import ring_samples, solve_plate

pytestmark = pytest.mark.numerical


@pytest.fixture(scope="module")
def ring() -> RingNetwork:
    return fit_ring(ring_samples(seed=3703), seed=3703)


def test_reload_and_limits(ring: RingNetwork) -> None:
    data = ring.to_bytes()
    key = sha256(data).hexdigest()
    assert RingNetwork.from_bytes(data, sha256=key) == ring
    with pytest.raises(ValueError):
        RingNetwork.from_bytes(data + b" ", sha256=key)
    with pytest.raises(ValueError):
        RingNetwork.from_bytes(data[:-1], sha256=sha256(data[:-1]).hexdigest())
    with pytest.raises(ValueError):
        ring(1.00001)
    with pytest.raises(ValueError):
        solve_plate(walls, holes_per_axis=11)
    with pytest.raises(ValueError):
        solve_plate(walls, operator=ring, refinement=2)
    with pytest.raises(ValueError, match="trace"):
        solve_plate(walls, operator=lambda t: ((0.0,) * RAYS,) * RAYS)


@pytest.mark.parametrize("n", (1, 3))
def test_holes_are_empty_and_connected(n: int, ring: RingNetwork) -> None:
    plate, s = solve_plate(walls, holes_per_axis=n, operator=ring)
    control, p = solve_plate(walls, holes_per_axis=n)
    assert s.discrete_pass and p.discrete_pass
    assert plate.triangles == control.triangles and plate.vertices == control.vertices
    assert plate.values == pytest.approx(control.values, abs=1e-6)
    assert s.network_calls == LAYERS + 1 and s.neural_elements == n * n
    assert s.free == p.free - RAYS * LAYERS * n * n
    pitch = plate.width / n
    multiplicity: Counter[tuple[int, ...]] = Counter()
    for triangle in plate.triangles:
        for i in range(3):
            multiplicity[tuple(sorted((triangle[i], triangle[i - 1])))] += 1
    assert set(multiplicity.values()) == {1, 2}
    assert len(plate.vertices) - len(multiplicity) + len(plate.triangles) == 1 - n * n
    boundary = [edge for edge, times in multiplicity.items() if times == 1]
    assert len(boundary) == 64 * n + RAYS * n * n
    for i, (x, y) in enumerate(plate.vertices):
        if x == 0 or x == plate.width:
            assert plate.values[i] == walls(x, y)
        assert hypot(x % pitch - pitch / 2, y % pitch - pitch / 2) >= 0.15 - 1e-12
    # Compare polygon area with the exact disk area.
    area = 0.0
    for i, j, k in plate.triangles:
        x, y = plate.vertices[i]
        a, b = plate.vertices[j]
        c, d = plate.vertices[k]
        area += ((a - x) * (d - y) - (b - y) * (c - x)) / 2
    assert (plate.width**2 - area) / (n * n) == pytest.approx(pi * 0.15**2, rel=0.009)


def test_no_fine_factorization_and_constant_patch(
    ring: RingNetwork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scipy.sparse import linalg

    sizes = []
    original = linalg.splu

    def spy(a: Any) -> Any:
        sizes.append(a.shape)
        return original(a)

    monkeypatch.setattr(linalg, "splu", spy)
    plate, s = solve_plate(lambda x, y: 3.0, operator=ring)
    assert sizes == [(206, 206)]
    assert s.discrete_pass and max(abs(x - 3.0) for x in plate.values) < 1e-12
    output = tmp_path / "plate.vtk"
    write_vtk(output, plate, neural=True)
    text = output.read_text(encoding="ascii")
    assert "POINTS 1008 double" in text
    assert "CELL_TYPES 1920" in text
    assert "VECTORS heat_flux double" in text
    with pytest.raises(FileExistsError):
        write_vtk(output, plate, neural=True)
    report = tmp_path / "view.html"
    control, full = solve_plate(lambda x, y: 3.0)
    write_report(report, plate, s, control, full)
    assert "__PLATE_DATA__" not in report.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        write_report(report, plate, s, control, s)
