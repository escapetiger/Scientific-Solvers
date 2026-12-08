"""Reference geometry, sensors and memberships require no neural framework."""

import math
import subprocess
import sys
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers import deeponet as dn
from scientific_solvers.p1 import canonical_grid
from scientific_solvers.poisson import Solution

pytestmark = pytest.mark.core


def test_sensor_order_and_identifiability() -> None:
    sensors = dn.sensors()
    assert sensors[0] == (0.1, 0.1) and sensors[8] == (0.9, 0.1)
    assert sensors[9] == (0.1, 0.2) and sensors[-1] == (0.9, 0.9)
    v = [
        [math.sin(k * math.pi * x) * math.sin(math.pi * y) for x, y in sensors]
        for k in (1, 2)
    ]
    assert math.fsum(x * x for x in v[0]) == pytest.approx(25)
    assert math.fsum(x * y for x, y in zip(v[0], v[1])) == pytest.approx(0, abs=1e-13)
    for L in (1.0, 1.25, 1.5):
        for A, beta in ((0.5, -0.25), (1.0, 0.0), (1.5, 0.25)):
            p = dict(A=A, beta=beta, L=L, kappa=0.25, b=0.5)
            samples = dn.forcing_sensors(p)
            c1 = math.fsum(x * y for x, y in zip(samples, v[0])) / 25
            c2 = math.fsum(x * y for x, y in zip(samples, v[1])) / 25
            recovered = c1 / (1 + L**-2)
            assert recovered == pytest.approx(A, abs=1e-13)
            assert c2 / (recovered * (1 + 4 * L**-2)) == pytest.approx(beta, abs=1e-13)


def test_geometry_is_not_identified_by_forcing_alone() -> None:
    p = dict(A=1.0, beta=0.1, L=1.0, kappa=1.0, b=0.0)
    q = dict(A=18 / 13, beta=0.13, L=1.5, kappa=3.0, b=0.5)
    assert dn.forcing_sensors(p) == pytest.approx(dn.forcing_sensors(q), abs=1e-13)


def test_frozen_development_memberships() -> None:
    plan = dn.frozen_plan()
    assert len(plan) == 12 and plan == dn.frozen_plan()
    assert [row["role"] for row in plan] == ["train"] * 8 + ["validation"] * 4
    previous = {row["group_id"] for row in ds.small_plan()}
    assert not previous.intersection(row["group_id"] for row in plan)
    assert len({row["group_id"] for row in plan}) == 12


def test_reference_pullback_and_physical_mass() -> None:
    xy, tris = canonical_grid(4)
    field = {
        "coordinates": [[1.5 * x, y] for x, y in xy],
        "triangles": [list(t) for t in tris],
        "values": [x + y for x, y in xy],
        "representation": "P1-triangles",
        "dtype": "float64",
        "times": [],
    }
    candidate = dn.reference_solution(field, 1.5)
    assert candidate.coordinates == xy
    mass = dn.cell_weights(candidate, 1.5)
    assert math.fsum(mass) == pytest.approx(1.5)
    assert dn.p1_squared_integral([1.0] * len(xy), candidate, 1.5) == pytest.approx(1.5)
    assert dn.p1_squared_integral(
        list(candidate.values), candidate, 1.5
    ) == pytest.approx(1.5 * 7 / 6)


def test_core_import_is_optional(tmp_path: Path) -> None:
    code = """import sys; sys.path.insert(0,sys.argv[1]); import scientific_solvers.deeponet
assert not {'torch','numpy','dolfinx','ufl','mpi4py','petsc4py','jax'}.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(Path(dn.__file__).parents[1])],
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize("bad", [0.0, float("nan"), True, -1.0])
def test_bad_geometry_rejected(bad: float) -> None:
    xy, tris = canonical_grid(4)
    with pytest.raises(ValueError):
        dn.cell_weights(Solution(xy, (0.0,) * len(xy), tris), bad)


def test_physical_assessment_preserves_jacobian() -> None:
    from scientific_solvers.deeponet_assessment import assess_prediction

    xy, tris = canonical_grid(8)
    field = Solution(xy, (0.0,) * len(xy), tris)
    execution = {
        "status": "SUCCESS",
        "producer_id": "synthetic-zero",
        "elapsed_seconds": 0.0,
        "timing_scope": "test",
        "message": "test",
        "details": {},
    }
    from typing import cast

    from scientific_solvers.contracts import Execution

    report, boundary = assess_prediction(
        field,
        cast(Execution, execution),
        dict(A=1.0, beta=0.0, kappa=1.0, L=1.5, b=0.0),
    )
    assert report["value"] == pytest.approx(1.0) and report["status"] == "FAIL"
    assert report["reference_l2_norm"] == pytest.approx(math.sqrt(1.5) / 2, abs=1e-10)
    assert report["absolute_l2_error"] == pytest.approx(math.sqrt(1.5) / 2, abs=1e-10)
    assert boundary["status"] == "PASS"


def _synthetic_catalog(root: Path) -> tuple[Path, Path]:
    """Protocol test fields only, explicitly not numerical-reference evidence."""

    def producer(
        b: str, p: dict[str, float], c: dict[str, int]
    ) -> tuple[ds.Record, ds.Record | None]:
        xy, tris = canonical_grid(2)
        field: ds.Record = {
            "representation": "P1-triangles",
            "dtype": "float64",
            "times": [],
            "coordinates": [list(q) for q in xy],
            "triangles": [list(t) for t in tris],
            "values": [p["A"] * (x + y) for x, y in xy],
        }
        return {
            "status": "SUCCESS",
            "relative_l2": 0.001,
            "absolute_l2": 0.001,
            "reference_norm": 1.0,
            "quadrature_difference": 0.0,
            "scope": "TEST_STUB",
        }, field

    membership = root / "memberships.json"
    ds.write_json(
        membership,
        {
            "schema_id": "scientific-solvers.t005-memberships",
            "schema_version": 1,
            "plan": dn.frozen_plan(),
        },
    )
    ds.generate(root / "data", dn.frozen_plan(), producer, ds.local_provenance())
    return root / "data", membership


def test_qualified_loader_and_frozen_normalization(tmp_path: Path) -> None:
    data, manifest = _synthetic_catalog(tmp_path)
    rows, fields, norm = dn.load_experiment(data, manifest)
    assert len(rows) == len(fields) == 12
    assert norm["group_ids"] == sorted(ds.text(r["group_id"]) for r in rows[:8])
    p = ds.parameters(rows[0])
    inputs = dn.branch_inputs(p, norm)
    assert len(inputs) == 83 and inputs[-1] == 0.0
    shifted = dict(p, b=0.5)
    assert dn.branch_inputs(shifted, norm) == inputs
    collision = dict(p, L=1.5)
    assert dn.branch_inputs(collision, norm)[-1] == 0.5
    corrupted = ds.obj(ds.decode(manifest.read_bytes()))
    ds.rows(corrupted["plan"])[0]["role"] = "final_id"
    manifest.write_bytes(ds.encode(corrupted))
    with pytest.raises(ValueError, match="memberships"):
        dn.load_experiment(data, manifest)


def test_other_roles_rejected_before_readers_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, manifest = _synthetic_catalog(tmp_path)
    catalog = ds.obj(ds.decode((data / "catalog.json").read_bytes()))
    # Inject an otherwise-valid extra final-role instance and its attempted label.
    # Even malformed metadata must be rejected before reference-bearing readers.
    ds.rows(catalog["instances"])[0]["role"] = "final_id"
    (data / "catalog.json").write_bytes(ds.encode(catalog))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("reader opened")

    monkeypatch.setattr(ds, "DatasetReader", forbidden)
    with pytest.raises((ValueError, PermissionError)):
        dn.load_experiment(data, manifest)
