"""Dataset contracts without optional scientific imports or solvers."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scientific_solvers import dataset as ds


def test_source_archive_provenance_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def no_git(*args: object, **kwargs: object) -> str:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(subprocess, "check_output", no_git)
    result = ds.local_provenance()
    assert (
        result["revision"] == "UNVERSIONED_SOURCE_ARCHIVE" and result["dirty"] is True
    )
    assert result["bundle"]


pytestmark = pytest.mark.core


def fake_solver(
    benchmark: str, parameters: dict[str, float], configuration: dict[str, int]
) -> tuple[dict[str, object], dict[str, object] | None]:
    if configuration.get("fail_step"):
        return {"status": "FAILED", "ksp_reason": -3}, None
    times = [] if benchmark == "poisson" else ds.TIMES
    metrics = {
        "relative_l2": 0.02 if configuration["n"] == 8 else 0.001,
        "absolute_l2": 0.02 if configuration["n"] == 8 else 0.001,
        "reference_norm": 1.0,
        "quadrature_difference": 0.0,
    }
    report: dict[str, object] = {
        "status": "SUCCESS",
        **metrics,
        "checkpoints": [{"time": t, **metrics} for t in times],
    }
    if not times:
        del report["checkpoints"]
    field: dict[str, object] = {
        "representation": "FV-piecewise-constant",
        "dtype": "float64",
        "edges": [0.0, parameters["L"] / 2, parameters["L"]],
        "times": times,
        "values": [[1.0, 3.0] for _ in times] if times else [1.0, 3.0],
    }
    if benchmark != "transport":
        length = parameters["L"]
        field = {
            "representation": "P1-triangles",
            "dtype": "float64",
            "coordinates": [[0.0, 0.0], [length, 0.0], [length, 1.0], [0.0, 1.0]],
            "triangles": [[0, 1, 2], [0, 2, 3]],
            "times": times,
            "values": [[1.0, 1.0, 1.0, 1.0] for _ in times]
            if times
            else [1.0, 1.0, 1.0, 1.0],
        }
    return report, field


def generate(root: Path) -> dict[str, object]:
    return ds.generate(root, ds.small_plan(), fake_solver, ds.local_provenance())


def test_sampler_exact_counts_domains_and_sign_balance() -> None:
    for benchmark in ds.BENCHMARKS:
        pool = ds.sample_pool(benchmark)
        assert pool == ds.sample_pool(benchmark)
        assert len({ds.text(x["group_id"]) for x in pool}) == 80
        for role, count in ds.COUNTS.items():
            rows = [x for x in pool if x["role"] == role]
            assert len(rows) == count
            if benchmark == "transport":
                assert sum(ds.parameters(x)["c"] > 0 for x in rows) == count // 2
            for row in rows:
                p = ds.parameters(row)
                assert 0.5 <= p["A"] <= 1.5 and -0.25 <= p["beta"] <= 0.25
                assert (p["L"] > 1) == (role == "final_ood_geometry")
                if benchmark != "transport":
                    assert (p["b"] > 0) == (role == "final_ood_condition")
    low_high = [
        ds.parameters(x)["kappa"]
        for x in ds.sample_pool("poisson")
        if x["role"] == "final_ood_parameter"
    ]
    assert sum(x < 0.5 for x in low_high) == 4


def test_core_only_import() -> None:
    code = """import sys; sys.path.insert(0, sys.argv[1]); import scientific_solvers.dataset
assert not set(('numpy','dolfinx','ufl','mpi4py','petsc4py','torch','jax')).intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(Path(ds.__file__).parents[1])],
        check=True,
    )


def test_round_trip_retries_and_costs(tmp_path: Path) -> None:
    catalog = generate(tmp_path / "data")
    reader = ds.DatasetReader(tmp_path / "data", "train")
    assert reader.memberships == ds.rows(catalog["memberships"])
    assert (
        ds.validate_catalog(
            ds.decode((tmp_path / "data" / "catalog.json").read_bytes())
        )
        == catalog
    )
    attempts = ds.rows(catalog["attempts"])
    assert any(a["label_status"] == "ACCURACY_FAILED" for a in attempts)
    assert any(a["retry_of"] is not None for a in attempts)
    assert all(ds.number(ds.obj(a["cost"])["wall_seconds"]) >= 0 for a in attempts)
    assert len(ds.rows(catalog["instances"])) == 9
    assert len(ds.read_inputs(tmp_path / "data")) == 9
    for row in ds.rows(catalog["instances"]):
        assert row["label_status"] == "QUALIFIED"


def test_role_guards_and_frozen_payload(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    root = tmp_path / "data"
    training = ds.DatasetReader(root, "train")
    by_role = {
        ds.text(g["role"]): ds.text(ds.items(g["sample_ids"])[0])
        for g in training.memberships
    }
    selection = tmp_path / "selection.json"
    evaluation = tmp_path / "evaluation.json"
    method = hashlib.sha256(b"fixed classical development method").hexdigest()
    ds.freeze_access(root, selection, model=method, criterion=method)
    ds.freeze_access(
        root, evaluation, model=method, criterion=method, calibration=method
    )
    for purpose, role, freeze in (
        ("train", "train", None),
        ("validation", "validation", None),
        ("calibration", "calibration", selection),
        ("evaluation", "final_id", evaluation),
    ):
        reader = ds.DatasetReader(root, purpose, freeze)
        assert reader.label(by_role[role])
        for other, sample_id in by_role.items():
            allowed = other == purpose or (
                purpose == "evaluation" and other.startswith("final_")
            )
            if not allowed:
                with pytest.raises(PermissionError):
                    reader.label(sample_id)
    with pytest.raises(PermissionError):
        ds.DatasetReader(root, "evaluation", selection)
    changed = ds.decode(evaluation.read_bytes())
    ds.obj(changed)["catalog_sha256"] = "0" * 64
    evaluation.write_bytes(ds.encode(changed))
    with pytest.raises(PermissionError):
        ds.DatasetReader(root, "evaluation", evaluation)
    with pytest.raises(FileExistsError):
        ds.freeze_access(root, selection, model=method, criterion=method)


def test_training_normalization_and_variants(tmp_path: Path) -> None:
    catalog = generate(tmp_path / "data")
    root = tmp_path / "data"
    normalizers = ds.obj(catalog["normalization"])
    for benchmark in ds.BENCHMARKS:
        norm = ds.obj(ds.load_artifact(root, ds.obj(normalizers[benchmark])))
        assert len(ds.items(norm["group_ids"])) == 1
        assert norm["fit_role"] == "train"
    with pytest.raises(PermissionError):
        ds.fit_normalization(catalog, root, "poisson", role="validation")
    bad = copy.deepcopy(catalog)
    memberships = ds.rows(bad["memberships"])
    memberships[0]["role"] = "final_id"
    with pytest.raises(ValueError):
        ds.validate_catalog(bad)
    plan = ds.small_plan()
    variant = copy.deepcopy(plan[0])
    variant["sample_id"] = ds.text(variant["sample_id"]) + "-mesh-window"
    variant["canonical"] = False
    variant["configurations"] = [{"n": 32}]
    variant["times"] = []
    variant["role"] = "final_id"
    with pytest.raises(ValueError):
        ds.generate(
            tmp_path / "leak", [*plan, variant], fake_solver, ds.local_provenance()
        )
    assert not (tmp_path / "leak").exists()


@pytest.mark.parametrize(
    "mutation", ["version", "unknown", "nan", "status", "quality", "link", "bool"]
)
def test_catalog_rejects_malformed(tmp_path: Path, mutation: str) -> None:
    catalog = generate(tmp_path / "data")
    if mutation == "version":
        catalog["schema_version"] = 2
    elif mutation == "unknown":
        catalog["surprise"] = 1
    elif mutation == "nan":
        catalog["cost"] = float("nan")
    elif mutation == "status":
        ds.rows(catalog["attempts"])[-1]["execution_status"] = "FAILED"
    elif mutation == "quality":
        ds.rows(catalog["attempts"])[-1]["assessment"] = {"status": "PASS"}
    elif mutation == "link":
        ds.rows(catalog["instances"])[0]["group_id"] = "wrong"
    else:
        catalog["schema_version"] = True
    with pytest.raises(ValueError):
        ds.validate_catalog(catalog)


@pytest.mark.parametrize(
    "raw", [b'{"a":1,"a":2}', b'{"a":1e999}', b'{"a":NaN}', b'{"a":Infinity}']
)
def test_strict_json(raw: bytes) -> None:
    with pytest.raises(ValueError):
        ds.decode(raw)


def test_hash_paths_missing_and_runtime_isolation(tmp_path: Path) -> None:
    catalog = generate(tmp_path / "data")
    root = tmp_path / "data"
    original = ds.read_inputs(root)
    ref = next(a for a in ds.rows(catalog["attempts"]) if a["field"])
    descriptor = ds.obj(ref["field"])
    path = root / ds.text(descriptor["uri"])
    path.write_bytes(b"corrupted label")
    assert ds.read_inputs(root) == original
    with pytest.raises(ValueError):
        ds.DatasetReader(root, "train")
    for uri in ("../secret", "/absolute", "sub/../../secret"):
        bad = dict(descriptor, uri=uri)
        with pytest.raises(ValueError):
            ds.load_artifact(root, bad)
    path.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        ds.load_artifact(root, descriptor)
    target = tmp_path / "outside.json"
    target.write_text("{}")
    path.symlink_to(target)
    with pytest.raises(ValueError):
        ds.load_artifact(root, descriptor)


def test_execution_failure_exhaustion_and_malformed_field(tmp_path: Path) -> None:
    plan = ds.small_plan()[:1]
    plan[0]["configurations"] = [{"n": 32, "fail_step": 1}, {"n": 32, "fail_step": 1}]
    catalog = ds.generate(tmp_path / "failed", plan, fake_solver, ds.local_provenance())
    instance = ds.rows(catalog["instances"])[0]
    assert instance["label_status"] == "EXECUTION_FAILED"
    assert instance["qualified_attempt"] is None
    assert len(ds.rows(catalog["attempts"])) == 2
    assert all(a["field"] is None for a in ds.rows(catalog["attempts"]))
    with pytest.raises(ValueError):
        ds.DatasetReader(tmp_path / "failed", "train").label(
            ds.text(instance["sample_id"])
        )

    def malformed(
        b: str, p: dict[str, float], c: dict[str, int]
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        report, field = fake_solver(b, p, c)
        assert field is not None
        field["values"] = [float("inf")]
        return report, field

    plan[0]["configurations"] = [{"n": 32}]
    bad = ds.generate(tmp_path / "invalid", plan, malformed, ds.local_provenance())
    assert ds.rows(bad["attempts"])[0]["label_status"] == "EXECUTION_FAILED"


def test_creation_failure_and_deterministic_semantics(tmp_path: Path) -> None:
    first = generate(tmp_path / "first")
    second = generate(tmp_path / "second")
    assert ds.reproducibility_digest(first) == ds.reproducibility_digest(second)
    with pytest.raises(FileExistsError):
        generate(tmp_path / "first")
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        ds.encode(cyclic)
    destination = tmp_path / "exclusive.json"
    ds.write_json(destination, {"ok": True})
    with pytest.raises(FileExistsError):
        ds.write_json(destination, {"bad": True})
    assert json.loads(destination.read_text()) == {"ok": True}


@pytest.mark.parametrize("reference_norm", [None, 0.0, 1e-13])
def test_unknown_or_near_zero_reference_is_unqualified(
    tmp_path: Path, reference_norm: float | None
) -> None:
    def unknown(
        b: str, p: dict[str, float], c: dict[str, int]
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        report, field = fake_solver(b, p, c)
        report["reference_norm"] = reference_norm
        return report, field

    plan = ds.small_plan()[:1]
    plan[0]["configurations"] = [{"n": 32}]
    c = ds.generate(tmp_path / "data", plan, unknown, ds.local_provenance())
    attempt = ds.rows(c["attempts"])[0]
    assert attempt["execution_status"] == "SUCCESS"
    assert attempt["label_status"] == "UNVERIFIED"
    assert ds.obj(attempt["assessment"])["values"] == []
    with pytest.raises(ValueError):
        ds.DatasetReader(tmp_path / "data", "train").label(
            ds.text(plan[0]["sample_id"])
        )


def test_accuracy_failure_exhausts_without_promotion(tmp_path: Path) -> None:
    plan = ds.small_plan()[:1]
    plan[0]["configurations"] = [{"n": 8}, {"n": 8}]
    catalog = ds.generate(tmp_path / "data", plan, fake_solver, ds.local_provenance())
    instance = ds.rows(catalog["instances"])[0]
    assert (
        instance["label_status"] == "ACCURACY_FAILED"
        and instance["qualified_attempt"] is None
    )
    assert all(a["execution_status"] == "SUCCESS" for a in ds.rows(catalog["attempts"]))
    with pytest.raises(ValueError):
        ds.DatasetReader(tmp_path / "data", "train").label(
            ds.text(instance["sample_id"])
        )


def test_window_and_mesh_variants_inherit_and_do_not_refit(tmp_path: Path) -> None:
    plan = ds.small_plan()
    heat = copy.deepcopy(next(v for v in plan if v["benchmark"] == "heat"))
    heat.update(
        sample_id=ds.text(heat["sample_id"]) + "-window",
        canonical=False,
        times=[0.125, 0.25],
    )
    mesh = copy.deepcopy(plan[0])
    mesh.update(
        sample_id=ds.text(mesh["sample_id"]) + "-mesh",
        canonical=False,
        configurations=[{"n": 64}],
    )
    catalog = ds.generate(
        tmp_path / "data", [*plan, heat, mesh], fake_solver, ds.local_provenance()
    )
    assert len(ds.rows(catalog["memberships"])) == 9
    reader = ds.DatasetReader(tmp_path / "data", "train")
    assert reader.label(ds.text(heat["sample_id"]))["times"] == [0.125, 0.25]
    norm = ds.obj(
        ds.load_artifact(
            tmp_path / "data", ds.obj(ds.obj(catalog["normalization"])["heat"])
        )
    )
    assert len(ds.items(norm["group_ids"])) == 1


def test_io_failure_has_no_success_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    actual = ds._artifact

    def failed(root: Path, name: str, value: object) -> dict[str, object]:
        if "report" in name:
            raise OSError("injected full disk")
        return actual(root, name, value)

    monkeypatch.setattr(ds, "_artifact", failed)
    with pytest.raises(OSError, match="injected full disk"):
        generate(tmp_path / "partial")
    assert not (tmp_path / "partial" / "catalog.json").exists()
    with pytest.raises(FileNotFoundError):
        ds.DatasetReader(tmp_path / "partial", "train")


def test_concurrent_exclusive_creation(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "exclusive.json"

    def attempt(index: int) -> bool:
        try:
            ds.write_json(path, {"index": index})
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sum(executor.map(attempt, (1, 2))) == 1
    assert ds.obj(ds.decode(path.read_bytes()))["index"] in (1, 2)


def test_sampler_redraw_records_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    actual = ds.physical_id
    calls = 0

    def collide(benchmark: str, parameters: dict[str, float]) -> str:
        nonlocal calls
        calls += 1
        return "0" * 64 if calls <= 2 else actual(benchmark, parameters)

    monkeypatch.setattr(ds, "physical_id", collide)
    pool = ds.sample_pool("poisson")
    assert all(
        ds.integer(d["counter"]) >= 1
        for d in ds.obj(pool[1]["draws"]).values()
        if isinstance(d, dict)
    )


def test_roundoff_coordinates_and_boolean_metadata(tmp_path: Path) -> None:
    def roundoff(
        b: str, p: dict[str, float], c: dict[str, int]
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        report, field = fake_solver(b, p, c)
        assert field is not None
        ds.items(ds.items(field["coordinates"])[0])[0] = -1e-17
        return report, field

    plan = ds.small_plan()[:1]
    c = ds.generate(tmp_path / "data", plan, roundoff, ds.local_provenance())
    assert ds.rows(c["instances"])[0]["label_status"] == "QUALIFIED"
    bad = copy.deepcopy(plan)
    ds.obj(ds.obj(bad[0]["draws"])["b"])["integer"] = False
    with pytest.raises(ValueError):
        ds.generate(tmp_path / "bad", bad, fake_solver, ds.local_provenance())


@pytest.mark.parametrize("execution", ["FAILED", "TIMED_OUT", "CANCELLED"])
def test_unsuccessful_execution_never_has_qualified_label(
    tmp_path: Path, execution: str
) -> None:
    def producer(
        b: str, p: dict[str, float], c: dict[str, int]
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        return {"status": execution}, None

    plan = ds.small_plan()[:1]
    plan[0]["configurations"] = [{"n": 32}]
    catalog = ds.generate(tmp_path / "data", plan, producer, ds.local_provenance())
    attempt = ds.rows(catalog["attempts"])[0]
    assert attempt["execution_status"] == execution
    assert attempt["label_status"] == "EXECUTION_FAILED"
    assert ds.obj(attempt["assessment"])["status"] == "UNVERIFIED"
    assert attempt["field"] is None


def test_membership_copy_cannot_grant_final_access(tmp_path: Path) -> None:
    generate(tmp_path / "data")
    reader = ds.DatasetReader(tmp_path / "data", "train")
    final = next(g for g in reader.memberships if g["role"] == "final_id")
    sample_id = ds.text(ds.items(final["sample_ids"])[0])
    final["role"] = "train"
    with pytest.raises(PermissionError):
        reader.label(sample_id)
