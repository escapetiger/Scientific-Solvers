"""Small DEVELOPMENT_ONLY catalog/sampler using actual reference solvers.

Nine physical groups, eleven views maximum; no production 80-case pool.
Functional in-process role guards are not hostile-process filesystem security.
"""

import argparse
import json
import math
import platform
import resource
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from t004_dataset_fixture import (
    ROLES,
    artifact,
    decode,
    digest,
    encode,
    exclusive,
    load_artifact,
)
from t004_reference_solvers import heat_case, poisson_case, transport_case

_PERMITS = {}
KEYS = {
    "schema_id",
    "schema_version",
    "mode",
    "seed",
    "source",
    "groups",
    "views",
    "normalizers",
    "method_sha256",
    "freeze",
    "audit",
}


def role_for(base_id):
    value = int(digest(("t004-prototype:split:" + base_id).encode()), 16) % 80
    for role, end in zip(ROLES, (32, 40, 48, 56, 64, 72, 80)):
        if value < end:
            return role
    raise AssertionError("Role allocation")


def draw(base, key, lo, hi):
    width = hi - lo + 1
    counter = 0
    while True:
        value = int(
            digest(f"t004-prototype:parameters:{base}:{key}:{counter}".encode()), 16
        )
        if value < 2**256 - 2**256 % width:
            return (lo + value % width) / 1e6
        counter += 1


def identity(benchmark, p):
    active = (
        ("A", "beta", "c", "phase", "L", "gamma")
        if benchmark == "transport"
        else ("A", "beta", "kappa", "L", "b")
    )
    return digest(encode(dict(benchmark=benchmark, physical={k: p[k] for k in active})))


def sample(benchmark, index):
    base = f"development:{benchmark}:20261021:{index}"
    role = role_for(base)
    p = dict(
        A=draw(base, "A", 500000, 1500000),
        beta=draw(base, "beta", -250000, 250000),
        kappa=draw(base, "kappa", 10000, 100000)
        if benchmark == "heat"
        else draw(base, "kappa", 500000, 2000000),
        b=0.0,
        L=1.0,
        gamma=0.0,
        phase=draw(base, "phase", 0, 999999),
        c=draw(base, "speed", 500000, 1250000) * (-1 if index % 2 else 1),
    )
    if role == "final_ood_parameter":
        if benchmark == "poisson":
            p["kappa"] = (
                draw(base, "ood_kappa", 250000, 400000)
                if index % 2
                else draw(base, "ood_kappa", 2500000, 3000000)
            )
        elif benchmark == "heat":
            p["kappa"] = draw(base, "ood_kappa", 150000, 200000)
        else:
            p["c"] = draw(base, "ood_speed", 1500000, 2000000) * (
                -1 if index % 2 else 1
            )
    if role == "final_ood_condition":
        p["gamma" if benchmark == "transport" else "b"] = draw(
            base, "condition", 250000, 500000
        )
    if role == "final_ood_geometry":
        p["L"] = draw(base, "L", 1250000, 1500000)
    return dict(
        base_id=base,
        benchmark=benchmark,
        role=role,
        parameters=p,
        group_id=identity(benchmark, p),
    )


def select(benchmark, role):
    for index in range(2048):
        group = sample(benchmark, index)
        if group["role"] == role:
            return group
    raise RuntimeError("Bounded sampler search exhausted")


def plans():
    return [
        select(b, r)
        for b, r in (
            ("poisson", "train"),
            ("heat", "train"),
            ("transport", "train"),
            ("poisson", "validation"),
            ("heat", "calibration"),
            ("transport", "final_id"),
            ("heat", "final_ood_parameter"),
            ("poisson", "final_ood_condition"),
            ("poisson", "final_ood_geometry"),
        )
    ]


def validate(catalog):
    encode(catalog)  # Strict finite JSON primitives.
    if (
        type(catalog) is not dict
        or set(catalog) != KEYS
        or catalog["schema_id"] != "scientific-solvers.catalog-prototype"
        or type(catalog["schema_version"]) is not int
        or catalog["schema_version"] != 1
        or catalog["mode"] != "DEVELOPMENT_ONLY"
    ):
        raise ValueError("Prototype schema")
    if not 1 <= len(catalog["groups"]) <= 9 or not 1 <= len(catalog["views"]) <= 12:
        raise ValueError("Small batch cap")
    groups = {}
    physical_roles = {}
    for group in catalog["groups"]:
        if set(group) != {"base_id", "benchmark", "role", "parameters", "group_id"}:
            raise ValueError("Group schema")
        if group["role"] != role_for(group["base_id"]) or group["group_id"] != identity(
            group["benchmark"], group["parameters"]
        ):
            raise ValueError("Sampler/physical identity")
        if group["group_id"] in groups:
            raise ValueError("Duplicate physical group")
        groups[group["group_id"]] = group
        physical_roles[group["group_id"]] = group["role"]
    ids = set()
    for view in catalog["views"]:
        if set(view) != {
            "id",
            "group_id",
            "role",
            "canonical",
            "configuration",
            "input",
            "field",
            "report",
            "execution_status",
            "validation_status",
        }:
            raise ValueError("View schema")
        if view["id"] in ids:
            raise ValueError("Duplicate view")
        ids.add(view["id"])
        group = groups[view["group_id"]]
        if view["role"] != group["role"] or type(view["canonical"]) is not bool:
            raise ValueError("Mesh/window variant crosses split")
        if view["execution_status"] not in (
            "SUCCESS",
            "FAILED",
            "TIMED_OUT",
            "CANCELLED",
        ) or view["validation_status"] not in ("PASS", "FAIL", "UNVERIFIED"):
            raise ValueError("Statuses")
        if view["execution_status"] != "SUCCESS" and (
            view["field"] is not None or view["validation_status"] != "UNVERIFIED"
        ):
            raise ValueError("Failed execution cannot yield acceptable reference")
        if view["execution_status"] == "SUCCESS" and view["field"] is None:
            raise ValueError("Missing successful field")
    return groups


def runtime_inputs(catalog, root):
    validate(catalog)
    return [load_artifact(root, v["input"]) for v in catalog["views"]]


def frozen_payload(catalog):
    return digest(
        encode({k: v for k, v in catalog.items() if k not in ("freeze", "audit")})
    )


def offline_permit(catalog, root):
    validate(catalog)
    if catalog["freeze"] is None:
        raise PermissionError(
            "Final evaluation requires frozen method/normalization/manifest"
        )
    record = load_artifact(root, catalog["freeze"])
    if record["payload_sha256"] != frozen_payload(catalog):
        raise PermissionError("Frozen payload changed")
    token = object()
    _PERMITS[token] = record["payload_sha256"]
    return token


def read_label(catalog, root, view, purpose, permit=None):
    validate(catalog)
    registered = {v["id"]: v for v in catalog["views"]}
    if view.get("id") not in registered or view != registered[view["id"]]:
        raise PermissionError("View is not the registered catalog entry")
    role = view["role"]
    if purpose == "train":
        allowed = role == "train"
    elif purpose == "calibration":
        # Bind calibration to the same immutable method/normalization payload.
        offline_permit(catalog, root)
        allowed = (
            role == "calibration"
            and catalog["method_sha256"]
            == catalog["source"]["code"]["t004_reference_solvers.py"]
            and bool(catalog["normalizers"])
        )
    elif purpose == "evaluation":
        allowed = (
            role.startswith("final_")
            and permit in _PERMITS
            and _PERMITS[permit] == frozen_payload(catalog)
        )
    else:
        allowed = False
    if not allowed:
        raise PermissionError("Role/purpose or freeze violation")
    if view["execution_status"] != "SUCCESS" or view["validation_status"] != "PASS":
        raise ValueError("No usable reference label")
    catalog["audit"].append(dict(view_id=view["id"], purpose=purpose))
    return load_artifact(root, view["field"])


def moments(field):
    values = np.asarray(field["values"], dtype=float)
    if not field["times"]:
        values = values[None, :]
        weights = np.ones(1)
    else:
        t = np.asarray(field["times"])
        weights = np.zeros(len(t))
        weights[:-1] += np.diff(t) / 2
        weights[1:] += np.diff(t) / 2
        weights /= t[-1] - t[0]
    if field["representation"] == "FV-piecewise-constant":
        h = np.diff(field["edges"])
        volume = h.sum()
        means = values @ h / volume
        seconds = values**2 @ h / volume
    else:
        xy = np.asarray(field["coordinates"])
        tris = np.asarray(field["triangles"])
        a, b, c = xy[tris[:, 0]], xy[tris[:, 1]], xy[tris[:, 2]]
        area = (
            np.abs(
                (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            )
            / 2
        )
        u = values[:, tris]
        means = (u.sum(axis=2) / 3) @ area / area.sum()
        squares = (
            (u**2).sum(axis=2)
            + u[:, :, 0] * u[:, :, 1]
            + u[:, :, 0] * u[:, :, 2]
            + u[:, :, 1] * u[:, :, 2]
        )
        seconds = (squares / 6) @ area / area.sum()
    return float(weights @ means), float(weights @ seconds)


def fit_normalizer(catalog, root, benchmark):
    groups = validate(catalog)
    views = [
        v
        for v in catalog["views"]
        if v["role"] == "train"
        and v["canonical"]
        and groups[v["group_id"]]["benchmark"] == benchmark
    ]
    if not views or len({v["group_id"] for v in views}) != len(views):
        raise ValueError("One canonical training view per physical group required")
    stats = [moments(read_label(catalog, root, v, "train")) for v in views]
    mean = sum(m for m, _ in stats) / len(stats)
    second = sum(s for _, s in stats) / len(stats)
    variance = second - mean**2
    if variance < -1e-12:
        raise ValueError("Invalid training moments")
    scale = math.sqrt(max(variance, 0.0))
    keys = (
        ("A", "beta", "c", "phase", "L", "gamma")
        if benchmark == "transport"
        else ("A", "beta", "kappa", "L", "b")
    )
    parameter_channels = {}
    for key in keys:
        values = [groups[v["group_id"]]["parameters"][key] for v in views]
        center = math.fsum(values) / len(values)
        spread = math.sqrt(math.fsum((x - center) ** 2 for x in values) / len(values))
        parameter_channels[key] = dict(
            mean=center,
            scale=spread if spread > 1e-12 else 1.0,
            constant=spread <= 1e-12,
        )
    return dict(
        benchmark=benchmark,
        mean=mean,
        scale=scale if scale > 1e-12 else 1.0,
        constant=scale <= 1e-12,
        group_ids=sorted(v["group_id"] for v in views),
        fit_view_ids=[v["id"] for v in views],
        parameter_channels=parameter_channels,
        scope="equal physical-instance, physical-volume and trapezoidal time weights; training only",
    )


def run_solver(benchmark, p, config):
    if benchmark == "poisson":
        return poisson_case(p, n=config["n"])
    if benchmark == "heat":
        return heat_case(
            p, n=config["n"], steps=config["steps"], fail_step=config.get("fail_step")
        )
    return transport_case(p, n=config["n"])


def build(root, solver=run_solver):
    started = perf_counter()
    root.mkdir()
    code_names = (
        "t004_catalog_prototype.py",
        "t004_reference_solvers.py",
        "t004_dataset_fixture.py",
    )
    code = {}
    for name in code_names:
        raw = (Path(__file__).parent / name).read_bytes()
        exclusive(root / name, raw)
        code[name] = digest(raw)
    spec = {}
    for path in Path("docs/benchmarks").glob("*.md"):
        raw = path.read_bytes()
        exclusive(root / path.name, raw)
        spec[path.name] = digest(raw)
    catalog = dict(
        schema_id="scientific-solvers.catalog-prototype",
        schema_version=1,
        mode="DEVELOPMENT_ONLY",
        seed=20261021,
        source=dict(
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            dirty=bool(
                subprocess.check_output(["git", "status", "--porcelain"], text=True)
            ),
            code=code,
            spec=spec,
            python=platform.python_version(),
        ),
        groups=plans(),
        views=[],
        normalizers={},
        method_sha256=None,
        freeze=None,
        audit=[],
    )
    solver_seconds = 0.0
    for i, group in enumerate(catalog["groups"]):
        benchmark, p = group["benchmark"], group["parameters"]
        config = dict(n=1024 if benchmark == "transport" else 32, steps=512)
        if group["role"] == "final_ood_parameter":
            config = dict(n=16, steps=128, fail_step=65)
        variants = [
            (True, config, [0.0, 0.0625, 0.125, 0.25] if benchmark != "poisson" else [])
        ]
        if i == 0:
            variants.append((False, dict(n=16, steps=512), []))
        if i == 1:
            variants.append((False, config, [0.125, 0.25]))
        for canonical, configuration, times in variants:
            view_id = f"view-{len(catalog['views'])}"
            input_data = dict(
                benchmark=benchmark,
                parameters=p,
                configuration=configuration,
                times=times,
            )
            inp = artifact(root, view_id + "-input.json", input_data)
            before = perf_counter()
            report, field = solver(benchmark, p, configuration)
            solver_seconds += perf_counter() - before
            # Window views are derivatives; do not claim an independent physical sample.
            if field is not None and field["times"] and times != field["times"]:
                field = deepcopy(field)
                indices = [field["times"].index(t) for t in times]
                field["values"] = [field["values"][j] for j in indices]
                field["times"] = times
            status = report["status"]
            threshold = 0.01 if group["role"].startswith("final_ood") else 0.005
            metrics = [r["relative_l2"] for r in report.get("checkpoints", [])] or [
                report.get("relative_l2", float("inf"))
            ]
            validation = (
                "UNVERIFIED"
                if status != "SUCCESS"
                else ("PASS" if max(metrics) <= threshold else "FAIL")
            )
            report["reference_quality_threshold"] = threshold
            report["validation_status"] = validation
            ref = (
                artifact(root, view_id + "-field.json", field)
                if field is not None
                else None
            )
            rep = artifact(root, view_id + "-report.json", report)
            catalog["views"].append(
                dict(
                    id=view_id,
                    group_id=group["group_id"],
                    role=group["role"],
                    canonical=canonical,
                    configuration=configuration,
                    input=inp,
                    field=ref,
                    report=rep,
                    execution_status=status,
                    validation_status=validation,
                )
            )
    for benchmark in ("poisson", "heat", "transport"):
        catalog["normalizers"][benchmark] = artifact(
            root,
            f"normalization-{benchmark}.json",
            fit_normalizer(catalog, root, benchmark),
        )
    catalog["method_sha256"] = code["t004_reference_solvers.py"]
    catalog["freeze"] = artifact(
        root,
        "freeze.json",
        dict(
            payload_sha256=frozen_payload(catalog),
            method="classical-reference-prototype; no trained model",
        ),
    )
    permit = offline_permit(catalog, root)
    for view in catalog["views"]:
        if view["role"] == "calibration":
            read_label(catalog, root, view, "calibration")
        if view["role"].startswith("final_") and view["validation_status"] == "PASS":
            read_label(catalog, root, view, "evaluation", permit)
    runtime_inputs(catalog, root)
    validate(catalog)
    exclusive(root / "catalog.json", encode(catalog))
    recovered = decode((root / "catalog.json").read_bytes())
    verify(recovered, root)
    return catalog, dict(
        physical_groups=len(catalog["groups"]),
        attempted_views=len(catalog["views"]),
        execution_failures=sum(
            v["execution_status"] != "SUCCESS" for v in catalog["views"]
        ),
        quality_failures=sum(
            v["validation_status"] == "FAIL" for v in catalog["views"]
        ),
        solver_and_assessment_seconds=solver_seconds,
        end_to_end_seconds=perf_counter() - started,
        files=len(list(root.iterdir())),
        bytes_written=sum(p.stat().st_size for p in root.iterdir()),
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope="nine development groups, eleven views with actual reference solvers; not a full pool",
    )


def verify(catalog, root):
    validate(catalog)
    for name, h in {**catalog["source"]["code"], **catalog["source"]["spec"]}.items():
        if digest((root / name).read_bytes()) != h:
            raise ValueError("Source/spec hash")
    for view in catalog["views"]:
        query = load_artifact(root, view["input"])
        if identity(query["benchmark"], query["parameters"]) != view["group_id"]:
            raise ValueError("Physical identity mismatch")
        report = load_artifact(root, view["report"])
        if (
            report["status"] != view["execution_status"]
            or report["validation_status"] != view["validation_status"]
        ):
            raise ValueError("Report status mismatch")
        if view["field"] is not None:
            load_artifact(root, view["field"])
    for item in catalog["normalizers"].values():
        load_artifact(root, item)
    offline_permit(catalog, root)


def fake_solver(benchmark, p, config):
    # Test-only fields; unit tests never claim native numerical evidence.
    n = config["n"]
    if config.get("fail_step"):
        return dict(status="FAILED", message="TEST_STUB expected failure"), None
    times = [] if benchmark == "poisson" else [0.0, 0.0625, 0.125, 0.25]
    if benchmark == "transport":
        vals = [math.sin(2 * math.pi * (j + 0.5) / n) for j in range(n)]
        field = dict(
            representation="FV-piecewise-constant",
            edges=np.linspace(0, p["L"], n + 1).tolist(),
            times=times,
            values=[vals] * 4,
            dtype="float64",
        )
    else:
        coords = [[p["L"] * i / n, j / n] for j in range(n + 1) for i in range(n + 1)]
        tri = []
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                tri.extend([[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]])
        vals = [x + y for x, y in coords]
        field = dict(
            representation="P1-triangles",
            coordinates=coords,
            triangles=tri,
            times=times,
            values=[vals] * 4 if times else vals,
            dtype="float64",
        )
    return dict(status="SUCCESS", relative_l2=0.001, solver="TEST_STUB"), field


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "data"
        self.catalog, _ = build(self.root, solver=fake_solver)

    def test_deterministic_sampler_and_bytes(self):
        self.assertEqual(plans(), plans())
        other, _ = build(self.root.parent / "other", solver=fake_solver)
        self.assertEqual(self.catalog, other)

    def test_variants_cannot_cross_roles(self):
        for index, view in enumerate(self.catalog["views"]):
            if view["canonical"]:
                continue
            bad = deepcopy(self.catalog)
            bad["views"][index]["role"] = "final_id"
            with self.subTest(view=view["id"]), self.assertRaises(ValueError):
                validate(bad)
        group = self.catalog["groups"][0]
        p = dict(group["parameters"], n=64, times=[0.125])
        self.assertEqual(group["group_id"], identity(group["benchmark"], p))

    def test_train_normalization_excludes_variants_and_final(self):
        norm = fit_normalizer(self.catalog, self.root, "poisson")
        self.assertEqual(len(norm["group_ids"]), 1)
        self.assertEqual(len(norm["fit_view_ids"]), 1)
        final = next(v for v in self.catalog["views"] if v["role"] == "final_id")
        for purpose in ("train", "calibration", "runtime"):
            with self.assertRaises(PermissionError):
                read_label(self.catalog, self.root, final, purpose)

    def test_freeze_and_calibration_guards(self):
        final = next(v for v in self.catalog["views"] if v["role"] == "final_id")
        with self.assertRaises(PermissionError):
            read_label(self.catalog, self.root, final, "evaluation")
        forged = deepcopy(final)
        forged["role"] = "train"
        with self.assertRaises(PermissionError):
            read_label(self.catalog, self.root, forged, "train")
        permit = offline_permit(self.catalog, self.root)
        read_label(self.catalog, self.root, final, "evaluation", permit)
        bad = deepcopy(self.catalog)
        bad["method_sha256"] = "changed"
        with self.assertRaises(PermissionError):
            read_label(bad, self.root, final, "evaluation", permit)
        cal = next(v for v in self.catalog["views"] if v["role"] == "calibration")
        bad = deepcopy(self.catalog)
        bad["normalizers"] = {}
        with self.assertRaises(PermissionError):
            read_label(bad, self.root, cal, "calibration")
        for key in ("method_sha256", "freeze"):
            bad = deepcopy(self.catalog)
            bad[key] = None
            with self.subTest(key=key), self.assertRaises(PermissionError):
                read_label(bad, self.root, cal, "calibration")
        bad = deepcopy(self.catalog)
        bad["normalizers"]["poisson"]["sha256"] = "0" * 64
        with self.assertRaises(PermissionError):
            read_label(bad, self.root, cal, "calibration")

    def test_runtime_inputs_ignore_perturbed_final_labels(self):
        before = runtime_inputs(self.catalog, self.root)
        for view in self.catalog["views"]:
            if view["role"].startswith("final_") and view["field"]:
                (self.root / view["field"]["uri"]).write_bytes(b"changed hidden labels")
        self.assertEqual(before, runtime_inputs(self.catalog, self.root))

    def test_hash_failures_and_failed_reference(self):
        failed = next(
            v for v in self.catalog["views"] if v["execution_status"] == "FAILED"
        )
        self.assertIsNone(failed["field"])
        with self.assertRaises(ValueError):
            read_label(
                self.catalog,
                self.root,
                failed,
                "evaluation",
                offline_permit(self.catalog, self.root),
            )
        item = self.catalog["views"][0]["field"]
        (self.root / item["uri"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            verify(self.catalog, self.root)

    def test_schema_and_group_identity(self):
        for version in (True, 1.0, 2):
            bad = deepcopy(self.catalog)
            bad["schema_version"] = version
            with self.assertRaises(ValueError):
                validate(bad)
        bad = deepcopy(self.catalog)
        bad["groups"][0]["parameters"]["A"] += 0.1
        with self.assertRaises(ValueError):
            validate(bad)
        with self.assertRaises(FileExistsError):
            build(self.root, solver=fake_solver)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=[__file__], verbosity=2)
    elif args.output:
        _, report = build(args.output)
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        parser.error("--test or --output NEW_DIRECTORY required")
