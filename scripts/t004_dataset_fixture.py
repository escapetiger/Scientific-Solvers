"""Eight DEVELOPMENT_ONLY analytic-label fixtures, never final benchmark data.

This separate, deliberately narrow fixture schema exercises proposed dataset
principles. It is not the full proposed catalog or an extension of run-v1.
Use --test for temporary-fixture tests; --output must name a NEW directory.
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROLES = (
    "train",
    "validation",
    "calibration",
    "final_id",
    "final_ood_parameter",
    "final_ood_condition",
    "final_ood_geometry",
)
ROOT_KEYS = {
    "schema_id",
    "schema_version",
    "mode",
    "seed",
    "source",
    "spec_hashes",
    "instances",
}
INSTANCE_KEYS = {
    "sample_id",
    "group_id",
    "role",
    "physical_id",
    "input_artifact",
    "reference_artifact",
    "execution_status",
    "validation_status",
    "message",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def finite_tree(value):
    if value is None or type(value) in (str, bool):
        return
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return
        except OverflowError:
            pass
        raise ValueError("Non-finite/overflowing number")
    if type(value) is list:
        for item in value:
            finite_tree(item)
        return
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            finite_tree(item)
        return
    raise ValueError("Non-JSON data")


def encode(value):
    finite_tree(value)
    return (
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def decode(data):
    def reject(token):
        raise ValueError("Invalid numeric token: " + token)

    value = json.loads(data, parse_constant=reject, object_pairs_hook=unique_pairs)
    finite_tree(value)
    return value


def exclusive(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def artifact(root, name, value):
    data = encode(value)
    exclusive(root / name, data)
    return dict(uri=name, sha256=digest(data), bytes=len(data))


def descriptor(value):
    if type(value) is not dict or set(value) != {"uri", "sha256", "bytes"}:
        raise ValueError("Artifact schema")
    if type(value["uri"]) is not str or not value["uri"]:
        raise ValueError("Artifact URI type")
    path = Path(value["uri"])
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
        raise ValueError("Unsafe artifact URI")
    h = value["sha256"]
    if (
        type(h) is not str
        or len(h) != 64
        or any(c not in "0123456789abcdef" for c in h)
    ):
        raise ValueError("Invalid hash")
    if type(value["bytes"]) is not int or value["bytes"] <= 0:
        raise ValueError("Invalid size")


def validate(catalog):
    finite_tree(catalog)
    if type(catalog) is not dict or set(catalog) != ROOT_KEYS:
        raise ValueError("Root schema")
    if (
        catalog["schema_id"] != "scientific-solvers.dataset-fixture"
        or type(catalog["schema_version"]) is not int
        or catalog["schema_version"] != 1
        or catalog["mode"] != "DEVELOPMENT_ONLY"
        or type(catalog["seed"]) is not int
        or catalog["seed"] < 0
    ):
        raise ValueError("Unsupported fixture schema/mode/seed")
    if type(catalog["source"]) is not dict or set(catalog["source"]) != {
        "revision",
        "dirty",
        "script_sha256",
        "python",
    }:
        raise ValueError("Source schema")
    if type(catalog["source"]["dirty"]) is not bool:
        raise ValueError("Dirty type")
    for key in ("revision", "script_sha256", "python"):
        if type(catalog["source"][key]) is not str or not catalog["source"][key]:
            raise ValueError("Source value")
    if type(catalog["spec_hashes"]) is not dict or not catalog["spec_hashes"]:
        raise ValueError("Spec identity")
    for name, h in catalog["spec_hashes"].items():
        descriptor(dict(uri=name, sha256=h, bytes=1))
    items = catalog["instances"]
    if type(items) is not list or not 1 <= len(items) <= 8:
        raise ValueError("Fixture size cap")
    ids, groups, physical = set(), {}, {}
    for row in items:
        if type(row) is not dict or set(row) != INSTANCE_KEYS:
            raise ValueError("Instance schema")
        for key in ("sample_id", "group_id", "physical_id", "message"):
            if type(row[key]) is not str or not row[key]:
                raise ValueError("Identity/message")
        if not row["sample_id"].startswith("development:") or row["sample_id"] in ids:
            raise ValueError("Duplicate/nondevelopment sample")
        ids.add(row["sample_id"])
        if row["role"] not in ROLES:
            raise ValueError("Role")
        for identity, seen in (
            (row["group_id"], groups),
            (row["physical_id"], physical),
        ):
            if identity in seen and seen[identity] != row["role"]:
                raise ValueError("Cross-role leakage")
            seen[identity] = row["role"]
        descriptor(row["input_artifact"])
        if row["execution_status"] not in (
            "SUCCESS",
            "FAILED",
            "TIMED_OUT",
            "CANCELLED",
        ):
            raise ValueError("Execution status")
        # This fixture generator certifies no independent reference accuracy.
        if row["validation_status"] != "UNVERIFIED":
            raise ValueError("Fixture is not an accuracy certificate")
        if row["execution_status"] == "SUCCESS":
            descriptor(row["reference_artifact"])
        elif row["reference_artifact"] is not None:
            raise ValueError("Failed generation has no final reference artifact")
    return catalog


def load_artifact(root, item):
    descriptor(item)
    path = (root / item["uri"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Escaping artifact/symlink")
    raw = path.read_bytes()
    if len(raw) != item["bytes"] or digest(raw) != item["sha256"]:
        raise ValueError("Hash/size mismatch")
    return decode(raw)


def field_shape(value, shape):
    if shape:
        return (
            type(value) is list
            and len(value) == shape[0]
            and all(field_shape(v, shape[1:]) for v in value)
        )
    return type(value) in (int, float) and math.isfinite(value)


def physical_identity(query_data):
    # Mesh levels and observation windows are derivatives of one physical instance.
    keys = (
        ("A", "beta", "c", "phase", "L")
        if query_data["benchmark"] == "transport"
        else ("A", "beta", "kappa", "L", "b")
    )
    return digest(
        encode(
            dict(
                benchmark=query_data["benchmark"],
                parameters={k: query_data["parameters"][k] for k in keys},
            )
        )
    )


def verify(catalog, root):
    validate(catalog)
    if (
        digest((root / "generator.py").read_bytes())
        != catalog["source"]["script_sha256"]
    ):
        raise ValueError("Generator hash mismatch")
    for name, h in catalog["spec_hashes"].items():
        if digest((root / name).read_bytes()) != h:
            raise ValueError("Specification hash mismatch")
    for row in catalog["instances"]:
        data = load_artifact(root, row["input_artifact"])
        if physical_identity(data) != row["physical_id"]:
            raise ValueError("Physical identity mismatch")
        if row["reference_artifact"] is not None:
            field = load_artifact(root, row["reference_artifact"])
            if (
                type(field) is not dict
                or set(field) != {"dtype", "shape", "values"}
                or field["dtype"] != "float64"
                or type(field["shape"]) is not list
                or not field["shape"]
                or any(type(n) is not int or n <= 0 for n in field["shape"])
                or not field_shape(field["values"], field["shape"])
            ):
                raise ValueError("Array representation/shape")


def runtime_inputs(catalog, root):
    validate(catalog)  # Deliberately does not open reference artifacts.
    return [load_artifact(root, row["input_artifact"]) for row in catalog["instances"]]


def require_role(catalog, ids, role):
    validate(catalog)
    selected = [r for r in catalog["instances"] if r["sample_id"] in ids]
    if (
        not selected
        or len(ids) != len(set(ids))
        or len(selected) != len(ids)
        or any(r["role"] != role for r in selected)
    ):
        raise ValueError("Disallowed role for fitting")
    return selected


def fit_amplitude_normalization(catalog, root, ids):
    rows = require_role(catalog, ids, "train")
    if any(row["execution_status"] != "SUCCESS" for row in rows):
        raise ValueError("Invalid/failed training fixture")
    values = [load_artifact(root, r["input_artifact"])["parameters"]["A"] for r in rows]
    mean = math.fsum(values) / len(values)
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / len(values))
    return dict(
        mean=mean,
        scale=std if std > 1e-12 else 1.0,
        constant=std <= 1e-12,
        fit_ids=sorted(ids),
    )


def draw(index, name, lo, hi):
    counter, width = 0, hi - lo + 1
    while True:
        payload = (
            f"t004-pilot-v1:parameters:development:20261021:{index}:{name}:{counter}"
        )
        value = int(digest(payload.encode()), 16)
        if value < 2**256 - (2**256 % width):
            return lo + value % width
        counter += 1


def query(index):
    p = dict(
        A=draw(index, "A", 500000, 1500000) / 1e6,
        beta=0.25,
        kappa=0.1,
        c=-1.0,
        phase=0.125,
        L=1.0,
        b=0.0,
        n=8,
    )
    kind = (
        "poisson",
        "heat",
        "transport",
        "heat",
        "poisson",
        "heat",
        "transport",
        "poisson",
    )[index]
    if kind == "poisson":
        p["kappa"] = 1.0
    if index == 4:
        p["kappa"] = 0.3
    if index == 5:
        p["b"] = 0.25
    if index == 6:
        p["L"] = 1.25
    if index == 7:
        p["kappa"] = 0.0  # Expected invalid-input failure, retained in catalog.
    return dict(
        benchmark=kind,
        parameters=p,
        times=[] if kind == "poisson" else [0.0, 0.0625, 0.125, 0.25],
    )


def labels(q):
    p, kind = q["parameters"], q["benchmark"]
    n, A, beta, L = p["n"], p["A"], p["beta"], p["L"]
    if p["kappa"] <= 0:
        raise ValueError("Nonpositive conductivity")
    if kind == "transport":

        def frame(t):
            return [
                A
                * (
                    math.sin(
                        2 * math.pi * ((j + 0.5) / n - p["c"] * t / L - p["phase"])
                    )
                    * math.sin(math.pi / n)
                    / (math.pi / n)
                    + beta
                    * math.sin(
                        4 * math.pi * ((j + 0.5) / n - p["c"] * t / L - p["phase"])
                    )
                    * math.sin(2 * math.pi / n)
                    / (2 * math.pi / n)
                )
                for j in range(n)
            ]

        values = [frame(t) for t in q["times"]]
        shape = [4, n]
    else:

        def frame(t):
            coefficients = (
                [A / p["kappa"], A * beta / p["kappa"]]
                if kind == "poisson"
                else [
                    A * math.exp(-p["kappa"] * math.pi**2 * (L**-2 + 1) * t),
                    A * beta * math.exp(-p["kappa"] * math.pi**2 * (4 * L**-2 + 1) * t),
                ]
            )
            return [
                p["b"]
                + (
                    coefficients[0] * math.sin(math.pi * i / n)
                    + coefficients[1] * math.sin(2 * math.pi * i / n)
                )
                * math.sin(math.pi * j / n)
                for j in range(n + 1)
                for i in range(n + 1)
            ]

        values = frame(0) if kind == "poisson" else [frame(t) for t in q["times"]]
        shape = [(n + 1) ** 2] if kind == "poisson" else [4, (n + 1) ** 2]
    return dict(dtype="float64", shape=shape, values=values)


def build(root):
    started = perf_counter()
    root.mkdir()  # Existing-path refusal, including partially written directories.
    exclusive(root / "generator.py", Path(__file__).read_bytes())
    for spec in Path("docs/benchmarks").glob("*.md"):
        exclusive(root / spec.name, spec.read_bytes())
    catalog = dict(
        schema_id="scientific-solvers.dataset-fixture",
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
            script_sha256=digest(Path(__file__).read_bytes()),
            python=platform.python_version(),
        ),
        spec_hashes={
            p.name: digest(p.read_bytes()) for p in Path("docs/benchmarks").glob("*.md")
        },
        instances=[],
    )
    for index in range(8):
        data = query(index)
        input_item = artifact(root, f"input-{index}.json", data)
        try:
            reference = artifact(root, f"reference-{index}.json", labels(data))
            status, message = (
                "SUCCESS",
                "Analytic fixture labels; accuracy not independently certified",
            )
        except ValueError as exc:
            reference, status, message = None, "FAILED", str(exc)
        catalog["instances"].append(
            dict(
                sample_id=f"development:{index}",
                group_id=f"development-group:{index}",
                physical_id=physical_identity(data),
                role=ROLES[index] if index < 7 else "train",
                input_artifact=input_item,
                reference_artifact=reference,
                execution_status=status,
                validation_status="UNVERIFIED",
                message=message,
            )
        )
    generation_io_seconds = perf_counter() - started
    check_started = perf_counter()
    validate(catalog)
    exclusive(root / "catalog.json", encode(catalog))
    recovered = decode((root / "catalog.json").read_bytes())
    verify(recovered, root)
    assert recovered == catalog
    return catalog, dict(
        instances=8,
        successful_label_generations=sum(
            r["execution_status"] == "SUCCESS" for r in catalog["instances"]
        ),
        failed_label_generations=sum(
            r["execution_status"] != "SUCCESS" for r in catalog["instances"]
        ),
        generation_hashing_io_seconds=generation_io_seconds,
        catalog_write_read_verify_seconds=perf_counter() - check_started,
        total_seconds=perf_counter() - started,
        files=sum(p.is_file() for p in root.iterdir()),
        bytes_written=sum(p.stat().st_size for p in root.iterdir()),
        scope="8 DEVELOPMENT_ONLY fixtures, not benchmark final memberships or solver throughput",
    )


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "fixture"
        self.catalog, _ = build(self.root)

    def test_roundtrip_and_deterministic_generation(self):
        other, _ = build(self.root.parent / "again")
        self.assertEqual(other, self.catalog)
        for path in self.root.iterdir():
            self.assertEqual(
                path.read_bytes(), (self.root.parent / "again" / path.name).read_bytes()
            )

    def test_schema_types_and_statuses(self):
        for key, value in (
            ("schema_version", True),
            ("schema_version", 1.0),
            ("schema_version", 2),
            ("mode", "FINAL"),
            ("extra", 0),
        ):
            bad = deepcopy(self.catalog)
            bad[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(bad)
        for status in ("SUCCESS", "FAILED", "TIMED_OUT", "CANCELLED"):
            bad = deepcopy(self.catalog)
            row = bad["instances"][0]
            row["execution_status"] = status
            if status != "SUCCESS":
                row["reference_artifact"] = None
            validate(bad)
        bad = deepcopy(self.catalog)
        bad["instances"][-1]["reference_artifact"] = bad["instances"][0][
            "reference_artifact"
        ]
        with self.assertRaises(ValueError):
            validate(bad)

    def test_nonfinite_duplicate_and_overflow_rejection(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                decode('{"x":' + token + "}")
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                encode({"x": [value]})
        with self.assertRaises(ValueError):
            decode('{"x":1,"x":2}')

    def test_leakage_and_duplicate_ids(self):
        for key in ("group_id", "physical_id", "sample_id"):
            bad = deepcopy(self.catalog)
            bad["instances"][1][key] = bad["instances"][0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(bad)
        derived = query(0)
        derived["parameters"]["n"] = 16
        derived["times"] = [0.125]
        self.assertEqual(physical_identity(derived), physical_identity(query(0)))
        bad = deepcopy(self.catalog)
        bad["instances"][1]["physical_id"] = physical_identity(derived)
        with self.assertRaises(ValueError):
            validate(bad)

    def test_hash_corruption_and_missing_artifact(self):
        item = self.catalog["instances"][0]["reference_artifact"]
        path = self.root / item["uri"]
        path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            verify(self.catalog, self.root)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.catalog, self.root)

    def test_provenance_hash_mismatch(self):
        (self.root / "generator.py").write_bytes(b"changed source")
        with self.assertRaises(ValueError):
            verify(self.catalog, self.root)

    def test_runtime_never_reads_labels_and_label_perturbation(self):
        before = runtime_inputs(self.catalog, self.root)
        original = load_artifact

        def guarded(root, item):
            if item["uri"].startswith("reference"):
                raise AssertionError("Reference read in runtime path")
            return original(root, item)

        for row in self.catalog["instances"]:
            if row["reference_artifact"]:
                (self.root / row["reference_artifact"]["uri"]).write_bytes(
                    b"perturbed held-out fixture labels"
                )
        with patch.dict(globals(), load_artifact=guarded):
            self.assertEqual(before, runtime_inputs(self.catalog, self.root))

    def test_training_calibration_role_guards(self):
        self.assertEqual(
            len(
                require_role(self.catalog, ["development:0", "development:7"], "train")
            ),
            2,
        )
        self.assertEqual(
            len(require_role(self.catalog, ["development:2"], "calibration")), 1
        )
        for role in ("train", "calibration"):
            with self.assertRaises(ValueError):
                require_role(self.catalog, ["development:3"], role)
        normalization = fit_amplitude_normalization(
            self.catalog, self.root, ["development:0"]
        )
        self.assertEqual(normalization["mean"], query(0)["parameters"]["A"])
        self.assertTrue(normalization["constant"])
        for ids in ([], ["development:3"], ["development:7"]):
            with self.assertRaises(ValueError):
                fit_amplitude_normalization(self.catalog, self.root, ids)

    def test_path_shape_and_existing_path_failures(self):
        bad = deepcopy(self.catalog)
        bad["instances"][0]["input_artifact"]["uri"] = "../outside"
        with self.assertRaises(ValueError):
            validate(bad)
        item = self.catalog["instances"][0]["reference_artifact"]
        data = load_artifact(self.root, item)
        data["shape"] = [2]
        (self.root / item["uri"]).unlink()
        self.catalog["instances"][0]["reference_artifact"] = artifact(
            self.root, item["uri"], data
        )
        with self.assertRaises(ValueError):
            verify(self.catalog, self.root)
        with self.assertRaises(FileExistsError):
            build(self.root)
        with self.assertRaises(FileExistsError):
            exclusive(self.root / "catalog.json", b"overwrite")

    def test_expected_generation_failure_and_io_error(self):
        row = self.catalog["instances"][-1]
        self.assertEqual(row["execution_status"], "FAILED")
        self.assertIsNone(row["reference_artifact"])
        bad = deepcopy(self.catalog)
        bad["instances"][-1]["validation_status"] = "PASS"
        with self.assertRaises(ValueError):
            validate(bad)
        with patch.object(Path, "open", side_effect=OSError("simulated write failure")):
            with self.assertRaises(OSError):
                artifact(self.root, "fail.json", {})
        self.assertFalse((self.root / "fail.json").exists())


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
        parser.error("Choose --test or --output NEW_DIRECTORY")
