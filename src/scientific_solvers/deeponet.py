"""Backend-free inputs for the bounded reference-coordinate Poisson DeepONet.

Solution describes U(xi,eta)=u(L*xi,eta), never unmarked physical rectangles.
All arrays returned here are detached tuples; native/tensor ownership stays at
explicit adapters. No reference solution or scientific framework is imported.
"""

import math
from copy import deepcopy
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.p1 import determinant, validate_field
from scientific_solvers.poisson import Solution

COORDINATE_FRAME = "reference-unit-square; physical=(L*xi,eta)"
SEED = 20261021


def transform_from_configuration(configuration: ds.Record) -> str:
    """Resolve versioned forcing scaling; absence preserves raw checkpoint behavior."""
    value = configuration.get("input_transform")
    if value is None:
        return "raw"
    for name, identifier, formula in (
        ("raw", "forcing-over-pi-squared", "f/pi^2"),
        ("conductivity", "forcing-over-pi-squared-conductivity", "f/(pi^2*kappa)"),
    ):
        if value == {"id": identifier, "version": 1, "formula": formula}:
            if type(ds.obj(value)["version"]) is int:
                return name
    raise ValueError("Unsupported input transform/version")


def sensors() -> tuple[tuple[float, float], ...]:
    """81 interior sensors, eta-major then xi-minor, independently of labels."""
    return tuple((i / 10, j / 10) for j in range(1, 10) for i in range(1, 10))


def physical_parameters(value: object) -> dict[str, float]:
    p = ds.obj(value, {"A", "beta", "kappa", "L", "b"})
    result = {k: ds.number(v) for k, v in p.items()}
    if min(result[k] for k in ("A", "kappa", "L")) <= 0:
        raise ValueError("Positive amplitude, conductivity and geometry required")
    return result


def forcing_sensors(parameters: dict[str, float]) -> tuple[float, ...]:
    """Return f(L*xi,eta)/pi^2 using prescribed forcing, never solution values."""
    p = physical_parameters(parameters)
    L = p["L"]
    return tuple(
        p["A"]
        * (
            (1 + L**-2) * math.sin(math.pi * x)
            + p["beta"] * (1 + 4 * L**-2) * math.sin(2 * math.pi * x)
        )
        * math.sin(math.pi * y)
        for x, y in sensors()
    )


def validate_normalization(value: object) -> ds.Record:
    norm = ds.obj(
        value,
        {
            "benchmark",
            "fit_role",
            "group_ids",
            "membership_sha256",
            "weighting",
            "field",
            "parameters",
        },
    )
    ds.encode(norm)
    if (
        norm["benchmark"] != "poisson"
        or norm["fit_role"] != "train"
        or not ds.items(norm["group_ids"])
    ):
        raise ValueError("Frozen Poisson training normalization required")
    if norm["membership_sha256"] != ds.digest(ds.encode(norm["group_ids"])):
        raise ValueError("Normalization membership hash mismatch")
    channels = [ds.obj(norm["field"]), *ds.obj(norm["parameters"]).values()]
    for channel in channels:
        c = ds.obj(channel, {"mean", "scale", "constant"})
        ds.number(c["mean"])
        if ds.number(c["scale"]) <= 0 or type(c["constant"]) is not bool:
            raise ValueError("Invalid normalization scale/flag")
        if c["constant"] and c["scale"] != 1:
            raise ValueError("Constant channels use scale one")
    ds.obj(norm["parameters"], {"A", "beta", "kappa", "L", "b"})
    return deepcopy(norm)


def branch_inputs(
    parameters: dict[str, float], normalization: ds.Record
) -> tuple[float, ...]:
    p = physical_parameters(parameters)
    norm = validate_normalization(normalization)
    channels = ds.obj(norm["parameters"])
    extra = tuple(
        (p[k] - ds.number(ds.obj(channels[k])["mean"]))
        / ds.number(ds.obj(channels[k])["scale"])
        for k in ("kappa", "L")
    )
    return (*forcing_sensors(p), *extra)


def frozen_plan() -> list[ds.Record]:
    """Materialize existing roles, skip T004's first used train/validation group."""
    pool = ds.sample_pool("poisson")
    train = [row for row in pool if row["role"] == "train"][1:9]
    validation = [row for row in pool if row["role"] == "validation"][1:5]
    return [
        {
            **row,
            "sample_id": ds.text(row["group_id"]) + "-canonical",
            "canonical": True,
            "times": [],
            "configurations": [{"n": 32}, {"n": 64}],
        }
        for row in train + validation
    ]


def reference_solution(value: object, length: float) -> Solution:
    """Copy physical label geometry into reference coordinates, retaining u values."""
    length = ds.number(length)
    if length <= 0:
        raise ValueError("Positive geometry scale required")
    field = ds.obj(
        value,
        {"coordinates", "triangles", "values", "representation", "dtype", "times"},
    )
    if (
        field["representation"] != "P1-triangles"
        or field["dtype"] != "float64"
        or field["times"] != []
    ):
        raise ValueError("Stationary float64 P1 field required")
    xy = tuple(
        tuple(ds.number(v) for v in ds.items(p)) for p in ds.items(field["coordinates"])
    )
    tris = tuple(
        tuple(ds.integer(v) for v in ds.items(t)) for t in ds.items(field["triangles"])
    )
    if any(len(p) != 2 for p in xy) or any(len(t) != 3 for t in tris):
        raise ValueError("Invalid P1 shape")
    solution = Solution(
        tuple((p[0] / length, p[1]) for p in xy),
        tuple(ds.number(v) for v in ds.items(field["values"])),
        tuple((t[0], t[1], t[2]) for t in tris),
    )
    validate_field(solution)
    return solution


def field_record(solution: Solution) -> ds.Record:
    validate_field(solution)
    return {
        "coordinates": [list(p) for p in solution.coordinates],
        "triangles": [list(t) for t in solution.triangles],
        "values": list(solution.values),
        "representation": "P1-triangles",
        "dtype": "float64",
        "times": [],
    }


def cell_weights(solution: Solution, length: float) -> tuple[float, ...]:
    validate_field(solution)
    length = ds.number(length)
    if length <= 0:
        raise ValueError("Positive physical scale required")
    return tuple(
        length * abs(determinant(solution.coordinates, t)) / 2
        for t in solution.triangles
    )


def p1_squared_integral(
    values: list[float], geometry: Solution, length: float
) -> float:
    """Exact physical integral of the squared P1 interpolant (not nodal MSE)."""
    areas = cell_weights(geometry, length)
    if len(values) != len(geometry.values):
        raise ValueError("Mismatched P1 values")
    for v in values:
        ds.number(v)
    try:
        result = math.fsum(
            area * (a * a + b * b + c * c + a * b + a * c + b * c) / 6
            for area, (a, b, c) in (
                (area, tuple(values[i] for i in tri))
                for area, tri in zip(areas, geometry.triangles)
            )
        )
    except OverflowError as exc:
        raise ValueError("Integrated square overflow") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError("Invalid integrated square")
    return result


def load_experiment(
    root: Path, membership_path: Path
) -> tuple[list[ds.Record], list[Solution], ds.Record]:
    """Only the frozen 8/4 catalog is admitted, before reference artifacts open.

    No calibration/final/OOD catalog is accepted by this training boundary.
    Qualified labels are obtained exclusively through role-limited readers.
    """
    frozen = ds.obj(
        ds.decode(membership_path.read_bytes()), {"schema_id", "schema_version", "plan"}
    )
    if (
        frozen["schema_id"] != "scientific-solvers.t005-memberships"
        or type(frozen["schema_version"]) is not int
        or frozen["schema_version"] != 1
        or frozen["plan"] != frozen_plan()
    ):
        raise ValueError("Frozen experiment memberships differ")
    catalog = ds.validate_catalog(ds.decode((root / "catalog.json").read_bytes()))
    rows = ds.rows(catalog["instances"])
    if len(rows) != 12 or any(
        r["role"] not in ("train", "validation")
        or r["benchmark"] != "poisson"
        or not r["canonical"]
        for r in rows
    ):
        raise PermissionError(
            "Only the frozen 8-train/4-validation development catalog is allowed"
        )
    keys = set(frozen_plan()[0])
    if [{k: r[k] for k in keys} for r in rows] != frozen_plan():
        raise ValueError("Catalog differs from frozen plan")
    if any(r["label_status"] != "QUALIFIED" for r in rows):
        raise ValueError("All twelve requested labels must qualify; no replacement")
    norm = validate_normalization(
        ds.load_artifact(root, ds.obj(ds.obj(catalog["normalization"])["poisson"]))
    )
    if norm["group_ids"] != sorted(
        ds.text(r["group_id"]) for r in rows if r["role"] == "train"
    ):
        raise ValueError("Normalizer uses different training groups")
    readers = {role: ds.DatasetReader(root, role) for role in ("train", "validation")}
    labels = [
        reference_solution(
            readers[ds.text(r["role"])].label(ds.text(r["sample_id"])),
            ds.parameters(r)["L"],
        )
        for r in rows
    ]
    if any(
        s.coordinates != labels[0].coordinates or s.triangles != labels[0].triangles
        for s in labels
    ):
        raise ValueError(
            "First full-batch experiment requires shared geometry; no hidden resampling"
        )
    if any(ds.parameters(r)["L"] != 1 or ds.parameters(r)["b"] != 0 for r in rows):
        raise ValueError("First experiment is ID unit-square only")
    return rows, labels, norm
