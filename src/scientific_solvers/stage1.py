"""Role-specific readers for the Stage 1 physical field format."""

from collections.abc import Iterator
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.splits import PROTOCOL, proposed_groups


def _read(directory: Path, name: str, expected: object) -> ds.Record:
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid dataset path for {name}")
    raw = path.read_bytes()
    if ds.digest(raw) != expected:
        raise ValueError(f"Digest mismatch for {name}")
    return ds.obj(ds.decode(raw))


def _directory(root: Path, family: str, role: str) -> Path:
    if family not in ds.BENCHMARKS:
        raise ValueError("Invalid benchmark family")
    directory = root / family / role
    if directory.resolve() != root.resolve() / family / role:
        raise ValueError("Invalid dataset path")
    return directory


def _roles(root: Path, family: str, complete_sha256: str) -> ds.Record:
    complete = _read(root, "complete.json", complete_sha256)
    if complete["scope"] != "stage1":
        raise ValueError("Incomplete Stage 1 dataset")
    return ds.obj(ds.obj(ds.obj(complete["families"])[family])["roles"])


def normalization(root: Path, family: str, *, complete_sha256: str) -> ds.Record:
    """Load frozen train statistics with their exact membership and source digest."""
    directory = _directory(root, family, "train")
    train = ds.obj(_roles(root, family, complete_sha256)["train"])
    norm = _read(directory, "normalization.json", train["normalization_sha256"])
    ids = sorted(
        ds.text(g["group_id"]) for g in proposed_groups(family) if g["role"] == "train"
    )
    if (
        norm["fit_role"] != "train"
        or norm["benchmark"] != family
        or norm["group_ids"] != ids
        or norm["membership_sha256"] != ds.digest(ds.encode(ids))
    ):
        raise ValueError("Invalid normalization membership")
    return norm


def read_fields(
    root: Path,
    family: str,
    role: str,
    *,
    complete_sha256: str,
    selection: ds.Record | None = None,
) -> Iterator[tuple[ds.Record, ds.Record]]:
    """Yield physical groups and detached binary64 CPU fields for a single role.

    Use a trusted completion digest. Calibration requires a recorded model and
    selection criterion bound to these data. Final labels have no development
    reader. Restricted runtime processes have no reference store mounted.
    """
    if role not in ("train", "validation", "calibration"):
        raise PermissionError("No final references in the development reader")
    if role == "calibration":
        if (
            not selection
            or selection.get("dataset_sha256") != complete_sha256
            or selection.get("family") != family
        ):
            raise PermissionError("Missing or unrelated selection freeze")
        ds._hash(selection.get("model_sha256"))
        ds._hash(selection.get("criterion_sha256"))
    directory = _directory(root, family, role)
    normalization(root, family, complete_sha256=complete_sha256)
    summary = ds.obj(_roles(root, family, complete_sha256)[role])
    record = _read(directory, "index.json", summary["index_sha256"])
    ds.obj(record, {"protocol", "groups", "fields"})
    expected = [r for r in proposed_groups(family) if r["role"] == role]
    if record["protocol"] != PROTOCOL or record["groups"] != expected:
        raise ValueError("Unexpected Stage 1 membership")
    descriptors = ds.rows(record["fields"])
    if [r["id"] for r in descriptors] != [r["group_id"] for r in expected]:
        raise ValueError("Field order or membership mismatch")
    times: list[object] = [] if family == "poisson" else list(ds.TIMES)
    for group, descriptor in zip(expected, descriptors, strict=True):
        if descriptor["uri"] != f"{group['group_id']}.json":
            raise ValueError("Unexpected field path")
        field = ds.load_artifact(directory, descriptor)
        yield group, ds._field(field, family, times, ds.parameters(group)["L"])
