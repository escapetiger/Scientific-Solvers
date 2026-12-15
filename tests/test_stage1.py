"""Role separation, membership, provenance and field integrity."""

from pathlib import Path

import pytest

from scientific_solvers import dataset as ds
from scientific_solvers.splits import PROTOCOL, proposed_groups
from scientific_solvers.stage1 import normalization, read_fields


def _fixture(root: Path, *, bad_groups: bool = False) -> tuple[str, Path]:
    directory = root / "transport/train"
    directory.mkdir(parents=True)
    groups = [g for g in proposed_groups("transport") if g["role"] == "train"]
    ids = sorted(ds.text(g["group_id"]) for g in groups)
    norm = {
        "fit_role": "train",
        "benchmark": "transport",
        "group_ids": ids,
        "membership_sha256": ds.digest(ds.encode(ids)),
    }
    ds.write_json(directory / "normalization.json", norm)
    field = {
        "representation": "FV-piecewise-constant",
        "dtype": "float64",
        "edges": [0.0, 0.5, 1.0],
        "times": ds.TIMES,
        "values": [[1.0, -1.0] for _ in ds.TIMES],
    }
    descriptors = [
        ds._artifact(directory, ds.text(g["group_id"]), field) for g in groups
    ]
    if bad_groups:
        groups[0]["role"] = "validation"
    index = {"groups": groups, "fields": descriptors, "protocol": PROTOCOL}
    ds.write_json(directory / "index.json", index)
    train = {
        "normalization_sha256": ds.digest(ds.encode(norm)),
        "index_sha256": ds.digest(ds.encode(index)),
    }
    complete = {
        "scope": "stage1",
        "families": {"transport": {"roles": {"train": train}}},
    }
    ds.write_json(root / "complete.json", complete)
    return ds.digest(ds.encode(complete)), directory / ds.text(descriptors[0]["uri"])


@pytest.mark.parametrize(
    "role",
    [
        "final_id",
        "final_ood_condition",
        "final_ood_parameter",
        "final_ood_geometry",
        "../train",
        "calibration",
    ],
)
def test_forbidden_roles_denied_before_io(tmp_path: Path, role: str) -> None:
    with pytest.raises(PermissionError):
        next(read_fields(tmp_path, "transport", role, complete_sha256="0" * 64))


def test_unrelated_selection_denied_before_io(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        next(
            read_fields(
                tmp_path,
                "transport",
                "calibration",
                complete_sha256="0" * 64,
                selection={"family": "heat", "dataset_sha256": "0" * 64},
            )
        )


def test_field_stream_is_detached_and_checked(tmp_path: Path) -> None:
    sha, field = _fixture(tmp_path)

    def first() -> tuple[ds.Record, ds.Record]:
        return next(read_fields(tmp_path, "transport", "train", complete_sha256=sha))

    group, sample = first()
    assert group == proposed_groups("transport")[0]
    group["role"] = "final_id"
    sample["times"] = []
    assert first()[1]["times"] == ds.TIMES
    assert first()[0]["role"] == "train"
    with pytest.raises(ValueError, match="Digest mismatch"):
        next(read_fields(tmp_path, "transport", "train", complete_sha256="0" * 64))
    field.write_bytes(b"{}")
    with pytest.raises(ValueError, match="size/hash"):
        first()
    field.unlink()
    field.symlink_to(tmp_path / "complete.json")
    with pytest.raises(ValueError, match="escapes"):
        first()
    (field.parent / "index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Digest mismatch"):
        first()
    (field.parent / "normalization.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Digest mismatch"):
        normalization(tmp_path, "transport", complete_sha256=sha)


def test_wrong_role_with_consistent_digests_is_refused(tmp_path: Path) -> None:
    sha, field = _fixture(tmp_path, bad_groups=True)
    with pytest.raises(ValueError, match="membership"):
        next(read_fields(tmp_path, "transport", "train", complete_sha256=sha))
    original = field.parent
    target = original.rename(tmp_path / "replacement")
    original.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Invalid dataset path"):
        next(read_fields(tmp_path, "transport", "train", complete_sha256=sha))


def test_interrupted_store_cannot_supply_a_label(tmp_path: Path) -> None:
    (tmp_path / "heat/train").mkdir(parents=True)
    with pytest.raises(ValueError, match="complete.json"):
        next(read_fields(tmp_path, "heat", "train", complete_sha256="0" * 64))
