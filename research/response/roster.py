"""Generate new, disjoint development inputs using only the archived metadata sampler."""

from pathlib import Path

from scientific_solvers.development import PROFILES, _prior, groups
from scientific_solvers.splits import _parameters
from scientific_solvers.strategy import in_domain

from scientific_solvers import dataset as ds

SIZES = dict(train=128, validation=32, calibration=64, pilot=8)
SIZES.update({"confirm-1": 64, "replicate-1": 64})


def draw(key, family, profile, i):
    p = _parameters(family, "final_" + profile, i, f"{key}:{family}:{profile}:{i}")
    uid = ds.physical_id(family, p)
    if in_domain(family, p) != (profile == "id"):
        raise ValueError("Invalid population")
    return dict(family=family, profile=profile, index=i, group=uid, parameters=p)


def roster():
    seen = set(_prior())
    for purpose in ("integration", "rehearsal"):
        seen.update(str(g["group_id"]) for g in groups(purpose))
    for f in ds.BENCHMARKS:
        for profile in PROFILES:
            seen.update(
                draw("accuracy-20261218", f, profile, i)["group"] for i in range(64)
            )
    for split, count in SIZES.items():
        profiles = (
            ("id",) if split in ("train", "validation", "calibration") else PROFILES
        )
        for f in ds.BENCHMARKS:
            for profile in profiles:
                for i in range(count):
                    row = draw("response-20261221:" + split, f, profile, i)
                    uid = row["group"]
                    if uid in seen:
                        raise ValueError(f"Overlap in {split}")
                    seen.add(uid)
                    yield dict(row, split=split)


def write(root):
    data = list(roster())
    root.mkdir()
    for split in SIZES:
        rows = [r for r in data if r["split"] == split]
        raw = ds.encode(rows)
        print(split, len(rows), ds.digest(raw))
        (root / f"{split}.json").write_bytes(raw)
    print("Physical groups", len(data), "unique", len(set(r["group"] for r in data)))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output)
