"""Inventory license metadata and notice files for the T008 CPU reconstruction."""

import argparse
import hashlib
import json
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_notices(root):
    packages = []
    for path in sorted((root / "env/conda-meta").glob("*.json")):
        record = json.loads(path.read_bytes())
        cache = root / "conda-pkgs" / path.stem
        metadata = json.loads((cache / "info/index.json").read_bytes())
        identity = ("name", "version", "build")
        if any(record[key] != metadata[key] for key in identity):
            raise ValueError(f"Cached package differs from installed {path.stem}")
        licenses = cache / "info/licenses"
        packages.append(
            {
                **{key: record[key] for key in identity},
                "license": record.get("license"),
                "notice_sha256": {
                    p.relative_to(licenses).as_posix(): sha256(p)
                    for p in sorted(licenses.rglob("*"))
                    if p.is_file()
                },
            }
        )
    reviewed = json.loads((root / "native-transaction-review.json").read_bytes())
    expected = {(r["name"], r["version"], r["build"]) for r in reviewed["link"]}
    actual = {(r["name"], r["version"], r["build"]) for r in packages}
    if not expected or actual != expected or len(packages) != len(expected):
        raise ValueError("Native inventory differs from the reviewed transaction")
    return packages


def wheel_notices(root):
    installation = json.loads((root / "pip-installed.json").read_bytes())
    hashes = {
        row["download_info"]["archive_info"]["hashes"]["sha256"]
        for row in installation["install"]
    }
    packages = []
    for path in sorted((root / "wheels").glob("*.whl")):
        digest = sha256(path)
        if digest not in hashes:
            raise ValueError(f"Wheel differs from the installed artifact: {path.name}")
        hashes.remove(digest)
        with ZipFile(path) as wheel:
            (entry,) = (
                n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")
            )
            metadata = BytesParser().parsebytes(wheel.read(entry))
            notices = {}
            for name in metadata.get_all("License-File", []):
                content = wheel.read(f"{entry.rsplit('/', 1)[0]}/licenses/{name}")
                notices[name] = hashlib.sha256(content).hexdigest()
        packages.append(
            {
                "name": metadata["Name"],
                "version": metadata["Version"],
                "wheel_sha256": digest,
                "license_expression": metadata["License-Expression"],
                "notice_sha256": notices,
            }
        )
    if hashes or not packages:
        raise ValueError("Missing installed wheel artifacts")
    return packages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reconstruction_root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "conda": native_notices(args.reconstruction_root),
                "pip": wheel_notices(args.reconstruction_root),
            },
            sort_keys=True,
            indent=2,
        )
    )
