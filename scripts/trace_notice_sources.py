"""Trace the remaining archive notice questions to local files without installing them."""

import hashlib
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

BASE = Path(".local/t008-reconstruction-01")
STORE = Path(".local/study-notices-03")
ORIGINAL = Path("research/rehearsal/notices.json")
EXPECTED = "0e606ed6e33b2ca17e4d101ff9a029357945cd4f5b45c681d422960b564aa2cd"
PARENT = "info/recipe/parent/meta.yaml"
GCC = "lib/gcc/x86_64-conda-linux-gnu/16.2.0/include/"
HEADERS = {
    "libgcc-devel_linux-64": (GCC + "gcov.h", "GCC Runtime Library Exception"),
    "libstdcxx-devel_linux-64": (GCC + "c++/vector", "GCC Runtime Library Exception"),
    "libglu": ("include/GL/glu.h", "SGI FREE SOFTWARE LICENSE B"),
    "libptscotch": ("include/ptscotch.h", "CeCILL-C license"),
    "libsqlite": ("include/sqlite3.h", "The author disclaims copyright"),
    "utfcpp": ("include/utf8.h", "The copyright notices in the Software"),
}
FAMILIES = (
    ("libptscotch", "libscotch"),
    ("freetype", "libfreetype", "libfreetype6"),
    ("sqlite", "libsqlite"),
    (
        "conda-gcc-specs",
        "libgcc-devel_linux-64",
        "libgcc-ng",
        "libgfortran",
        "libsanitizer",
        "libstdcxx-devel_linux-64",
        "libstdcxx-ng",
        "libgcc",
        "libgfortran5",
        "libstdcxx",
        "gcc_impl_linux-64",
        "gcc",
    ),
)


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def checked(path: Path, expected: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular file {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed file {path.name}")
    return path


def conda_files(path: Path, wanted: set[str]) -> dict[str, bytes]:
    """Read only specific regular members of digest-verified archives."""
    found: dict[str, bytes] = {}
    with zipfile.ZipFile(path) as source:
        for prefix in ("info-", "pkg-"):
            if not any(k.startswith("info/") == (prefix == "info-") for k in wanted):
                continue
            (chunk,) = (
                i
                for i in source.infolist()
                if i.filename.startswith(prefix) and i.filename.endswith(".tar.zst")
            )
            with (
                source.open(chunk) as data,
                tarfile.open(fileobj=data, mode="r|zst") as tar,
            ):
                for m in tar:
                    if m.name not in wanted:
                        continue
                    if m.name in found or not m.isfile() or not 0 < m.size <= 4 * 2**20:
                        raise ValueError("Invalid archive member")
                    stream = tar.extractfile(m)
                    if stream is None:
                        raise ValueError("Missing member data")
                    found[m.name] = stream.read()
    if found.keys() != wanted:
        raise ValueError(f"Missing archive member in {path.name}")
    return found


def line(blob: bytes, marker: str) -> int:
    return next(i for i, s in enumerate(blob.splitlines(), 1) if marker.encode() in s)


def trace() -> dict[str, Any]:
    original = json.loads(checked(ORIGINAL, EXPECTED).read_bytes())
    components = checked(STORE / "components.json", original["components_sha256"])
    archives = json.loads(components.read_bytes())["archives"]
    names = set(original["no_notice_in_reviewed_locations"]) | set(
        original["missing_license_field"]
    )
    relatives = {n for family in FAMILIES for n in family}
    rows: dict[str, Any] = {}
    for r in archives:
        name = r["name"]
        if name not in names | relatives:
            continue
        if name in rows:
            raise ValueError("Ambiguous origin")
        fn = Path(unquote(urlsplit(r["url"]).path)).name
        notices = r["notices"] | r.get("prefix_supplements", {})
        for h in notices.values():
            checked(STORE / "texts" / (h + ".txt"), h)
        item: dict[str, Any] = {
            "version": r["version"],
            "archive_sha256": r["sha256"],
            "declared": r["license"],
            "archived_notices": notices,
            "original_gap": name in names,
        }
        rows[name] = item
        if name == "trove-classifiers":
            path = checked(BASE / "wheels" / fn, r["sha256"])
            ((entry, h),) = notices.items()
            with zipfile.ZipFile(path) as wheel:
                blob = wheel.read(entry)
            if digest(blob) != h:
                raise ValueError("Wheel notice changed")
            item["title_lines"] = [
                line(blob, "Apache License"),
                line(blob, "Version 2.0"),
            ]
            continue
        path = checked(BASE / "conda-pkgs" / fn, r["sha256"])
        keys = {"info/index.json", "info/paths.json"}
        if name in relatives:
            keys.add(PARENT)
        if name in HEADERS:
            keys.add(HEADERS[name][0])
        data = conda_files(path, keys)
        info = json.loads(data["info/index.json"])
        if any(info.get(k) != r[k] for k in ("name", "version", "build", "license")):
            raise ValueError("Component metadata changed")
        files = json.loads(data["info/paths.json"])["paths"]
        item["payload_members"] = len(files)
        if not files:
            item["depends"] = info["depends"]
        if name in relatives:
            item["recipe_sha256"] = digest(data[PARENT])
        if name == "libptscotch":
            item["parent_line"] = line(data[PARENT], "license: CECILL-C")
            item["sibling_dependency"] = next(
                s for s in info["depends"] if s.startswith("libscotch ")
            )
        if name in HEADERS:
            header, marker = HEADERS[name]
            h = digest(data[header])
            (declared,) = [v["sha256"] for v in files if v["_path"] == header]
            if h != declared:
                raise ValueError("Header and package manifest disagree")
            checked(BASE / "env" / header, h)
            item["header"] = {
                "path": header,
                "sha256": h,
                "first_marker_line": line(data[header], marker),
            }
    if rows.keys() != names | relatives or len(names) != 15:
        raise ValueError("Incomplete notice trace")
    for group in FAMILIES:
        if len({(rows[n]["version"], rows[n]["recipe_sha256"]) for n in group}) != 1:
            raise ValueError("Mismatched recipe or version")
    return {
        "scope": "Private component provenance only. No metadata amendment, license selection or permission.",
        "original_sha256": EXPECTED,
        "components_sha256": original["components_sha256"],
        "script_sha256": digest(Path(__file__).read_bytes()),
        "shared_parent_recipe": PARENT,
        "recipe_groups": FAMILIES,
        "sources": rows,
    }


if __name__ == "__main__":
    print(json.dumps(trace(), sort_keys=True, indent=2))
