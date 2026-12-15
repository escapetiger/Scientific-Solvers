"""Stand-alone, standard-library verification and private restore of a development kit."""

import argparse
import hashlib
import json
import re
import stat
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile, ZipInfo

INDEX = "INVENTORY.json"
FORMAT = "scientific-solvers-private-v1"
LIMIT = 12 * 2**30
MAX_FILES = 180000
MAX_MEMBER = 128 * 2**20
PARTS = {
    "A": "Python toolbox, wheel, tests, examples and replay utilities",
    "B": "Selected neural operators, training and preprocessing",
    "C": "Authorized benchmark fields, definitions and generators",
    "D": "Technical documentation, environment declarations, provenance and notices",
    "E": "Two interim reports, presentation notes and evidence records",
    "F": "English development research report, supporting results and scripts",
}


def fingerprint(source: Path) -> str:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected regular file {source.name}")
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed(name: str) -> None:
    path = PurePosixPath(name)
    if (
        not re.fullmatch(r"[A-Za-z0-9._/-]+", name)
        or path.is_absolute()
        or not path.parts
        or path.as_posix() != name
        or ".." in path.parts
        or any(
            part in {".git", ".env", "__pycache__"} or part.startswith("final_")
            for part in path.parts
        )
        or path.suffix.lower() in {".docx", ".pem", ".key", ".pfx", ".pyc"}
    ):
        raise ValueError("Unexpected kit path")
    top = path.parts[0]
    if top == ".local":
        if len(path.parts) < 3 or path.parts[1] not in (
            "s10-01",
            "s11-poisson-01",
            "s11-heat-01",
            "s11-transport-01",
            "study-main-01",
            "study-pilot-01",
        ):
            raise ValueError("Unexpected private member")
        tail = "/".join(path.parts[2:])
        if path.parts[1] == "s10-01" and not re.fullmatch(
            r"(?:(?:complete|sources|producers)|(?:poisson|heat|transport)/"
            r"(?:train/normalization|(?:train|validation|calibration)/"
            r"(?:index|[0-9a-f]{64}(?:-attempt-1)?)))\.json",
            tail,
        ):
            raise ValueError("Unexpected data member or role")
        if path.parts[1].startswith("s11-") and not re.fullmatch(
            r"selected\.pt|(?:configuration|example|probe|result|selection|wall)\.json",
            tail,
        ):
            raise ValueError("Unexpected training member")
    elif top not in {
        "src",
        "examples",
        "tools",
        "tests",
        "scripts",
        "docs",
        "research",
        "environments",
        "wheel",
        "third_party",
        ".github",
        ".gitignore",
        "README.md",
        "pyproject.toml",
        "AGENTS.md",
        "CLAUDE.md",
        INDEX,
    }:
        raise ValueError("Unexpected source root")


def _regular(entry: ZipInfo) -> None:
    allowed(entry.filename)
    if (
        entry.is_dir()
        or stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFREG
        or entry.flag_bits & 1
        or not 0 <= entry.file_size <= MAX_MEMBER
    ):
        raise ValueError("Non-regular, encrypted or oversized member")


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate inventory key")
    return result


def _load(archive: ZipFile) -> tuple[dict[str, Any], bytes]:
    entries = archive.infolist()
    if not 1 < len(entries) <= MAX_FILES or sum(e.file_size for e in entries) > LIMIT:
        raise ValueError("Unexpected kit size")
    paths = set()
    for entry in entries:
        _regular(entry)
        if entry.filename in paths:
            raise ValueError("Duplicate archive member")
        paths.add(entry.filename)
    if INDEX not in paths or any(
        str(p) in paths for k in paths for p in PurePosixPath(k).parents
    ):
        raise ValueError("Missing inventory or conflicting file and directory names")
    blob = archive.read(INDEX)
    data = json.loads(blob, object_pairs_hook=_unique)
    if (
        data.get("format") != FORMAT
        or data.get("parts") != PARTS
        or data.get("transfer_authorized") is not False
        or data.get("official_labels") is not False
        or data.get("client_witness") is not None
        or data.get("official_receipt") is not None
        or data.get("client") is not None
    ):
        raise ValueError("Unsupported kit scope")
    records = data["files"]
    if (
        len(records) + 1 != len(paths)
        or set(records) | {INDEX} != paths
        or INDEX in records
        or set(r["part"] for r in records.values()) != set(PARTS)
    ):
        raise ValueError("Incomplete six-part inventory")
    sizes: Counter[str] = Counter()
    origins: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for key, r in records.items():
        member = archive.getinfo(key)
        expected_mode = 0o700 if key == "tools/ss-os" else 0o600
        if (
            type(r["bytes"]) is not int
            or r["bytes"] != member.file_size
            or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
            or stat.S_IMODE(member.external_attr >> 16) != expected_mode
        ):
            raise ValueError("Member size, mode or digest format mismatch")
        sizes[r["part"]] += member.file_size
        origins[r["origin"]] += 1
        counts[r["part"]] += 1
    if (
        dict(sizes) != data["group_bytes"]
        or dict(counts) != data["group_files"]
        or dict(origins) != data["origin_counts"]
    ):
        raise ValueError("Inconsistent inventory totals")
    return records, blob


def empty_worker(name: str, body: bytes) -> str | None:
    """Keep the original empty worker directory for a pre-output interruption."""
    if not re.fullmatch(
        r"\.local/study-(?:main|pilot)-01/units/[0-9]{6}/receipt\.json", name
    ):
        return None
    record = json.loads(body)
    if record["artifacts"] != {}:
        return None
    if (
        record["worker_completed"] is not False
        or int(name.split("/")[-2]) != record["entry"]["unit"]
        or not record["rows"]
        or any(r["returned"] is not False for r in record["rows"])
    ):
        raise ValueError("An empty worker cannot have a returned measurement")
    return str(PurePosixPath(name).parent / "worker")


def verify_tree(
    root: Path, files: dict[str, Any], index: bytes, empty: set[str]
) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing restore directory")
    required = set(empty)
    for key in files:
        parent = key.rpartition("/")[0]
        while parent and parent not in required:
            required.add(parent)
            parent = parent.rpartition("/")[0]
    found = set()
    directories = set()
    for p in [root, *root.rglob("*")]:
        if p.is_symlink() or p.stat().st_mode & 0o077:
            raise ValueError("Unexpected link or public permissions")
        key = p.relative_to(root).as_posix()
        mode = stat.S_IMODE(p.stat().st_mode)
        if p.is_dir():
            if mode != 0o700:
                raise ValueError("Unexpected directory permissions")
            if p != root:
                directories.add(key)
            continue
        if mode != (0o700 if key == "tools/ss-os" else 0o600) or p.stat().st_nlink != 1:
            raise ValueError("Unexpected file permissions or hard link")
        if key == INDEX:
            if p.read_bytes() != index:
                raise ValueError("Restored inventory changed")
        elif key not in files or files[key]["sha256"] != fingerprint(p):
            raise ValueError("Unrecognized or changed restored member")
        found.add(key)
    if found != set(files) | {INDEX}:
        raise ValueError("Missing restored member")
    if directories != required:
        raise ValueError("Missing or unexpected directory")


def restore(
    archive: Path, expected: str, root: Path | None = None, *, check_tree: bool = False
) -> dict[str, object]:
    """Only materialize members after checking the separately supplied archive digest."""
    if fingerprint(archive) != expected:
        raise ValueError("Untrusted kit SHA256")
    if check_tree and root is None:
        raise ValueError("Provide the existing restored root")
    if root is not None and (root.is_symlink() or root.absolute() != root.resolve()):
        raise ValueError("Use a direct restore path without links")
    with ZipFile(archive) as source:
        files, index = _load(source)
        if root is not None and not check_tree:
            root.mkdir(mode=0o700)
            with (root / INDEX).open("xb") as stream:
                stream.write(index)
            (root / INDEX).chmod(0o600)
        counts = dict.fromkeys(PARTS, 0)
        empty: set[str] = set()
        total = 0
        for key, record in files.items():
            body = source.read(key)
            if hashlib.sha256(body).hexdigest() != record["sha256"]:
                raise ValueError("Damaged kit payload")
            if (worker := empty_worker(key, body)) is not None:
                empty.add(worker)
            if root is not None and not check_tree:
                path = root / key
                for directory in reversed(path.parents):
                    if directory != root and root in directory.parents:
                        directory.mkdir(mode=0o700, exist_ok=True)
                with path.open("xb") as file:
                    file.write(body)
                path.chmod(0o700 if key == "tools/ss-os" else 0o600)
            counts[record["part"]] += 1
            total += len(body)
        if empty and any(
            key.rpartition("/")[0] in empty or key in empty for key in files
        ):
            raise ValueError("Worker classified as empty has conflicting members")
    if root is not None:
        if not check_tree:
            for worker in empty:
                (root / worker).mkdir(mode=0o700)
        verify_tree(root, files, index, empty)
    return {
        "format": FORMAT,
        "archive_sha256": expected,
        "inventory_sha256": hashlib.sha256(index).hexdigest(),
        "files": len(files),
        "bytes": total,
        "parts": counts,
        "empty_workers": sorted(empty),
        "copy_verified": root is not None,
        "transfer_authorized": False,
        "client_witness": None,
        "official_labels": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--restore", type=Path)
    parser.add_argument(
        "--check-tree",
        action="store_true",
        help="Verify an existing restored tree without writing it.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            restore(
                args.archive, args.sha256, args.restore, check_tree=args.check_tree
            ),
            sort_keys=True,
        )
    )
