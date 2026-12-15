"""Assemble a private, content-addressed, six-part kit. Never send or publish it."""

import argparse
import hashlib
import re
import stat
import subprocess
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from scientific_solvers import dataset as ds
from study.driver import verify_unit
from study.isolated import check_path
from study.protocol import private_root, sha, verify
from study.resources import DATA, inventory
from study.review import BASE, REGISTER
from study.review import record as review_record
from study.sandbox import read, request
from study.unpack_kit import FORMAT, INDEX, LIMIT, MAX_FILES, MAX_MEMBER, PARTS, allowed
from study.wheel import payload

type Entry = tuple[str, Path, str, str, str | None]
TEXT = {
    ".txt",
    ".yml",
    ".md",
    ".py",
    ".toml",
    ".json",
    ".jsonl",
    ".csv",
    ".html",
    ".js",
    ".log",
    ".start",
    ".end",
    "",
    "gitignore",
}
BINARY = {".zst", ".pt", ".whl", ".png", ".pdf"}
CREDENTIAL = re.compile(
    rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|"
    rb"(?:gh[pousr]_[a-zA-Z0-9]{32,}|github_pat_[a-zA-Z0-9_]{40,}|sk-(?:proj-)?[a-zA-Z0-9_-]{32,})|"
    rb"(?:AKIA|ASIA)[A-Z0-9]{16}\b|https?://[^/\s:@]+:[^/\s@]+@|"
    rb"(?:/home|/Users)/[a-zA-Z0-9_.-]+/|"
    rb"(?i:(?:password|access_token|secret_key|api_key)\s*[:=]\s*['\x22]?[a-zA-Z0-9._+/=-]{12,})"
)
STATIC = {
    "docs": {".md", ".json", ".html", ".pdf"},
    "research": {".json", ".md", ".toml", ".csv", ".png"},
    "examples": {".py", ".json"},
    "tests": {".py"},
    "src": {".py"},
    "scripts": {".py"},
    "tools": {".py", ".html", ".js", ".md"},
    "environments": {".txt", ".yml"},
}


def scan(name: str, body: bytes) -> None:
    allowed(name)
    if len(body) > MAX_MEMBER:
        raise ValueError(f"Oversized member {name}")
    if Path(name).suffix in BINARY:
        return
    if Path(name).suffix not in TEXT or b"\x00" in body:
        raise ValueError(f"Unreviewed member type for {name}")
    if CREDENTIAL.search(body):
        raise ValueError(f"Review possible sensitive data in {name}")


def _source_part(name: str) -> str:
    if name.startswith(
        (
            "docs/reports/interim-",
            "docs/reports/stage1-review",
            "docs/reports/stage2-review",
            "research/contracts/interim-",
            "research/evidence/S16/",
            "research/evidence/S24/",
            "scripts/stage2_review.py",
        )
    ):
        return "E"
    if name.startswith(
        (
            "research/rehearsal/",
            "docs/reports/final-research",
            "docs/reports/study-explorer",
            "docs/reports/reproduction",
            "docs/development/rehearsal-",
            "docs/development/research-matrix",
            "tools/study/figures",
            "tools/study/statistics",
            "tools/study/supplement",
            "tools/study/charges",
            "tools/study/evaluate",
            "tools/study/audit",
            "tools/study/crosscheck",
            "tools/study/dispatch_audit",
            "tools/study/reconcile",
            "tools/study/export",
            "tools/study/explorer",
            "tools/study/fields",
            "tools/study/report",
            "tools/study/manuscript",
        )
    ):
        return "F"
    if name.startswith(
        (
            "scripts/stage1_train",
            "scripts/stage1_trial",
            "research/contracts/stage1-models",
            "research/evidence/S11/",
            "scripts/t005_",
            "scripts/replay_poisson_training",
        )
    ):
        return "B"
    if name.startswith(
        (
            "docs/benchmarks/",
            "docs/project/benchmark-cards",
            "docs/project/sampling-plan",
            "research/evidence/S10/",
            "scripts/t004_",
            "scripts/stage1_datasets",
            "research/contracts/stage1-datasets",
        )
    ):
        return "C"
    if name.startswith(
        (
            "src/",
            "tests/",
            "examples/",
            "tools/",
            "scripts/",
            "pyproject.toml",
            ".github/",
        )
    ):
        return "A"
    return "D"


def _checkout(base: str) -> Iterator[Entry]:
    entries = subprocess.check_output(["git", "ls-tree", "-r", "-z", base])
    original = {}
    for record in entries.split(b"\x00"):
        if record:
            info, raw_name = record.split(b"\t", 1)
            original[raw_name.decode()] = info.split()[2].decode()
    files = [
        Path(n)
        for n in (
            "README.md",
            "pyproject.toml",
            ".gitignore",
            "AGENTS.md",
            "CLAUDE.md",
            ".github/workflows/ci.yml",
            "tools/ss-os",
        )
    ]
    for directory, suffixes in STATIC.items():
        for path in Path(directory).rglob("*"):
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.is_symlink():
                raise ValueError("Symlink in checkout inventory")
            if path.is_file() and path.suffix in suffixes:
                files.append(path)
            elif path.is_file() and path != Path("tools/ss-os"):
                raise ValueError("Unexpected source file " + str(path))
    for path in sorted(files):
        name = str(path)
        data = check_path(path).read_bytes()
        origin = "new working file"
        if name in original:
            blob = hashlib.sha1(
                b"blob " + str(len(data)).encode() + b"\x00" + data,
                usedforsecurity=False,
            ).hexdigest()
            origin = (
                "unchanged from base"
                if blob == original[name]
                else "modified from base"
            )
        yield name, path, _source_part(name), origin, ds.digest(data)


def _resources() -> Iterator[Entry]:
    files, _ = inventory()
    for path, digest in sorted(files.items()):
        data = path.is_relative_to(DATA)
        yield (
            str(path),
            path,
            "C" if data else "B",
            "S10 approved roles" if data else "S11 selected bundle",
            digest,
        )


def _notices(folder: Path) -> Iterator[Entry]:
    record = read(folder / "summary.json")
    components = read(folder / "components.json")
    if record["components_sha256"] != sha(folder / "components.json") or record[
        "script_sha256"
    ] != sha(Path("tools/study/notices.py")):
        raise ValueError("Unverified notice index")
    sources: set[str] = set()
    for row in ds.rows(components["archives"]) + ds.rows(components["development"]):
        for key in ("notices", "prefix_supplements"):
            sources.update(ds._hash(h) for h in ds.obj(row.get(key, {})).values())
    if (
        len(sources) != record["notice_blobs"]
        or len(ds.rows(components["archives"])) != 432
    ):
        raise ValueError("Incomplete dependency inventory")
    for filename in ("summary.json", "components.json"):
        yield (
            "third_party/" + filename,
            folder / filename,
            "D",
            "local archive inventory",
            sha(folder / filename),
        )
    for digest in sorted(sources):
        name = "texts/" + digest + ".txt"
        yield "third_party/" + name, folder / name, "D", "third-party notice", digest


def _wheel(folder: Path) -> Iterator[Entry]:
    report = read(folder / "build.json")
    for name, value in ds.obj(report["sources"]).items():
        if sha(check_path(Path(name))) != value:
            raise ValueError(f"Wheel build is stale for {name}")
    wheel = folder / "dist" / ds.text(report["wheel"])
    if sha(wheel) != report["sha256"] or report["byte_identical"] is not True:
        raise ValueError("Wrong wheel")
    payload(wheel)
    for path in (wheel, folder / "build.json"):
        yield "wheel/" + path.name, path, "A", "read-only CPU build", sha(path)


def _study(source: Path, digest: str) -> Iterator[Entry]:
    header, groups, plan = verify(source, digest, host_required=False)
    members = {r["group_id"]: r for r in groups}
    pilot = header["scope"] == "pilot"
    folder = source / ("assessed" if pilot else "assessment")
    closed = read(source / "completed.json")
    check = read(folder / "independent.json")
    inputs = read(folder / "assessment.json")
    if (
        check["freeze_sha256"] != digest
        or check["summary_sha256"] != sha(folder / "summary.json")
        or check["head_sha256"] != closed["head_sha256"]
        or check["attempts"] != header["attempts"]
        or inputs["observations_sha256"] != sha(folder / "observations.jsonl")
        or inputs["completed_sha256"] != sha(source / "completed.json")
        or inputs["freeze_sha256"] != digest
        or check["grade_mismatches"] != 0
    ):
        raise ValueError("Missing or unreconciled study evidence")
    if not pilot:
        index = read(Path("research/rehearsal/results/index.json"))
        if (
            index["summary_sha256"] != check["summary_sha256"]
            or index["freeze_sha256"] != digest
        ):
            raise ValueError("Summary drift")
        for name, value in ds.obj(index["files"]).items():
            if (
                Path(name).name != name
                or sha(Path("research/rehearsal/results", name)) != value
            ):
                raise ValueError("Changed study export")
        viewer = source / "fields"
        manifest = read(viewer / "manifest.json")
        if (
            manifest["freeze_sha256"] != digest
            or manifest["summary_sha256"] != check["summary_sha256"]
            or manifest["observations_sha256"] != inputs["observations_sha256"]
            or manifest["scope"] != "development"
            or manifest["groups"] != header["groups"]
            or sha(viewer / "index.html") != manifest["page_sha256"]
            or ds.obj(manifest["software"])
            != {
                k: sha(Path(__file__).with_name(k))
                for k in ("fields.js", "fields.html", "fields.py")
            }
        ):
            raise ValueError("Field demonstration does not match the study")
        for item in ("index.html", "manifest.json"):
            path = viewer / item
            yield str(path), path, "F", "private field demonstration", sha(path)
    for item in ("freeze.json", "groups.json", "plan.json", "completed.json"):
        path = source / item
        yield str(path), path, "F", "study design and receipts", sha(path)
    for item in (
        "summary.json",
        "assessment.json",
        "observations.jsonl",
        "independent.json",
    ):
        path = folder / item
        yield str(path), path, "F", "offline analysis", sha(path)
    previous = digest
    for i, entry in enumerate(plan):
        directory = source / "units" / str(i).zfill(6)
        g = members[entry["group"]]
        fault = entry["intervention"]
        ask = request(
            g, ds.text(entry["method"]), None if fault is None else ds.text(fault)
        )
        previous, receipt = verify_unit(directory, entry, ask, previous)
        intent = directory / "intent.json"
        if intent.exists():
            if read(intent)["entry"] != entry:
                raise ValueError("Worker intent drift")
            yield str(intent), intent, "F", "study intent", sha(intent)
        record = directory / "receipt.json"
        yield str(record), record, "F", "study receipt", previous
        for key, value in ds.obj(receipt["artifacts"]).items():
            if not re.fullmatch(
                r"(?:(?:cold|warm-[123]|stress)\.(?:start|end|json\.zst)|(?:provider|done)\.json|worker\.log)",
                key,
            ):
                raise ValueError("Unreviewed worker output")
            path = directory / "worker" / key
            yield str(path), path, "F", "development observation", ds._hash(value)
    if previous != closed["head_sha256"]:
        raise ValueError("Evidence chain lost")


def _member(archive: ZipFile, name: str, raw: bytes) -> None:
    scan(name, raw)
    info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    mode = 0o700 if name == "tools/ss-os" else 0o600
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | mode) << 16
    store = Path(name).suffix in BINARY or len(raw) < 220
    archive.writestr(
        info,
        raw,
        compress_type=ZIP_STORED if store else ZIP_DEFLATED,
        compresslevel=None if store else 4,
    )


def write(destination: Path, entries: Iterator[Entry], details: ds.Record) -> ds.Record:
    """Close the inventory only after every source and expected digest is checked."""
    files: dict[str, ds.Record] = {}
    origins: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    total = 0
    destination.mkdir(mode=0o700)
    path = destination / "scientific-solvers-private.zip"
    with ZipFile(path, "x", allowZip64=True) as archive:
        for name, src, part, origin, expected in entries:
            if name in files or name == INDEX or part not in PARTS:
                raise ValueError("Ambiguous kit file")
            if src.is_symlink() or src.stat().st_size > MAX_MEMBER:
                raise ValueError("Invalid source type or size")
            raw = check_path(src).read_bytes()
            digest = ds.digest(raw)
            if expected is not None and digest != expected:
                raise ValueError("Input changed during packaging for " + name)
            total += len(raw)
            if total > LIMIT or len(files) + 2 > MAX_FILES:
                raise ValueError("Kit budget exceeded")
            _member(archive, name, raw)
            counts[part] += 1
            sizes[part] += len(raw)
            origins[origin] += 1
            files[name] = {
                "part": part,
                "bytes": len(raw),
                "sha256": digest,
                "origin": origin,
            }
            if len(files) % 25000 == 0:
                print(len(files), "files packaged", total, "payload bytes", flush=True)
        if set(counts) != set(PARTS):
            raise ValueError("Missing deliverable category")
        metadata: ds.Record = {
            **details,
            "format": FORMAT,
            "parts": PARTS,
            "transfer_authorized": False,
            "official_labels": False,
            "client_witness": None,
            "official_receipt": None,
            "origin_counts": dict(origins),
            "group_files": dict(counts),
            "group_bytes": dict(sizes),
            "rights": "Open. File origin and license information do not establish ownership, consent or redistribution authority.",
            "exclusions": [
                "client source document",
                "sealed test fields",
                "local environments",
                "binary dependencies",
                "raw environment exports",
                "credentials",
                ".git",
            ],
        }
        blob = ds.encode({**metadata, "files": files})
        if total + len(blob) > LIMIT:
            raise ValueError("Inventory exceeds remaining kit budget")
        _member(archive, INDEX, blob)
    path.chmod(0o600)
    reader = Path("tools/study/unpack_kit.py")
    with (destination / "unpack_kit.py").open("xb") as file:
        file.write(reader.read_bytes())
    summary = {
        **metadata,
        "files": len(files),
        "payload_bytes": total,
        "archive_bytes": path.stat().st_size,
        "archive_sha256": sha(path),
        "inventory_sha256": ds.digest(blob),
        "reader_sha256": sha(reader),
    }
    ds.write_json(destination / "inventory-summary.json", summary)
    return summary


def build(
    destination: Path, source: Path, digest: str, notices: Path, wheel: Path
) -> ds.Record:
    checked, _, _ = verify(source, digest, host_required=False)
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if base != checked["revision"]:
        raise ValueError("Base revision changed")
    if checked["scope"] == "development":
        review = review_record(Path.cwd())
        if (
            review != read(Path(REGISTER))
            or review["freeze_sha256"] != digest
            or read(Path(BASE, "reproduction.json"))["wheel_sha256"]
            != read(wheel / "build.json")["sha256"]
            or sha(notices / "summary.json") != sha(Path(BASE, "notices.json"))
            or read(source / "fields/manifest.json")
            != read(Path(BASE, "presentation.json"))["fields"]
        ):
            raise ValueError("Kit inputs differ from the verified development report")

    def members() -> Iterator[Entry]:
        yield from _checkout(base)
        yield from _resources()
        yield from _notices(notices)
        yield from _wheel(wheel)
        yield from _study(source, digest)

    return write(
        destination,
        members(),
        {
            "scope": checked["scope"],
            "base": base,
            "dirty": bool(subprocess.check_output(["git", "status", "--short"])),
            "freeze_sha256": digest,
            "wheel_sha256": read(wheel / "build.json")["sha256"],
            "use": "Private development rehearsal only. No official acceptance or grant.",
            "client": None,
            "operator": "Codex under private development delegation",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--source", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--notices", required=True)
    parser.add_argument("--wheel", required=True)
    args = parser.parse_args()
    record = build(
        private_root(args.name),
        private_root(args.source),
        args.digest,
        private_root(args.notices),
        private_root(args.wheel),
    )
    print(ds.encode(record).decode().strip())
