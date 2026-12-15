"""Audit local package archives and preserve their available notice bytes privately."""

import argparse
import importlib.metadata
import io
import re
import sys
import tarfile
import zipfile
from collections import Counter
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scientific_solvers import dataset as ds
from study.protocol import private_root, sha
from study.sandbox import read

BASE = Path(".local/t008-reconstruction-01")
NATIVE = Path("environments/conda-linux-64-explicit.txt")
PIP = Path("environments/reconstruction-cpu-pip.txt")


def _store(folder: Path, body: bytes) -> str:
    """Store originals by digest so archive member names never become output paths."""
    digest = ds.digest(body)
    file = folder / (digest + ".txt")
    if file.exists():
        if sha(file) != digest:
            raise ValueError("Notice store corrupted")
    else:
        with file.open("xb") as stream:
            stream.write(body)
    return digest


def _tar_files(
    tar: tarfile.TarFile, folder: Path, *, package: bool = False
) -> tuple[ds.Record, dict[str, str]]:
    index = None
    texts = {}
    for member in tar:
        if not member.isfile() or not (
            member.name == "info/index.json" or member.name.startswith("info/licenses/")
        ):
            continue
        stream = tar.extractfile(member)
        if stream is None or member.size > 16 * 2**20:
            raise ValueError("Unreadable or oversized notice")
        raw = stream.read()
        if member.name == "info/index.json":
            index = ds.obj(ds.decode(raw))
        else:
            texts[member.name] = _store(folder, raw)
    if index is None and not package:
        raise ValueError("Missing package identity")
    return index or {}, texts


def _native_file(
    archive: Path, folder: Path, expected: dict[str, str]
) -> tuple[ds.Record, dict[str, str]]:
    if archive.suffix == ".conda":
        with zipfile.ZipFile(archive) as source:
            (name,) = (
                n
                for n in source.namelist()
                if n.startswith("info-") and n.endswith(".tar.zst")
            )
            with tarfile.open(
                name=None, fileobj=io.BytesIO(source.read(name)), mode="r:zst"
            ) as tar:
                index, texts = _tar_files(tar, folder)
            if expected != texts:
                # Some .conda archives split the standard notice directory across streams.
                (package,) = (
                    n
                    for n in source.namelist()
                    if n.startswith("pkg-") and n.endswith(".tar.zst")
                )
                with (
                    source.open(package) as stream,
                    tarfile.open(name=None, fileobj=stream, mode="r|zst") as tar,
                ):
                    _, other = _tar_files(tar, folder, package=True)
                    texts.update(other)
            return index, texts
    if archive.name.endswith(".tar.bz2"):
        with tarfile.open(archive, mode="r:bz2") as tar:
            return _tar_files(tar, folder)
    raise ValueError("Unexpected package format")


def _native(folder: Path) -> list[ds.Record]:
    expected = {s for s in NATIVE.read_text().splitlines() if s.startswith("https://")}
    if len(expected) != 425 or any(
        not s.startswith("https://conda.anaconda.org/conda-forge/") for s in expected
    ):
        raise ValueError("Unexpected CPU reconstruction declaration")
    primary = Path(sys.prefix) / "conda-meta"
    other = BASE / "env/conda-meta"
    if {p.name for p in primary.glob("*.json")} != {
        p.name for p in other.glob("*.json")
    }:
        raise ValueError("The two prefix inventories differ")
    result = []
    for path in sorted(other.glob("*.json")):
        record = read(path)
        installed = read(primary / path.name)
        url = ds.text(record["url"])
        if url not in expected or urlsplit(url).query or urlsplit(url).fragment:
            raise ValueError("Unregistered package URL")
        expected.remove(url)
        filename = Path(urlsplit(url).path).name
        archive = BASE / "conda-pkgs" / filename
        digest = sha(archive)
        if any(
            record[k] != installed[k]
            for k in ("name", "version", "build", "url", "sha256")
        ) or (
            record["fn"] != filename
            or digest != record["sha256"]
            or archive.stat().st_size != record["size"]
        ):
            raise ValueError(
                "Package content differs from installed metadata for " + filename
            )
        cached = BASE / "conda-pkgs" / path.stem
        notices = {
            str(p.relative_to(cached)): sha(p)
            for p in (cached / "info/licenses").rglob("*")
            if p.is_file()
        }
        contents, texts = _native_file(archive, folder, notices)
        if notices != texts:
            raise ValueError(
                "Notice content differs between archive and cache for " + filename
            )
        if any(contents[k] != record[k] for k in ("name", "version", "build")):
            raise ValueError("Inconsistent native archive identity")
        extra = {}
        # A separate installation path may provide additional license material.
        if not texts:
            for k in ds.items(record["files"]):
                name = ds.text(k)
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Unsafe prefix file entry")
                if name.startswith("share/licenses/") or re.search(
                    r"\.dist-info/(?:LICENSE|NOTICE|COPYING)", name, re.I
                ):
                    src = BASE / "env" / name
                    member = (
                        name.removeprefix("lib/python3.14/")
                        if record["subdir"] == "noarch"
                        else name
                    )
                    if sha(src) != sha(BASE / "conda-pkgs" / path.stem / member):
                        raise ValueError("Changed supplemental notice")
                    extra[name] = _store(folder, src.read_bytes())
        result.append(
            {
                "kind": "conda",
                "name": record["name"],
                "version": record["version"],
                "build": record["build"],
                "license": record.get("license"),
                "url": url,
                "sha256": digest,
                "bytes": archive.stat().st_size,
                "notices": texts,
                "prefix_supplements": extra,
            }
        )
    if expected:
        raise ValueError("Unreconciled native records")
    return result


def _wheels(folder: Path) -> list[ds.Record]:
    installed: dict[str, ds.Record] = {}
    for record in ds.rows(read(BASE / "pip-installed.json")["install"]):
        archive = ds.obj(ds.obj(record["download_info"])["archive_info"])
        digest = ds._hash(ds.obj(archive["hashes"])["sha256"])
        installed[digest] = ds.obj(record["metadata"])
    files = {p.name: p for p in (BASE / "wheels").glob("*.whl")}
    result = []
    for line in PIP.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        requested, at, url, h = line.split()
        origin = urlsplit(url)
        if (
            at != "@"
            or origin.scheme != "https"
            or origin.netloc
            not in ("files.pythonhosted.org", "download-r2.pytorch.org")
            or origin.query
            or origin.fragment
            or not h.startswith("--hash=sha256:")
        ):
            raise ValueError("Unrecognized package source")
        name = unquote(Path(origin.path).name)
        path = files.pop(name)
        digest = sha(path)
        if digest != h.split(":")[-1] or digest not in installed:
            raise ValueError("Wheel content does not match the offline installation")
        metadata = installed.pop(digest)
        with zipfile.ZipFile(path) as wheel:
            (info,) = (p for p in wheel.namelist() if p.endswith(".dist-info/METADATA"))
            meta = BytesParser().parsebytes(wheel.read(info))
            if (
                meta["Name"] != metadata["name"]
                or meta["Version"] != metadata["version"]
                or requested.lower().replace("_", "-")
                != meta["Name"].lower().replace("_", "-")
            ):
                raise ValueError("Wheel identity mismatch")
            directory = info.rsplit("/", 1)[0] + "/"
            texts = {
                p.filename: _store(folder, wheel.read(p))
                for p in wheel.infolist()
                if not p.is_dir()
                and p.filename.startswith(directory)
                and re.match(
                    "license|notice|copying", p.filename[len(directory) :], re.I
                )
            }
            if any(
                directory + "licenses/" + k not in texts
                for k in meta.get_all("License-File", [])
            ):
                raise ValueError("Wheel declared an unavailable notice")
            result.append(
                {
                    "kind": "wheel",
                    "name": meta["Name"],
                    "version": meta["Version"],
                    "license": meta["License-Expression"] or meta["License"],
                    "url": url,
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                    "notices": texts,
                }
            )
    if installed or files or len(result) != 7:
        raise ValueError("Unreconciled wheel installation")
    return result


def _learning(folder: Path) -> list[ds.Record]:
    """Record the development build separately. Do not equate it to the CPU wheel."""
    result: list[ds.Record] = []
    for name in ("torch", "fsspec", "networkx", "filelock"):
        dist = importlib.metadata.distribution(name)
        metadata = None
        texts = {}
        for file in dist.files or []:
            if ".dist-info/" not in str(file):
                continue
            if file.name == "METADATA":
                metadata = sha(Path(str(dist.locate_file(file))))
            if ".dist-info/licenses/" in str(file):
                texts[str(file)] = _store(
                    folder, Path(str(dist.locate_file(file))).read_bytes()
                )
        if metadata is None:
            raise ValueError("Missing development package metadata")
        result.append(
            {
                "kind": "development metadata",
                "name": name,
                "version": dist.version,
                "notices": texts,
                "metadata_sha256": metadata,
                "license": dist.metadata.get("License-Expression")
                or dist.metadata.get("License"),
            }
        )
    return result


def collect(destination: Path) -> ds.Record:
    destination.mkdir(mode=0o700)
    folder = destination / "texts"
    folder.mkdir(mode=0o700)
    native = _native(folder)
    wheels = _wheels(folder)
    components = native + wheels
    development = _learning(folder)
    runtime = []
    host = read(BASE / "host-runtime-dependencies.json")
    for library in ds.rows(host["host_runtime_libraries"]):
        src = Path(ds.text(library["path"]))
        if (
            not src.is_relative_to("/usr/local")
            or ".." in src.parts
            or sha(src) != library["sha256"]
        ):
            raise ValueError("Host library differs from the earlier reconstruction")
        runtime.append(
            {
                "name": src.name,
                "sha256": library["sha256"],
                "status": "Host dependency. No binary or grant included.",
            }
        )
    summary: ds.Record = {
        "scope": "Private source and metadata review. No dependency binaries, grant or external distribution.",
        "declarations": {str(p): sha(p) for p in (NATIVE, PIP)},
        "script_sha256": sha(Path(__file__)),
        "archives_checked": dict(Counter(ds.text(r["kind"]) for r in components)),
        "archive_bytes": sum(ds.integer(r["bytes"]) for r in components),
        "native_record_match_in_both_prefixes": len(native),
        "missing_license_field": [r["name"] for r in components if not r["license"]],
        "without_standard_notice": [r["name"] for r in components if not r["notices"]],
        "supplemental_license_paths": [
            r["name"] for r in native if r["prefix_supplements"]
        ],
        "no_notice_in_reviewed_locations": [
            r["name"]
            for r in components
            if not (r["notices"] or r.get("prefix_supplements"))
        ],
        "notice_blobs": len(list(folder.iterdir())),
        "notice_bytes": sum(p.stat().st_size for p in folder.iterdir()),
        "host_libraries": runtime,
        "development_builds": {ds.text(r["name"]): r["version"] for r in development},
        "development_binary_provenance": "Installed distribution metadata only. The development Torch binary differs from the CPU wheel.",
    }
    ds.write_json(
        destination / "components.json",
        {
            "archives": components,
            "development": development,
            "host": runtime,
            "notice_lookup": "The notice digest names the unmodified private text in texts/<sha256>.txt. Supplemental files may cover only an exception.",
        },
    )
    summary["components_sha256"] = sha(destination / "components.json")
    ds.write_json(destination / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    print(ds.encode(collect(private_root(args.name))).decode().strip())
