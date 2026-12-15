"""Check the dated development index and its restoration receipts without solving."""

import argparse
import stat
from pathlib import Path

from ss_os.plan import Record, digest, file_hash, path, read_json, require
from study.review import BASE, FREEZE, REGISTER, record
from study.unpack_kit import allowed

RESTORATION = "ef0fb00be31b594840435d7c8ec37ddd9061484bfdd3c1c46dc4937b544931c1"
OUTPUTS = (
    ".local/example-query",
    ".local/source-examples-01",
    ".local/study-browser-restored-01",
    ".local/study-field-check-main-02",
    ".local/study-main-01/plot-config",
    ".local/study-main-01/preview-repeat-01",
    ".local/study-main-01/repeat-01",
    ".local/study-replay-main-01",
)
OUTPUT_DIGEST = "d184bb9d8a83009cacea2c262702c021d39d8d25b5d400348588196f8426a1c2"
SUPPLEMENTS = {
    "poisson-clock": (
        "inspect_poisson_repeats",
        "41265ae2b930ce154594fb911c4b0113347603f77b82407307745278f6bdd08a",
    ),
    "notice-sources": (
        "trace_notice_sources",
        "f34a86b2b6733fb40700984deae42ba8566525c84a7bf535472c18b65bacaf00",
    ),
}


def portable(root: Path) -> Record:
    """Compare the current evidence and the dated records."""
    receipt = path(root, BASE + "restoration.json")
    require(file_hash(receipt) == RESTORATION, "Changed restoration receipt")
    data = read_json(receipt)
    for name, (script, expected_hash) in SUPPLEMENTS.items():
        src = path(root, BASE + name + ".json")
        require(
            file_hash(src) == expected_hash
            and read_json(src)["script_sha256"]
            == file_hash(path(root, f"scripts/{script}.py")),
            "Changed supplement " + name,
        )
    kit, restored, new = data["kit"], data["restoration"], data["fresh_analysis"]
    register = path(root, REGISTER)
    require(
        file_hash(register) == data["review_sha256"]
        and read_json(register) == record(root),
        "Development review changed",
    )
    old = path(root, BASE + "results/index.json")
    require(
        file_hash(old) == new["original_export_sha256"]
        and read_json(old)["observations_sha256"] == new["observations_sha256"],
        "Original observations changed",
    )
    require(
        kit["freeze_sha256"] == FREEZE
        and kit["reader_sha256"] == file_hash(path(root, "tools/study/unpack_kit.py"))
        and data["snapshot_event_sha256"]
        == file_hash(path(root, "research/runs/000141.json"))
        and restored["original_replay_sha256"]
        == file_hash(path(root, BASE + "reproduction.json")),
        "Changed snapshot identity",
    )
    return data


def directory(folder: Path) -> None:
    mode = folder.lstat().st_mode
    require(
        stat.S_ISDIR(mode) and stat.S_IMODE(mode) == 0o700,
        f"Expected a private directory at {folder}",
    )


def member(file: Path, expected_hash: str, mode: int = 0o600) -> None:
    info = file.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and stat.S_IMODE(info.st_mode) == mode
        and file_hash(file) == expected_hash,
        f"Changed file or mode at {file}",
    )


def derived(root: Path, folders: tuple[str, ...]) -> str:
    """Bind the contents and modes of every output produced after extraction."""
    items: Record = {}
    pending = [root / name for name in folders]
    while pending:
        folder = pending.pop()
        directory(folder)
        items[folder.relative_to(root).as_posix()] = None
        for file in folder.iterdir():
            info = file.lstat()
            require(not file.name.startswith("final_"), "Unexpected role")
            if stat.S_ISDIR(info.st_mode):
                pending.append(file)
            else:
                require(
                    stat.S_ISREG(info.st_mode)
                    and info.st_nlink == 1
                    and not info.st_mode & 0o077,
                    "Changed output type or public mode",
                )
                items[file.relative_to(root).as_posix()] = [
                    stat.S_IMODE(info.st_mode),
                    info.st_size,
                    file_hash(file),
                ]
    return digest(items)


def payload(
    root: Path, files: Record, empty: list[str], outputs: tuple[str, ...]
) -> None:
    """Allow later outputs alongside verified files, never in the empty worker."""
    parents: set[Path] = set()
    directory(root)
    for name, r in files.items():
        allowed(name)
        file = root / name
        folder = root
        for part in Path(name).parts[:-1]:
            folder /= part
            if folder not in parents:
                directory(folder)
                parents.add(folder)
        member(file, r["sha256"], 0o700 if name == "tools/ss-os" else 0o600)
    for name in empty:
        allowed(name)
        worker = root / name
        require(worker.parent in parents, "Unknown worker directory")
        directory(worker)
        require(not any(worker.iterdir()), "Empty worker gained new files")
    expected = set(files) | set(empty) | set(outputs) | {"INVENTORY.json"}
    expected.update(folder.relative_to(root).as_posix() for folder in parents)
    found = {
        f.relative_to(root).as_posix()
        for folder in (root, *parents)
        for f in folder.iterdir()
    }
    require(found == expected, "Unexpected or missing restored path")


def local(root: Path, data: Record) -> None:
    base = root / ".local"
    require(not base.is_symlink() and base.is_dir(), "Missing private workspace")
    pack = base / "study-pack-main-01"
    copy = base / "study-restore-main-01"
    kit, restored, new = data["kit"], data["restoration"], data["fresh_analysis"]
    directory(pack)
    directory(copy)
    member(pack / "inventory-summary.json", data["summary_sha256"])
    require(read_json(pack / "inventory-summary.json") == kit, "Wrong archive summary")
    member(pack / "scientific-solvers-private.zip", kit["archive_sha256"])
    member(pack / "unpack_kit.py", kit["reader_sha256"])
    index = copy / "INVENTORY.json"
    member(index, kit["inventory_sha256"])
    files = read_json(index)["files"]
    require(len(files) == kit["files"], "Wrong number of restored files")
    payload(copy, files, restored["empty_workers"], OUTPUTS)
    require(derived(copy, OUTPUTS) == OUTPUT_DIGEST, "Changed replay output tree")
    work = copy / ".local"
    replay = work / "study-replay-main-01"
    directory(replay)
    member(replay / "replay.json", restored["restored_replay_sha256"])
    member(replay / "reconciliation.json", restored["reconciliation_sha256"])
    member(replay / "differences.jsonl", restored["matrix"]["differences_sha256"])
    for key, folder in (
        ("explorer", "study-browser-restored-01"),
        ("viewer", "study-field-check-main-02"),
    ):
        directory(work / folder)
        member(work / folder / "inspection.json", restored["browser_receipts"][key])
    study = work / "study-main-01"
    repeat = study / "repeat-01"
    export = study / "preview-repeat-01"
    directory(repeat)
    directory(export)
    member(repeat / "observations.jsonl", new["observations_sha256"])
    member(repeat / "summary.json", new["summary_sha256"], 0o400)
    member(export / "index.json", new["export_sha256"])
    current = read_json(export / "index.json")["files"]
    original = read_json(path(root, BASE + "results/index.json"))["files"]
    require(current.keys() == original.keys(), "Missing export")
    for key, h in current.items():
        require(Path(key).name == key, "Unexpected export path")
        member(export / key, h)
        if key not in {"assessment.json", "independent.json"}:
            require(h == original[key], f"Different regenerated file {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Also verify the originating archive, restored files and replay results",
    )
    args = parser.parse_args()
    root = Path.cwd()
    evidence = portable(root)
    print("G2, development comparison and three dated records verified.")
    if args.local:
        local(root, evidence)
        print(
            f"Archive, {evidence['kit']['files']:,} restored members, 177 new files and regenerated exports verified."
        )
    else:
        print("Private files NOT CHECKED. Use --local in the original workspace.")
    print("Private development only. Formal G3 and external review remain open.")
