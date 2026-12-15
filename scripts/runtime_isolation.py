"""Run a CPU-only query process with no label store in its mount namespace."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.splits import proposed_groups


def query_inputs(groups):
    """Keep the physical inputs only. Never pass split or draw identities."""
    return [
        {"benchmark": g["benchmark"], "parameters": ds.parameters(g)} for g in groups
    ]


def runtime_command(query_dir: Path, code: str) -> list[str]:
    """Expose the input-only directory and a read-only Python installation."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("The isolated runtime requires bubblewrap")
    if query_dir.name != "queries" or query_dir.is_symlink() or not query_dir.is_dir():
        raise ValueError("An input-only queries directory is required")
    inputs = query_dir / "inputs.json"
    if (
        list(query_dir.iterdir()) != [inputs]
        or inputs.is_symlink()
        or not inputs.is_file()
    ):
        raise ValueError("Unexpected query entry")
    raw = inputs.read_bytes()
    if not any(
        raw == ds.encode(query_inputs(proposed_groups(family)[:count]))
        for family in ds.BENCHMARKS
        for count in (8, 480)
    ):
        raise ValueError("Expected the frozen physical inputs only")
    return [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        sys.prefix,
        "/env",
        "--ro-bind",
        str(Path("src").resolve()),
        "/src",
        "--ro-bind",
        str(inputs.resolve()),
        "/queries/inputs.json",
        "--setenv",
        "PYTHONPATH",
        "/src",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PATH",
        "/env/bin:/usr/bin",
        "--chdir",
        "/tmp",
        "/env/bin/python",
        "-B",
        "-c",
        code,
    ]


def check_isolation() -> None:
    """Check a public fixture and a denied private sibling in a fresh process."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        queries = base / "queries"
        queries.mkdir()
        ds.write_json(
            queries / "inputs.json", query_inputs(proposed_groups("heat")[:8])
        )
        private = base / "offline.json"
        private.write_text("fixture")
        code = f"""
from pathlib import Path
from scientific_solvers import dataset
assert len(dataset.decode(Path('/queries/inputs.json').read_bytes())) == 8
for name in [{str(private)!r}, '/offline.json', '/queries/../offline.json']:
    try:
        Path(name).read_bytes()
    except (FileNotFoundError, PermissionError):
        continue
    raise AssertionError('The offline fixture was accessible')
print('Query visible. Offline fixture inaccessible.')
"""
        subprocess.run(runtime_command(queries, code), check=True, timeout=15)
        (queries / "inputs.json").write_text('[{"reference":1}]')
        try:
            runtime_command(queries, code)
        except ValueError:
            return
        raise AssertionError("A field-bearing query was accepted")


if __name__ == "__main__":
    check_isolation()
