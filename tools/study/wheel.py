"""Build the current wheel offline and inspect it without installing or importing the old wheel."""

import argparse
import base64
import csv
import hashlib
import io
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from scientific_solvers import __version__
from scientific_solvers import dataset as ds
from study.isolated import check_path, isolated
from study.protocol import private_root, sha
from study.sandbox import SOURCE

PREFIX = Path(".local/t008-reconstruction-01/env")
BUILD = "from hatchling.build import build_wheel; print(build_wheel('/out'))"
PROBE = """
import json,sys,importlib.metadata as meta
from pathlib import Path
import scientific_solvers as ss
from scientific_solvers import benchmark,contracts
folder=Path(ss.__file__).parent
if folder!=Path("/package/scientific_solvers") or Path(benchmark.__file__).parent!=folder:
    raise RuntimeError("Package origin mismatch")
for k in ('numpy','torch','scipy','dolfinx','ufl','petsc4py','mpi4py'):
    if k in sys.modules:
        raise RuntimeError("Eager dependency "+k)
dist=meta.distribution("scientific-solvers")
if dist.version!=ss.__version__ or Path(str(dist.locate_file("")))!=Path("/package"):
    raise RuntimeError("Wrong distribution metadata")
print(json.dumps({"origin":str(folder),"version":dist.version,"optional_imports":0},sort_keys=True))
"""


def payload(wheel: Path) -> dict[str, bytes]:
    """Fail closed on unexpected names, duplicate members, bad hashes or package drift."""
    package = "scientific_solvers"
    dist = f"{package}-{__version__}.dist-info"
    if wheel.name != f"{package}-{__version__}-py3-none-any.whl":
        raise ValueError("Unexpected project wheel naming or platform tag")
    with zipfile.ZipFile(check_path(wheel)) as archive:
        members = archive.infolist()
        source = {package + "/" + p.name: p for p in SOURCE.glob("*.py")}
        required = set(source) | {
            dist + "/" + k for k in ("RECORD", "METADATA", "WHEEL")
        }
        if (
            len(required) != len(members)
            or {i.filename for i in members} != required
            or any(
                i.file_size > 8 * 2**20 or i.external_attr >> 28 == 10 for i in members
            )
        ):
            raise ValueError("Unsafe or nonstandard wheel members")
        bodies = {name: archive.read(name) for name in sorted(required)}
    manifest = dist + "/RECORD"
    seen = set()
    for entry, digest, size in csv.reader(io.StringIO(bodies[manifest].decode())):
        if entry in seen or entry not in bodies:
            raise ValueError("Duplicate or unknown wheel record")
        seen.add(entry)
        if entry == manifest:
            if digest or size:
                raise ValueError("Self-hashing record")
            continue
        data = bodies[entry]
        expected = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        )
        if digest != "sha256=" + expected or size != str(len(data)):
            raise ValueError("Wheel RECORD differs from member bytes")
        if entry in source and sha(source[entry]) != ds.digest(data):
            raise ValueError("The wheel differs from the frozen source")
    if seen != required:
        raise ValueError("Missing wheel records")
    metadata = BytesParser().parsebytes(bodies[dist + "/METADATA"])
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    requirements = metadata.get_all("Requires-Dist", [])
    if (
        metadata["Name"] != project["name"]
        or metadata["Version"] != __version__
        or sorted(metadata["Requires-Python"].split(","))
        != sorted(project["requires-python"].split(","))
        or sorted(requirements)
        != sorted(
            f"{s}; extra == 'dev'" for s in project["optional-dependencies"]["dev"]
        )
        or project["dependencies"]
        or b"Tag: py3-none-any" not in bodies[dist + "/WHEEL"]
    ):
        raise ValueError("Unexpected wheel metadata or dependencies")
    return bodies


def unpack(wheel: Path, destination: Path) -> None:
    bodies = payload(wheel)
    destination.mkdir(mode=0o700)
    for name, content in bodies.items():
        path = destination / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        path.chmod(0o400)


def build(root: Path, prefix: Path, cpu: int) -> ds.Record:
    root.mkdir(mode=0o700)
    output = root / "dist"
    output.mkdir(mode=0o700)
    inputs = {k: Path(k) for k in ("pyproject.toml", "README.md", ".gitignore")}
    mounts = {"/work/" + k: v for k, v in inputs.items()}
    for path in SOURCE.glob("*.py"):
        mounts["/work/" + str(path)] = path
    first = isolated(
        prefix, cpu, mounts, ["-c", BUILD], output=output, log=root / "build.log"
    )
    (wheel,) = output.iterdir()
    extracted = root / "payload"
    unpack(wheel, extracted)
    again = root / "rebuild"
    again.mkdir(mode=0o700)
    second = isolated(
        prefix, cpu, mounts, ["-c", BUILD], output=again, log=root / "rebuild.log"
    )
    if sha(again / wheel.name) != sha(wheel):
        raise ValueError("Independent wheel builds differ")
    probe = isolated(
        prefix,
        cpu,
        {"/package": extracted},
        ["-S", "-c", PROBE],
        log=root / "import.log",
    )
    report: ds.Record = {
        "wheel": wheel.name,
        "sha256": sha(wheel),
        "bytes": wheel.stat().st_size,
        "modules": len(list(SOURCE.glob("*.py"))),
        "sources": {str(p): sha(p) for p in sorted(mounts.values())},
        "build": first,
        "rebuild": second,
        "byte_identical": True,
        "import": probe,
        "package": ds.obj(ds.decode((root / "import.log").read_bytes())),
        "installed": False,
        "scope": "Read-only CPU prefix, no dependency resolution or install",
    }
    ds.write_json(root / "build.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()
    result = build(private_root(args.name), args.prefix, args.cpu)
    print(result["wheel"], result["sha256"], result["modules"], result["package"])
