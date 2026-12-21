"""Local, content-addressed solver recipes. Each contains a complete portable setup."""

import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .._checks import label
from .._codec import digest, encode, identity, mapping, verified
from ..discretizations import canonical_method
from ..neural.field import signature
from .specification import Record, Study, canonical, configure, decode, local_model

FORMAT = "scientific-solvers/recipe/1"


def _root(models: Path) -> Path:
    path = models / ".recipes"
    if path.is_symlink():
        raise ValueError("Choose a regular local method library.")
    return path


def _validate(name: str, setup: Record) -> Study:
    if len(label(name, "Recipe name")) > 72 or not name.isprintable():
        raise ValueError("Use up to 72 printable characters for a recipe.")
    study = configure(setup)
    if (
        study.workspace not in ("schemes", "orchestrators")
        or len(study.methods) != 1
        or len(study.cases) != 1
    ):
        raise ValueError(
            "Save one scheme or orchestrator with a single problem and mesh."
        )
    return study


def _description(key: str, name: str, study: Study) -> Record:
    (method,) = study.methods
    p = study.cases[0]
    item: Record = {
        "id": key,
        "name": name,
        "workspace": study.workspace,
        "method": method,
        "family": p.family,
        "physics": signature(p),
    }
    if method in study.fem:
        item["scheme"] = {
            "method": canonical_method(p.family, method),
            "options": study.fem[method],
        }
    elif method in study.routes:
        item["route"] = study.routes[method].to_dict()
    elif (
        method == "noem"
        and study.elements is not None
        and len(study.elements) != len(study.mesh.cells)
    ):
        item.update(mesh=study.mesh.fingerprint, selected=len(study.elements))
    return item


def save(models: Path, request: Record) -> Record:
    """Pin an exact field model when applicable. Never write to operator storage."""
    mapping(request, "name", "setup")
    name, raw = request["name"], request["setup"]
    study = _validate(name, raw)
    setup = canonical(raw, study)
    setup["workspace"] = study.workspace
    for key, route in study.routes.items():
        model = local_model(models, study.cases[0], route.operator)
        if model is None:
            raise ValueError(
                "Train or select a matching operator before saving this strategy."
            )
        setup["routes"][key] = replace(route, operator=model.fingerprint).to_dict()
    # An all-cells NOEM choice is portable across grids.
    if study.elements is not None and len(study.elements) == len(study.mesh.cells):
        setup.pop("elements", None)
    data = encode({"format": FORMAT, "name": name, "setup": setup})
    if len(data) > 4_000_000:
        raise ValueError("Reduce the setup size before saving it.")
    key = digest(data)
    root = _root(models)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    path = root / (key + ".json")
    with TemporaryDirectory(dir=root) as folder:
        source = Path(folder) / "recipe.json"
        source.write_bytes(data)
        try:
            os.link(source, path)
        except FileExistsError:
            _load(path)
    return _description(key, name, configure(setup))


def _load(path: Path) -> Record:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
        raise ValueError("Choose an available recipe file.")
    record = decode(verified(path.read_bytes(), path.stem))
    mapping(record, "format", "name", "setup")
    if record["format"] != FORMAT:
        raise ValueError("Unknown solver recipe format.")
    return record


def read(models: Path, key: str) -> Record:
    row = _load(_root(models) / (identity(key) + ".json"))
    study = _validate(row["name"], row["setup"])
    if (
        row["setup"].get("workspace") != study.workspace
        or row["setup"].get("method") != study.methods[0]
        or any(route.operator is None for route in study.routes.values())
    ):
        raise ValueError("Use a complete recipe with pinned operator versions.")
    return {**_description(key, row["name"], study), "setup": row["setup"]}


def library(models: Path) -> Record:
    result = []
    errors = 0
    for path in _root(models).glob("*.json"):
        try:
            row = read(models, path.stem)
            row.pop("setup")
            result.append(row)
        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            IndexError,
            ArithmeticError,
            RecursionError,
        ):
            errors += 1
    return {
        "items": sorted(result, key=lambda row: (row["name"].casefold(), row["id"])),
        "invalid": errors,
    }


def remove(models: Path, key: str) -> Record:
    """Forget this exact local recipe. Fields, weights and datasets are independent."""
    path = _root(models) / (identity(key) + ".json")
    _load(path)
    path.unlink()
    return {"removed": key}


def apply(models: Path, key: str, setup: Record) -> Record:
    """Include a recipe in a benchmark, keeping its target problem and protocol."""
    target = configure(setup)
    if target.workspace != "benchmarks":
        raise ValueError("Choose a benchmark before adding a participant.")
    item = read(models, key)
    source = item["setup"]
    name = source["method"]
    result = canonical(setup, target)
    methods = list(target.methods)
    if item.get("mesh") and item["mesh"] != target.mesh.fingerprint:
        raise ValueError("Use the same coarse mesh for this regional NOEM selection.")
    if "route" in item:
        if signature(target.cases[0]) != item["physics"]:
            raise ValueError(
                "This strategy uses an operator for different physics or duration."
            )
        routes = result.setdefault("routes", {})
        if name in methods:
            existing = next(
                (
                    key
                    for key in methods
                    if key.partition("~")[0] == name and routes[key] == item["route"]
                ),
                None,
            )
            if existing is None:
                name = next(
                    (f"{name}~{i}" for i in (2, 3, 4) if f"{name}~{i}" not in methods),
                    "",
                )
                if not name or len(methods) >= 4:
                    raise ValueError(
                        "Remove a participant before adding a different strategy."
                    )
            else:
                name = existing
        routes[name] = item["route"]
    elif "scheme" in item:
        name = item["scheme"]["method"]
        values = item["scheme"]["options"]
        # Keep two different polynomial degrees as separate participants.
        if name in target.fem and target.fem[name]["degree"] != values["degree"]:
            name = f"{name}@{values['degree']}"
        result.setdefault("fem", {})[name] = values
    else:
        if item.get("mesh"):
            result["elements"] = source["elements"]
        else:
            result.pop("elements", None)
    if name not in methods:
        methods.append(name)
    if len(methods) > 1:
        result.pop("method", None)
        result["methods"] = methods
    result["workspace"] = "benchmarks"
    return canonical(result, configure(result))
