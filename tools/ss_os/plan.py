"""Read the approved task graph and constrain all paths to the checkout."""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

Record = dict[str, Any]
CARDS = "docs/tasks/solo-work.md"
STATUS = "docs/STATUS.md"
PLAN = "research/plan.toml"
TASKS = [f"S{i:02}" for i in range(1, 33)]
GATES = ["G1", "G2", "G3"]


def require(valid: object, message: str) -> None:
    if not valid:
        raise ValueError(message)


def text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def strings(value: object, *, empty: bool = False) -> bool:
    return (
        isinstance(value, list)
        and (empty or bool(value))
        and all(text(x) for x in value)
        and len(set(value)) == len(value)
    )


def path(root: Path, name: str) -> Path:
    require(text(name) and "\\" not in name, "invalid file name")
    parts = name.split("/")
    require(all(p and not p.startswith(".") for p in parts), f"unsafe path: {name}")
    current = root
    for part in parts:
        current = current / part
        require(not current.is_symlink(), f"symlink in path: {name}")
    return current


def content_path(root: Path, name: str) -> Path:
    result = path(root, name)
    require(
        name not in (STATUS, CARDS, PLAN)
        and not name.startswith(
            ("research/runs/", "research/evidence/", "research/interfaces/")
        ),
        f"reserved path: {name}",
    )
    return result


def file_hash(file: Path) -> str:
    require(file.is_file(), f"missing file: {file.name}")
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def read_json(file: Path) -> Record:
    def unique(pairs: list[tuple[str, object]]) -> Record:
        result = dict(pairs)
        require(len(result) == len(pairs), f"duplicate keys in {file.name}")
        return result

    require(file.is_file(), f"missing file: {file.name}")
    result = json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError(f"expected an object in {file.name}")
    return result


class Plan:
    def __init__(self, root: Path):
        self.root = root
        data = tomllib.loads(path(root, PLAN).read_text(encoding="utf-8"))
        require(
            set(data)
            == {
                "version",
                "working_days_per_month",
                "early_target_days",
                "stages",
                "interfaces",
                "tasks",
            }
            and type(data["version"]) is int
            and data["version"] == 1,
            "unexpected plan schema",
        )
        self.tasks: dict[str, Record] = data["tasks"]
        self.gates: dict[str, Record] = data["stages"]
        self.interfaces: dict[str, list[str]] = data["interfaces"]
        self.capacity: int = data["working_days_per_month"]
        self.target: int = data["early_target_days"]
        require(
            type(self.capacity) is int
            and self.capacity == 20
            and type(self.target) is int
            and self.target == 100,
            "unexpected schedule",
        )
        require(
            isinstance(self.tasks, dict) and list(self.tasks) == TASKS,
            "expected S01 through S32 in plan order",
        )
        ancestors: dict[str, set[str]] = {}
        requirements = set()
        effort = [0] * 6
        fields = {
            "title",
            "month",
            "area",
            "days",
            "needs",
            "requirements",
            "reads",
            "output",
            "checks",
            "boundary",
        }
        for name, t in self.tasks.items():
            required = fields | (
                {"authority"} if name in {"S10", "S11", "S25", "S29"} else set()
            )
            require(
                isinstance(t, dict) and set(t) == required, f"{name}: wrong task fields"
            )
            for key in ("title", "area", "output", "boundary", "authority"):
                require(text(t.get(key, "none")), f"{name}: invalid {key}")
            for key in ("needs", "requirements", "reads", "checks"):
                require(
                    strings(t[key], empty=(key == "needs" and name == "S01")),
                    f"{name}: invalid {key}",
                )
            require(
                type(t["days"]) is int
                and t["days"] > 0
                and type(t["month"]) is int
                and 1 <= t["month"] <= 6,
                f"{name}: invalid effort",
            )
            effort[t["month"] - 1] += t["days"]
            requirements.update(t["requirements"])
            parents = set(t["needs"])
            require(
                parents <= ancestors.keys(),
                f"{name}: unknown, cyclic or forward dependency",
            )
            require(
                all(self.tasks[x]["month"] <= t["month"] for x in parents),
                f"{name}: dependency scheduled too late",
            )
            ancestors[name] = parents.union(*(ancestors[x] for x in parents))
            for ref in t["reads"]:
                require(
                    content_path(root, ref).is_file(),
                    f"{name}: missing reference {ref}",
                )
        require(
            effort == [16, 16, 17, 16, 16, 15], "effort differs from approved baseline"
        )
        require(
            requirements == {f"R{i:02}" for i in range(1, 13)},
            "invalid R01–R12 coverage",
        )
        require(
            isinstance(self.gates, dict) and list(self.gates) == GATES, "expected G1–G3"
        )
        for gate, group, month in zip(
            GATES, (TASKS[:16], TASKS[16:24], TASKS[24:]), (4, 6, 8), strict=True
        ):
            info = self.gates[gate]
            require(
                isinstance(info, dict)
                and set(info) == {"name", "review_month", "tasks"}
                and text(info["name"])
                and info["review_month"] == month
                and info["tasks"] == group,
                f"{gate}: invalid stage coverage",
            )
        require(
            isinstance(self.interfaces, dict)
            and set(self.interfaces)
            == {
                "poisson_reference",
                "heat_reference",
                "transport_reference",
                "dataset_contract",
                "model_bundle",
                "test_definition",
                "hybrid_policy",
                "frozen_protocol",
                "result_tables",
            },
            "invalid interface coverage",
        )
        for key, group in self.interfaces.items():
            require(
                strings(group)
                and len(group) > 1
                and all(x in ancestors and group[0] in ancestors[x] for x in group[1:]),
                f"{key}: invalid producer or consumers",
            )

    def links(self, name: str) -> dict[str, list[str]]:
        return {k: g for k, g in self.interfaces.items() if name in g}

    def interface(self, name: str) -> Record:
        keys = self.links(name)
        if not keys:
            return {}
        values = read_json(path(self.root, f"research/interfaces/{name}.json"))
        require(
            values.keys() == keys.keys() and all(text(v) for v in values.values()),
            f"{name}: expected manifest path for {', '.join(keys)}",
        )
        return values

    def identities(self, name: str) -> dict[str, str]:
        result = {}
        for key, filename in self.interface(name).items():
            file = content_path(self.root, filename)
            require(
                file.is_file() and file.stat().st_size > 0,
                f"missing or empty manifest: {filename}",
            )
            result[key] = file_hash(file)
        return result

    def covered(self, gate: str) -> list[str]:
        return [
            n for g in GATES[: GATES.index(gate) + 1] for n in self.gates[g]["tasks"]
        ]
