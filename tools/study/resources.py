"""Check all authorized data and model bytes and the two interim evidence sets."""

import argparse
from pathlib import Path

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import verify_binding
from scientific_solvers.stage1 import normalization, read_fields
from study.isolated import check_path
from study.protocol import access_probe, models, private_root, sha
from study.sandbox import CONTRACTS, model_path, read

DATA = Path(".local/s10-01")
ROLES = {"train": 128, "validation": 32, "calibration": 64}
WEIGHT_FILES = {
    "configuration.json",
    "example.json",
    "probe.json",
    "result.json",
    "selected.pt",
    "selection.json",
    "wall.json",
}


def bindings(data: ds.Record) -> int:
    for name, value in data.items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.parts[0]
            not in (
                "research",
                "docs",
                "src",
                "scripts",
                "examples",
                "tools",
                "environments",
                "tests",
            )
        ):
            raise ValueError("Unexpected evidence path")
        if sha(check_path(path)) != value:
            raise ValueError(f"Stale evidence {name}")
    return len(data)


def _weights(family: str, trial: ds.Record, complete: str) -> dict[Path, str]:
    path = model_path(family).parent
    if trial["id"] != path.name or set(ds.obj(trial["files"])) != WEIGHT_FILES:
        raise ValueError("Incomplete or unexpected model trial")
    config = read(path / "configuration.json")
    norm = normalization(DATA, family, complete_sha256=complete)
    attempts = ds.rows(ds.decode((path / "selection.json").read_bytes()))
    choice = min(attempts, key=lambda x: (ds.number(x["score"]), ds.integer(x["step"])))
    result = read(path / "result.json")
    if (
        choice["step"] != result["step"]
        or choice["score"] != result["score"]
        or choice["step"] != trial["step"]
        or choice["score"] != trial["validation_score"]
        or result["model_sha256"] != trial["model_sha256"]
        or config["normalization"] != norm
        or config["criterion_sha256"] != trial["criterion_sha256"]
        or config["dataset_sha256"] != complete
        or config["family"] != family
        or config["seed"] != trial["seed"]
    ):
        raise ValueError("Selection, preprocessing or weights inconsistent")
    for role in ("train", "validation"):
        groups = ds.rows(read(DATA / family / role / "index.json")["groups"])
        if sorted(ds.text(g["group_id"]) for g in groups) != sorted(
            ds.text(g) for g in ds.items(config[role + "_ids"])
        ):
            raise ValueError("Training or validation membership mismatch")
    return {
        path / name: ds._hash(value) for name, value in ds.obj(trial["files"]).items()
    }


def _role(
    family: str, role: str, selection: ds.Record, complete: str, producer: str
) -> tuple[dict[Path, str], float]:
    if role not in ROLES:
        raise PermissionError("Restricted dataset role")
    folder = DATA / family / role
    files = [folder / "index.json"]
    if role == "train":
        files.append(folder / "normalization.json")
    errors = []
    for group, _ in read_fields(
        DATA, family, role, complete_sha256=complete, selection=selection
    ):
        identity = ds._hash(group["group_id"])
        attempt = folder / (identity + "-attempt-1.json")
        entry = read(attempt)
        execution = ds.obj(entry["execution"])
        assessment = ds._assessment(execution, family, role)
        if (
            entry["attempt"] != 1
            or entry["group_id"] != identity
            or entry["producer"] != producer
            or entry["disposition"] != "QUALIFIED"
            or entry["assessment"] != assessment
            or assessment["status"] != "PASS"
            or execution["status"] != "SUCCESS"
            # The analytic projection records checkpoints only. Its index binds
            # parameters and field bytes. The two FEM producers also echo inputs.
            or (
                family != "transport"
                and execution["parameters"] != ds.parameters(group)
            )
            or (family == "transport" and set(execution) != {"status", "checkpoints"})
        ):
            raise ValueError(f"Inconsistent authorized data evidence for {identity}")
        vals = [ds.number(v) for v in ds.items(assessment["values"])]
        errors.append(max(vals if family == "poisson" else vals[1:]))
        files.extend((attempt, folder / (identity + ".json")))
    if len(errors) != ROLES[role] or set(folder.iterdir()) != set(files):
        raise ValueError("Inconsistent role count or unreviewed content")
    return {p: sha(check_path(p)) for p in files}, max(errors)


def inventory(*, backups: bool = False) -> tuple[dict[Path, str], ds.Record]:
    """Visit exact approved roles only. Do not glob any parent of a held-out role."""
    data = read(CONTRACTS / "stage1-datasets.json")
    complete = ds._hash(data["complete_sha256"])
    selected = read(CONTRACTS / "stage1-models.json")
    policy = verify_binding(CONTRACTS)
    weights = models()
    denied = access_probe()
    summaries = {}
    for i in ("interim-1", "interim-2"):
        report = read(CONTRACTS / (i + ".json"))
        if (
            report["final_access"] is not False
            or report["written_conditions"] is not None
        ):
            raise ValueError("Approval evidence requires review")
        summaries[i] = bindings(ds.obj(report["sha256"]))
    model_sources = bindings(ds.obj(selected["sources"]))
    sources = read(DATA / "sources.json")
    dataset_sources = bindings(sources)
    files = {
        DATA / s: sha(check_path(DATA / s))
        for s in ("complete.json", "sources.json", "producers.json")
    }
    if (
        files[DATA / "sources.json"] != data["sources_sha256"]
        or read(DATA / "producers.json") != data["producer"]
    ):
        raise ValueError("Dataset source mismatch")
    errors: dict[str, dict[str, float]] = {}
    for family in ds.BENCHMARKS:
        trial = ds.obj(ds.obj(selected["trials"])[family])
        files.update(_weights(family, trial, complete))
        selection = {"family": family, "dataset_sha256": complete, **trial}
        errors[family] = {}
        for role in ROLES:
            results, maximum = _role(
                family,
                role,
                selection,
                complete,
                ds.text(ds.obj(data["producer"])[family]),
            )
            files.update(results)
            errors[family][role] = maximum
    for p, digest in files.items():
        if sha(check_path(p)) != digest:
            raise ValueError("Artifact changed during check")
        if not backups:
            continue
        if p.is_relative_to(DATA):
            backup = Path(".local/s10-backup-01") / p.relative_to(DATA)
        else:
            name = p.parent.name.removeprefix("s11-").removesuffix("-01")
            if name not in ds.BENCHMARKS:
                raise ValueError("Invalid weight path")
            backup = Path(".local/s11-backup-01") / name / p.name
        if sha(check_path(backup)) != digest:
            raise ValueError("Local backup differs from approved content")
    return files, {
        "scope": "Private development resources and two interim reports",
        "policy_sha256": policy,
        "dataset_sha256": complete,
        "full_tree_sha256_at_generation": data["tree_sha256"],
        "models": weights,
        "fields": len(ds.BENCHMARKS) * sum(ROLES.values()),
        "families": list(ds.BENCHMARKS),
        "roles_per_family": ROLES,
        "maximum_reference_errors": errors,
        "dataset_sources": dataset_sources,
        "training_sources": model_sources,
        "reports": summaries,
        "denied_roles": len(ds.items(denied["requests"])),
        "sealed_fields_excluded": 768,
        "final_label_reads": 0,
        "backups_checked": len(files) if backups else 0,
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "file_list_sha256": ds.digest(ds.encode({str(p): h for p, h in files.items()})),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--backups", action="store_true")
    args = parser.parse_args()
    target = private_root(args.name)
    target.mkdir(mode=0o700)
    files, summary = inventory(backups=args.backups)
    ds.write_json(target / "files.json", {str(p): h for p, h in files.items()})
    ds.write_json(target / "summary.json", summary)
    print(ds.encode(summary).decode().strip())
