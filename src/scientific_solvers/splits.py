"""Candidate physical memberships for Stage 1. No labels or release authority."""

from scientific_solvers import dataset as ds

PROTOCOL = "stage1-design-v1"
SEED = 20261214
COUNTS = {
    "train": 128,
    "validation": 32,
    "calibration": 64,
    "final_id": 64,
    "final_ood_parameter": 64,
    "final_ood_condition": 64,
    "final_ood_geometry": 64,
}


def _draw(base: str, key: str, low: int, high: int) -> float:
    """Uniform millionths on a closed interval with deterministic rejection."""
    width = high - low + 1
    limit = 2**256 - 2**256 % width
    for attempt in range(16):
        value = int(ds.digest(f"{base}:{key}:{attempt}".encode()), 16)
        if value < limit:
            return (low + value % width) / 1_000_000
    raise ValueError("Parameter draw budget exhausted")


def _parameters(family: str, role: str, index: int, base: str) -> dict[str, float]:
    parameter = role == "final_ood_parameter"
    condition = role == "final_ood_condition"
    geometry = role == "final_ood_geometry"
    p = {
        "A": _draw(base, "A", 500000, 1500000),
        "beta": _draw(base, "beta", -250000, 250000),
        "L": _draw(base, "L", 1250000, 1500000) if geometry else 1.0,
    }
    if family == "transport":
        speeds = (1500000, 2000000) if parameter else (500000, 1250000)
        p["c"] = (1 if index % 2 else -1) * _draw(base, "c", *speeds)
        p["phase"] = _draw(base, "phase", 0, 999999)
        p["gamma"] = _draw(base, "gamma", 250000, 500000) if condition else 0.0
    else:
        if family == "heat":
            bounds = (150000, 200000) if parameter else (10000, 100000)
        elif parameter:
            bounds = (2500000, 3000000) if index % 2 else (250000, 400000)
        else:
            bounds = (500000, 2000000)
        p["kappa"] = _draw(base, "kappa", *bounds)
        p["b"] = _draw(base, "b", 250000, 500000) if condition else 0.0
    return p


def proposed_groups(
    family: str, *, excluded: frozenset[str] = frozenset()
) -> list[ds.Record]:
    """Plan one family without reading or solving any fields.

    The default exclusions include the complete v1 development roster. Supply
    additional physical group digests for other exposed cases. A collision
    stops the design before solving. No replacements are selected by outcome.
    """
    if family not in ds.BENCHMARKS:
        raise ValueError("Unsupported benchmark family")
    used = {ds.text(row["group_id"]) for row in ds.sample_pool(family)}
    used.update(excluded)
    result: list[ds.Record] = []
    for role, count in COUNTS.items():
        for index in range(count):
            base = f"{PROTOCOL}:{SEED}:{family}:{role}:{index}"
            p = _parameters(family, role, index, base)
            group = ds.physical_id(family, p)
            if group in used:
                raise ValueError("Duplicate or previously exposed physical instance")
            used.add(group)
            result.append(
                {
                    "base_id": base,
                    "group_id": group,
                    "role": role,
                    "benchmark": family,
                    "parameters": p,
                }
            )
    return result
