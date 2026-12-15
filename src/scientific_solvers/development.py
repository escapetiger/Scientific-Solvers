"""Disjoint, outcome-independent design for development comparisons only."""

from collections.abc import Iterator
from functools import lru_cache

from scientific_solvers import dataset as ds
from scientific_solvers.benchmark import INTERVENTIONS
from scientific_solvers.splits import _parameters, proposed_groups
from scientific_solvers.strategy import METHODS, VARIANTS, in_domain

PROFILES = ("id", "ood_parameter", "ood_condition", "ood_geometry")
PURPOSES = {"integration": 2, "rehearsal": 64}
SEED = 20261217
VERSION = "independent-development-v1"
ABLATIONS = VARIANTS[:-1]
REPEATS = ("cold", "warm-1", "warm-2", "warm-3")


def _make(purpose: str, family: str, profile: str, index: int) -> ds.Record:
    base = f"{VERSION}:{SEED}:{purpose}:{family}:{profile}:{index}"
    # Reuse the predeclared parameter ranges only. The draw key is independent.
    p = _parameters(family, "final_" + profile, index, base)
    if in_domain(family, p) != (profile == "id"):
        raise ValueError("Unexpected shift membership")
    return {
        "benchmark": family,
        "profile": profile,
        "purpose": purpose,
        "index": index,
        "parameters": p,
        "group_id": ds.physical_id(family, p),
    }


@lru_cache(maxsize=1)
def _prior() -> frozenset[str]:
    return frozenset(
        ds.text(g["group_id"])
        for f in ds.BENCHMARKS
        for g in [*ds.sample_pool(f), *proposed_groups(f)]
    )


def require_development(group: ds.Record) -> None:
    """Reject role relabelling or a different physical group before scoring."""
    purpose = ds.text(group.get("purpose"))
    family = ds.text(group.get("benchmark"))
    profile = ds.text(group.get("profile"))
    i = ds.integer(group.get("index"))
    if (
        purpose not in PURPOSES
        or family not in ds.BENCHMARKS
        or profile not in PROFILES
        or i >= PURPOSES[purpose]
        or group.get("group_id") in _prior()
        or ds.encode(group) != ds.encode(_make(purpose, family, profile, i))
    ):
        raise PermissionError("Only exact independent development groups are permitted")


def groups(purpose: str, *, excluded: frozenset[str] = frozenset()) -> list[ds.Record]:
    """Check all independent rosters against each other and historical identities."""
    if purpose not in PURPOSES:
        raise PermissionError("No access to a held-out test roster")
    seen = set(_prior() | excluded)
    result = []
    for scope, count in PURPOSES.items():
        for i in range(count):
            for profile in PROFILES:
                for family in ds.BENCHMARKS:
                    row = _make(scope, family, profile, i)
                    identity = ds.text(row["group_id"])
                    if identity in seen:
                        raise ValueError("Overlapping physical group")
                    seen.add(identity)
                    if scope == purpose:
                        result.append(row)
    return result


def sequence(group: ds.Record) -> tuple[str, ...]:
    """Balance each method position within family, shift and velocity sign."""
    require_development(group)
    i = ds.integer(group["index"])
    f = ds.BENCHMARKS.index(ds.text(group["benchmark"]))
    shift = PROFILES.index(ds.text(group["profile"]))
    methods = METHODS + ABLATIONS
    offset = (i // 2 + 3 * (i % 2) + f + 2 * shift) % len(methods)
    return methods[offset:] + methods[:offset]


def assignments(
    purpose: str, *, stress: bool = False
) -> Iterator[tuple[ds.Record, str, str | None]]:
    """One unit is an independent case and method, with all repeats attached."""
    for group in groups(purpose):
        if stress:
            if group["profile"] == "id" and ds.integer(group["index"]) < 2:
                for fault in INTERVENTIONS:
                    yield group, "hybrid", fault
                yield group, "no_fallback", "recover"
        else:
            for method in sequence(group):
                yield group, method, None


def allocation(purpose: str) -> ds.Record:
    pool = groups(purpose)
    order = [[g["group_id"], m] for g, m, _ in assignments(purpose)]
    faults = [[g["group_id"], m, f] for g, m, f in assignments(purpose, stress=True)]
    return {
        "purpose": purpose,
        "groups": len(pool),
        "groups_per_cell": PURPOSES[purpose],
        "groups_sha256": ds.digest(ds.encode(pool)),
        "order_sha256": ds.digest(ds.encode(order)),
        "faults_sha256": ds.digest(ds.encode(faults)),
        "primary_groups_by_method": len(pool),
        "method_groups": len(order),
        "stress": len(faults),
    }


def draft(policy_sha256: str, definition_sha256: str) -> ds.Record:
    """Reproducible proposal. No field access or authorization is conferred."""
    return {
        "status": "UNSIGNED_DEVELOPMENT_ONLY",
        "final_access": False,
        "hybrid_policy_sha256": ds._hash(policy_sha256),
        "test_definition_sha256": ds._hash(definition_sha256),
        "design": VERSION,
        "seed": SEED,
        "profiles": list(PROFILES),
        "families": list(ds.BENCHMARKS),
        "primary": list(METHODS),
        "attainment": "hybrid",
        "definition_method_alias": {"full_hybrid": "hybrid"},
        "variants": list(ABLATIONS),
        "stress": list(INTERVENTIONS),
        "stress_ablation": ["no_fallback", "recover"],
        "profiles_per_family": 4,
        "groups_per_profile": 64,
        "primary_queries": 3072,
        "primary_cells": 48,
        "repeats": list(REPEATS),
        "accuracy_repeat": "warm-1",
        "target": {"id": 0.05, "ood": 0.1},
        "seconds_per_query": 30,
        "peak_worker_bytes": 2**31,
        "resamples": 2000,
        "bootstrap_seed": 20261218,
        "allocations": [allocation(purpose) for purpose in PURPOSES],
        "retry": "No silent reruns. Preserve partial attempts. Never replace a failed group.",
    }
