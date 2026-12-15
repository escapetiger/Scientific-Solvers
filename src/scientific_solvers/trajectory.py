"""Query-only trajectory decisions and offline calibration on independent groups."""

from collections.abc import Mapping
from dataclasses import dataclass

from scientific_solvers import dataset as ds
from scientific_solvers.contracts import finite_number
from scientific_solvers.splits import proposed_groups
from scientific_solvers.strategy import Trace

POLICIES = {
    "heat": "p1-32-be64-energy-defect-v1",
    "transport": "p0-512-periodic-flux-defect-v1",
}


@dataclass(frozen=True)
class TrajectoryGate:
    family: str
    cutoff: float | None

    def __post_init__(self) -> None:
        if self.family not in POLICIES or (
            self.cutoff is not None
            and (not finite_number(self.cutoff) or not 0 <= self.cutoff <= 0.05)
        ):
            raise ValueError("Invalid trajectory gate")

    def allows(self, score: float | None, *, supported: bool) -> bool:
        return (
            supported
            and self.cutoff is not None
            and score is not None
            and finite_number(score)
            and 0 <= score <= self.cutoff
        )


def _allocation(family: str) -> list[str]:
    if family not in POLICIES:
        raise ValueError("Expected a transient benchmark")
    return [
        ds.text(g["group_id"])
        for g in proposed_groups(family)
        if g["role"] == "calibration"
    ]


def fit_trajectory(
    family: str,
    scores: Mapping[str, tuple[float, float]],
    *,
    model_sha256: str,
    dataset_sha256: str,
    source_sha256: str,
) -> ds.Record:
    """Offline only. Each pair is maximum indicator and worst post-initial error."""
    members = _allocation(family)
    if len(scores) != 64 or set(scores) != set(members):
        raise ValueError("Need every designated calibration trajectory exactly once")
    excess = []
    for score, error in scores.values():
        if (
            not finite_number(score)
            or not finite_number(error)
            or min(score, error) < 0
        ):
            raise ValueError("Invalid trajectory score or error")
        excess.append(error - score)
    # Finite-sample upper rank ceil(0.95 * 65). Keep the original cap.
    margin = max(0.0, sorted(excess)[61])
    threshold = 0.05 - margin
    gate = TrajectoryGate(family, threshold if threshold >= 0 else None)
    accepted = [e for s, e in scores.values() if gate.allows(s, supported=True)]
    return {
        "family": family,
        "policy": POLICIES[family],
        "target": 0.05,
        "allocation_sha256": ds.digest(ds.encode(members)),
        "model_sha256": ds._hash(model_sha256),
        "dataset_sha256": ds._hash(dataset_sha256),
        "source_sha256": ds._hash(source_sha256),
        "count": len(scores),
        "rank": 62,
        "margin": margin,
        "cutoff": gate.cutoff,
        "accepted": len(accepted),
        "false_accepts": sum(e > 0.05 for e in accepted),
        "worst_error": max(e for s, e in scores.values()),
        "highest_score": max(s for s, e in scores.values()),
    }


def restore_gate(
    family: str,
    record: ds.Record,
    *,
    model_sha256: str,
    dataset_sha256: str,
    source_sha256: str,
) -> TrajectoryGate:
    """Check a trusted record against the actual artifacts before the first query."""
    members = _allocation(family)
    margin = ds.number(record["margin"])
    expected = 0.05 - margin if margin <= 0.05 else None
    if (
        record.get("family") != family
        or record.get("policy") != POLICIES[family]
        or record.get("model_sha256") != ds._hash(model_sha256)
        or record.get("dataset_sha256") != ds._hash(dataset_sha256)
        or record.get("source_sha256") != ds._hash(source_sha256)
        or record.get("allocation_sha256") != ds.digest(ds.encode(members))
        or record.get("target") != 0.05
        or record.get("count") != 64
        or record.get("rank") != 62
        or margin < 0
        or record["cutoff"] != expected
    ):
        raise ValueError("Incompatible trajectory calibration")
    return TrajectoryGate(
        family, None if expected is None else ds.number(record["cutoff"])
    )


class Suffix:
    """A rejected step switches the remaining trajectory at most twice.

    The caller owns the old state. Only a successful step can replace it.
    No switch ever advances the step index.
    """

    def __init__(
        self, trace: Trace, gate: TrajectoryGate | None, supported: bool
    ) -> None:
        self.trace = trace
        self.method = trace.method
        self.supported = supported
        self.gate = gate
        if self.method == "classical":
            self.mode = "classical"
        elif self.method == "corrected":
            self.mode = "correction"
            trace.decide("CORRECT", "Unconditional global correction", step=1)
        else:
            if gate is None or gate.family != trace.family or self.method == "neural":
                raise ValueError("Need the matching trajectory gate")
            self.mode = "proposal"
            trace.evidence.update(
                policy=POLICIES[trace.family],
                threshold=gate.cutoff,
                in_domain=supported,
            )

    def reliable(self, score: float | None) -> bool:
        return (
            self.method != "no_gate"
            and self.gate is not None
            and self.gate.allows(score, supported=self.supported)
        )

    def reject(self, step: int, reason: str) -> bool:
        """Return whether a different solver can retry this same step."""
        if self.method in ("classical", "corrected") or self.mode == "fallback":
            return False
        if self.mode == "proposal" and self.method != "no_correction":
            self.mode = "correction"
            self.trace.decide("CORRECT", reason, step=step, restart_from=step - 1)
            return True
        if self.method == "no_fallback":
            return False
        self.mode = "fallback"
        self.trace.decide("FALLBACK", reason, step=step, restart_from=step - 1)
        return True

    def complete(self, step: int) -> None:
        if self.method not in ("classical", "corrected"):
            self.trace.validation = "PASS"
            self.trace.decide(
                "ACCEPT", "All required steps committed", step=step, mode=self.mode
            )
