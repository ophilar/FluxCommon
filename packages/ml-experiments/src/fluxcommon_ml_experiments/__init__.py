"""Model-independent dataset partition and evaluation contracts."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Iterable, Literal, Mapping


@dataclass(frozen=True)
class Sample:
    id: str
    split: str
    group: str | None = None


def partition_audit(samples: Iterable[Sample]) -> dict:
    """Return stable membership fingerprints and group overlap evidence.

    Sample IDs must be globally unique; group information is either complete
    or absent. Group overlap is reported, allowing an explicit caller policy.
    IDs must represent the true independent units of the dataset.
    """
    rows = tuple(samples)
    if not rows:
        raise ValueError("Dataset membership is empty")
    seen = set()
    partitions: dict[str, list[tuple[str, str | None]]] = {}
    groups: dict[str, set[str]] = {}
    grouped = rows[0].group is not None
    for row in rows:
        if not row.id.strip() or not row.split.strip():
            raise ValueError("Sample and split identifiers must be nonblank")
        if row.id in seen:
            raise ValueError(f"Duplicate sample ID: {row.id}")
        seen.add(row.id)
        if (row.group is not None) != grouped:
            raise ValueError("Group information must be complete or absent")
        partitions.setdefault(row.split, []).append((row.id, row.group))
        if row.group is not None:
            if not row.group.strip():
                raise ValueError("Group identifiers must be nonblank")
            groups.setdefault(row.group, set()).add(row.split)
    return {
        "splits": {
            split: {
                "count": len(members),
                "membership_sha256": sha256(json.dumps(sorted(members), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
            }
            for split, members in sorted(partitions.items())
        },
        "group_overlap": {group: sorted(splits) for group, splits in sorted(groups.items()) if len(splits) > 1} if grouped else None,
    }


@dataclass(frozen=True)
class Evaluation:
    """One model's metrics on a caller-identified immutable evaluation protocol.

    The protocol identity must bind membership, reference labels, metric
    definitions and preprocessing; membership alone does not establish parity.
    """

    candidate: str
    protocol_sha256: str
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.candidate.strip():
            raise ValueError("Candidate identity is required")
        if len(self.protocol_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.protocol_sha256):
            raise ValueError("Evaluation protocol requires a lowercase SHA-256")
        if not self.metrics or any(not name.strip() or isinstance(value, bool) or not isfinite(value) for name, value in self.metrics.items()):
            raise ValueError("Metrics must have nonblank names and finite numeric values")
        from types import MappingProxyType
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


def rank_candidates(evaluations: Iterable[Evaluation], metric: str, *, direction: Literal["minimize", "maximize"]) -> tuple[Evaluation, ...]:
    """Rank comparable validation evaluations, retaining ties in input order.

    Caller selects the validation protocol and metric before inspecting results;
    the protected test set must not be used to choose a model.
    """
    rows = tuple(evaluations)
    if not rows:
        raise ValueError("No evaluations to compare")
    if direction not in ("minimize", "maximize"):
        raise ValueError("Specify minimize or maximize")
    if len({row.candidate for row in rows}) != len(rows):
        raise ValueError("Candidate identities must be unique")
    if len({row.protocol_sha256 for row in rows}) != 1:
        raise ValueError("Evaluations use different protocols")
    if any(metric not in row.metrics for row in rows):
        raise ValueError(f"Metric missing: {metric}")
    return tuple(sorted(rows, key=lambda row: row.metrics[metric], reverse=direction == "maximize"))
