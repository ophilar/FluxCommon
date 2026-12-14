"""Matched workload evaluation; scheduling and qualification remain caller-owned."""
from dataclasses import dataclass
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Literal, Mapping, TypeVar

from . import Evaluation

T = TypeVar("T")


@dataclass(frozen=True)
class PairedComparison:
    count: int
    baseline_mean: float
    candidate_mean: float
    mean_improvement: float
    improvement_stdev: float | None
    worst_improvement: float


def run_benchmark(candidate: str, protocol_sha256: str, workloads: Mapping[str, T],
                  evaluate: Callable[[T], Mapping[str, float]], *,
                  publish: Callable[[str, Evaluation], None] | None = None) -> dict[str, Evaluation]:
    """Evaluate each caller-owned case once; wall time includes evaluator work.

    Encode repetitions in case IDs and bind workloads, environment, timing
    scope, metrics and reference inputs in the protocol. GPU evaluators must
    synchronize before returning. No warmup, retry or budget is implicit.
    When supplied, publish receives each validated result before the next case;
    publication failures propagate. Persistence and resume remain caller-owned.
    """
    if not workloads or any(not case.strip() for case in workloads):
        raise ValueError("Benchmark requires nonblank workload identities")
    # Validate identity before executing any workload.
    Evaluation(candidate, protocol_sha256, {"wall_seconds": 0.0})
    results = {}
    for case, workload in workloads.items():
        started = perf_counter()
        metrics = dict(evaluate(workload))
        elapsed = perf_counter() - started
        if "wall_seconds" in metrics:
            raise ValueError("wall_seconds is reserved for runner timing")
        result = Evaluation(candidate, protocol_sha256,
                            {**metrics, "wall_seconds": elapsed})
        if publish is not None:
            publish(case, result)
        results[case] = result
    return results


def compare_paired(baseline: Mapping[str, Evaluation], candidate: Mapping[str, Evaluation],
                   metric: str, *, direction: Literal["minimize", "maximize"]) -> PairedComparison:
    """Compare exact case pairs; positive improvement always favors candidate.

    Dispersion describes observed paired differences, not a confidence bound.
    A caller must establish representative sampling and a qualification policy.
    """
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Comparison requires identical nonempty workload identities")
    if direction not in ("minimize", "maximize"):
        raise ValueError("Specify minimize or maximize")
    if any(not case.strip() for case in baseline):
        raise ValueError("Workload identities must be nonblank")
    left, right = tuple(baseline.values()), tuple(candidate.values())
    if len({row.protocol_sha256 for row in (*left, *right)}) != 1:
        raise ValueError("Evaluations use different protocols")
    if any(len({row.candidate for row in rows}) != 1 for rows in (left, right)):
        raise ValueError("Each benchmark must identify one candidate")
    if any(metric not in row.metrics for row in (*left, *right)):
        raise ValueError(f"Metric missing: {metric}")
    a = [baseline[case].metrics[metric] for case in baseline]
    b = [candidate[case].metrics[metric] for case in baseline]
    sign = 1 if direction == "maximize" else -1
    deltas = [sign * (y - x) for x, y in zip(a, b)]
    from math import isfinite
    if not all(map(isfinite, deltas)):
        raise ValueError("Nonfinite paired difference")
    return PairedComparison(len(a), mean(a), mean(b), mean(deltas),
                            stdev(deltas) if len(a) > 1 else None, min(deltas))
