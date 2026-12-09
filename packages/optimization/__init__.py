"""Python transport for the canonical JavaScript optimization primitives."""
import json
from pathlib import Path
import subprocess

_BRIDGE = Path(__file__).with_name("bridge.mjs")


def _decode(value):
    if set(value) == {"$number"}:
        if value["$number"] == "Infinity":
            return float("inf")
        if value["$number"] == "-Infinity":
            return float("-inf")
        raise ValueError("Invalid nonfinite-number response")
    return value


def invoke_batch(requests, *, timeout_seconds, node="node"):
    """Execute a JSON-compatible batch using the installed shared engine.

    A request is {"operation": name, "args": [...]}. Finite input numbers are
    required; omit optional trailing arguments and unbounded interval ends.
    The Node runtime must be installed and approved by the consumer.
    Errors, timeouts and missing runtimes propagate; no alternate solver runs.
    """
    payload = json.dumps(list(requests), allow_nan=False, separators=(",", ":"))
    result = subprocess.run(
        [node, str(_BRIDGE)],
        input=payload,
        encoding="utf-8",
        capture_output=True,
        check=True,
        timeout=timeout_seconds,
    )
    return json.loads(result.stdout, object_hook=_decode)


def search_catalogue(catalogue, evaluate, covariance, *, evaluation_budget,
                     initial_index, timeout_seconds, prior_mean=0.5,
                     noise_variance=1e-6):
    """Maximize measured quality in [0,1] over distinct finite coordinates.

    The caller supplies the legal domain, evaluator, covariance and prior.
    Every successful evaluation consumes one slot; evaluator errors propagate.
    Only measured results establish the incumbent; no calibrated certificate
    is implied by the surrogate. Catalogue order breaks exact score ties.
    """
    from math import isfinite

    candidates = tuple(catalogue)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Require a nonempty catalogue of distinct hashable coordinates")
    if type(evaluation_budget) is not int or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    if type(initial_index) is not int or not 0 <= initial_index < len(candidates):
        raise ValueError("initial_index outside catalogue")
    if not isfinite(prior_mean) or not isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Invalid Gaussian prior")
    remaining = list(candidates)
    trials = []
    chosen = remaining[initial_index]

    def request(operation, *args):
        return {"operation": operation, "args": list(args)}

    def invoke(*requests):
        return invoke_batch(requests, timeout_seconds=timeout_seconds)

    while True:
        score = float(evaluate(chosen))
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Measured quality must be finite and normalized to [0,1]")
        trials.append((chosen, score))
        remaining.remove(chosen)
        decision, = invoke(request("decideOptimizationStopping", {
            "catalogueSize": len(candidates), "resolvedCount": len(trials),
            "searchTimedOut": False,
            "noProbeFitsRemainingBudget": bool(remaining and len(trials) >= evaluation_budget),
        }))
        if decision["shouldStop"]:
            break
        training = [model for model, _ in trials]
        fit, = invoke(request("fitGaussian", {
            "observations": [{"value": value} for _, value in trials],
            "trainingMean": [prior_mean] * len(training),
            "trainingCovariance": [[covariance(a,b) for b in training] for a in training],
            "predictionMean": [prior_mean] * len(remaining),
            "predictionCovariance": [[covariance(a,b) for b in training] for a in remaining],
            "predictionVariance": [covariance(a,a) for a in remaining],
            "noiseVariance": noise_variance,
        }))
        incumbent = max(value for _, value in trials)
        scores = invoke(*[
            request("boundedExpectedImprovement", incumbent, p["mean"], p["sd"], 1)
            for p in fit["predictions"]
        ])
        chosen = remaining[max(range(len(remaining)), key=scores.__getitem__)]
    best, score = max(trials, key=lambda row: row[1])
    return {"coordinate": best, "quality": score, "trials": trials, "stopping": decision}
