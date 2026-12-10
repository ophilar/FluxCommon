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


def evaluate_pareto_probes(frontier, probes, *, dimensions, timeout_seconds, node="node"):
    """Batch expected hypervolume gains and net values from a measured frontier.

    All utility axes are maximized in [0,1]. Each probe contains independent
    Gaussian channels (mean, sd, transform) and nonnegative cost expressed
    in the same normalized hypervolume units as the expected gain.
    The canonical JS engine compiles the uncovered frontier once per batch.
    Forecasts do not establish measured feasibility or global optimality.
    """
    result, = invoke_batch([_request("paretoProbeBatch", list(frontier),
                                    dimensions, list(probes))],
                           timeout_seconds=timeout_seconds, node=node)
    return result


def evaluate_pareto_lookahead(frontier, probes, posterior_covariances, *,
                             dimensions, fantasy_count, observation_mode,
                             timeout_seconds, node="node"):
    """Score the shared two-step Bellman approximation on a finite shortlist.

    Supply one joint cross-candidate covariance matrix per independent
    metric channel, matching the candidate forecasts' marginal variances.
    Choose exact observation or first-survival-censored explicitly. The
    latter models oversized early rejection of a media-style rate axis.
    Costs are normalized utility units; this is not an optimum certificate.
    """
    result, = invoke_batch([_request("paretoLookaheadBatch", list(frontier),
                                    dimensions, list(probes), list(posterior_covariances),
                                    fantasy_count, observation_mode)],
                           timeout_seconds=timeout_seconds, node=node)
    return result


def refine_pareto_lookahead(frontier, probes, posterior_covariances, *,
                           dimensions, initial_fantasy_count, max_fantasy_count,
                           absolute_tolerance, observation_mode, timeout_seconds,
                           node="node"):
    """Refine a nested lookahead estimate with explicit numerical tolerance.

    Returns a sign-support status and estimated best index, not a certified
    stopping decision. Unresolved estimates require further caller policy.
    """
    options = dict(initialFantasyCount=initial_fantasy_count,
                   maxFantasyCount=max_fantasy_count,
                   absoluteTolerance=absolute_tolerance,
                   observationMode=observation_mode)
    result, = invoke_batch([_request("paretoRefinementBatch", list(frontier),
                                    dimensions, list(probes), list(posterior_covariances),
                                    options)], timeout_seconds=timeout_seconds, node=node)
    return result


def _request(operation, *args):
    return {"operation": operation, "args": list(args)}


def _proposal_state(catalogue, trials, evaluation_budget, initial_index, timeout_seconds):
    candidates = tuple(catalogue)
    domain = set(candidates)
    if not candidates or len(domain) != len(candidates):
        raise ValueError("Require a nonempty catalogue of distinct hashable coordinates")
    if type(evaluation_budget) is not int or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    if type(initial_index) is not int or not 0 <= initial_index < len(candidates):
        raise ValueError("initial_index outside catalogue")
    training = [coordinate for coordinate, _ in trials]
    if len(set(training)) != len(training) or not set(training) <= domain:
        raise ValueError("Observed coordinates must be distinct members of the catalogue")
    if len(trials) > evaluation_budget:
        raise ValueError("Retained measurements exceed evaluation budget")
    seen = set(training)
    remaining = [coordinate for coordinate in candidates if coordinate not in seen]
    decision, = invoke_batch([_request("decideOptimizationStopping", {
        "catalogueSize": len(candidates), "resolvedCount": len(trials),
        "searchTimedOut": False,
        "noProbeFitsRemainingBudget": bool(remaining and len(trials) >= evaluation_budget),
    })], timeout_seconds=timeout_seconds)
    return candidates, training, remaining, decision


def _fit_predictions(training, remaining, channels, covariance, noise_variance,
                     timeout_seconds):
    """Shared matrix transport for one or more independent Gaussian channels."""
    train_kernel = [[covariance(a,b) for b in training] for a in training]
    predict_kernel = [[covariance(a,b) for b in training] for a in remaining]
    diagonal = [covariance(a,a) for a in remaining]
    requests = []
    for values, mean, scale in channels:
        requests.append(_request("fitGaussian", {
            "observations": [{"value": value} for value in values],
            "trainingMean": [mean] * len(training),
            "trainingCovariance": [[v * scale for v in row] for row in train_kernel],
            "predictionMean": [mean] * len(remaining),
            "predictionCovariance": [[v * scale for v in row] for row in predict_kernel],
            "predictionVariance": [v * scale for v in diagonal],
            "noiseVariance": noise_variance,
        }))
    return [result["predictions"] for result in invoke_batch(requests, timeout_seconds=timeout_seconds)]


def propose_catalogue(catalogue, observations, covariance, *, evaluation_budget,
                      initial_index, timeout_seconds, prior_mean=0.5,
                      noise_variance=1e-6):
    """Propose one coordinate from ordered, externally retained observations.

    No evaluation, storage or model promotion is performed. The caller owns
    the protocol identity and verifies every retained measurement before reuse.
    The budget counts total completed measurements, including prior history.
    """
    from math import isfinite

    if not isfinite(prior_mean) or not isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Invalid Gaussian prior")
    trials = [(coordinate, float(score)) for coordinate, score in observations]
    if any(not isfinite(score) or not 0 <= score <= 1 for _, score in trials):
        raise ValueError("Measured quality must be finite and normalized to [0,1]")
    candidates, training, remaining, decision = _proposal_state(
        catalogue, trials, evaluation_budget, initial_index, timeout_seconds)
    if decision["shouldStop"]:
        return {"coordinate": None, "stopping": decision}
    if not trials:
        return {"coordinate": candidates[initial_index], "stopping": decision}

    values = [value for _, value in trials]
    predictions, = _fit_predictions(training, remaining, [(values, prior_mean, 1)],
        covariance, noise_variance, timeout_seconds)
    incumbent = max(values)
    scores = invoke_batch([
        _request("boundedExpectedImprovement", incumbent, p["mean"], p["sd"], 1)
        for p in predictions
    ], timeout_seconds=timeout_seconds)
    return {"coordinate": remaining[max(range(len(remaining)), key=scores.__getitem__)],
            "stopping": decision}


def _constraint_spec(bounds, prior_means, prior_variances, noise_variance):
    from math import isfinite
    bounds = tuple(tuple(bound) for bound in bounds)
    means = tuple(prior_means)
    scales = tuple(prior_variances)
    if not bounds or len(bounds) != len(means) or len(bounds) != len(scales):
        raise ValueError("Require one bound and prior per constraint")
    if any(len(b) != 2 or not all(isfinite(v) for v in b) or b[0] >= b[1] for b in bounds):
        raise ValueError("Require finite increasing constraint intervals")
    if any(not isfinite(v) for v in means) or any(not isfinite(v) or v <= 0 for v in scales):
        raise ValueError("Invalid constraint prior")
    if not isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Invalid Gaussian observation noise")
    return bounds, means, scales


def propose_feasible_catalogue(catalogue, observations, covariance, *,
                               bounds, prior_means, prior_variances,
                               evaluation_budget, initial_index, timeout_seconds,
                               noise_variance=1e-6):
    """Rank pending coordinates by nominal independent Gaussian feasibility.

    Each observation contains a vector of measured signed, caller-scaled
    constraint metrics. Bounds and prior means use those same units;
    prior_variances multiply the supplied covariance per channel. The
    probability is an acquisition score, not calibrated joint evidence.
    """
    from math import isfinite
    bounds, means, scales = _constraint_spec(bounds, prior_means, prior_variances,
                                            noise_variance)
    trials = [(coordinate, tuple(float(v) for v in values)) for coordinate, values in observations]
    if any(len(values) != len(bounds) or not all(isfinite(v) for v in values)
           for _, values in trials):
        raise ValueError("Invalid measured constraint vector")
    candidates, training, remaining, decision = _proposal_state(
        catalogue, trials, evaluation_budget, initial_index, timeout_seconds)
    if decision["shouldStop"]:
        return {"coordinate": None, "stopping": decision}
    if not trials:
        return {"coordinate": candidates[initial_index], "stopping": decision}

    channels = [([values[i] for _, values in trials], means[i], scales[i])
                for i in range(len(bounds))]
    predictions = _fit_predictions(training, remaining, channels, covariance,
                                   noise_variance, timeout_seconds)
    intervals = [{"lower": lo, "upper": hi} for lo, hi in bounds]
    scores = invoke_batch([
        _request("gaussianRectangleLogProbability", list(marginals), intervals)
        for marginals in zip(*predictions, strict=True)
    ], timeout_seconds=timeout_seconds)
    return {"coordinate": remaining[max(range(len(remaining)), key=scores.__getitem__)],
            "stopping": decision}


def _run_catalogue(catalogue, evaluate, propose, normalize, covariance, options):
    candidates = tuple(catalogue)
    trials = []
    while True:
        proposal = propose(candidates, trials, covariance, **options)
        decision = proposal["stopping"]
        if decision["shouldStop"]:
            return trials, decision
        chosen = proposal["coordinate"]
        trials.append((chosen, normalize(evaluate(chosen))))


def search_catalogue(catalogue, evaluate, covariance, *, evaluation_budget,
                     initial_index, timeout_seconds, prior_mean=0.5,
                     noise_variance=1e-6):
    """Run the same proposal policy with a synchronous caller-owned evaluator.

    Every successful evaluation consumes one slot. Errors propagate; only
    measured results establish the incumbent. Catalogue order breaks ties.
    """
    trials, decision = _run_catalogue(catalogue, evaluate, propose_catalogue, float, covariance,
        dict(evaluation_budget=evaluation_budget, initial_index=initial_index,
             timeout_seconds=timeout_seconds, prior_mean=prior_mean, noise_variance=noise_variance))
    best, score = max(trials, key=lambda row: row[1])
    return {"coordinate": best, "quality": score, "trials": trials, "stopping": decision}


def search_feasible_catalogue(catalogue, evaluate, covariance, *,
                              bounds, prior_means, prior_variances,
                              evaluation_budget, initial_index, timeout_seconds,
                              noise_variance=1e-6):
    """Search measured vector constraints under the same total budget.

    Report the best measured squared interval violation and first measured
    feasible evaluation. The search retains full budget semantics for
    comparisons; measured feasibility does not certify global optimality.
    """
    bounds, means, scales = _constraint_spec(bounds, prior_means, prior_variances,
                                            noise_variance)
    trials, decision = _run_catalogue(
        catalogue, evaluate, propose_feasible_catalogue,
        lambda values: tuple(float(v) for v in values), covariance,
        dict(bounds=bounds, prior_means=means, prior_variances=scales,
             evaluation_budget=evaluation_budget, initial_index=initial_index,
             timeout_seconds=timeout_seconds, noise_variance=noise_variance))

    def violation(values):
        return sum(max(lo - v, v - hi, 0.0) ** 2
                   for v, (lo, hi) in zip(values, bounds, strict=True))

    best, values = min(trials, key=lambda row: violation(row[1]))
    first = next((i for i, (_, v) in enumerate(trials, 1) if violation(v) == 0), None)
    return {"coordinate": best, "values": values, "violation": violation(values),
            "feasible": first is not None, "first_feasible_evaluation": first,
            "trials": trials, "stopping": decision}
