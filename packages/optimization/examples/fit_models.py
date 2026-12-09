"""Synthetic inverse problem: infer a small polynomial model from observations.

The evaluator and kernel belong to the problem; FluxCommon owns fitting,
acquisition and stopping. No training labels enter the Gaussian prior.
"""
from dataclasses import dataclass
from itertools import product
from math import exp
import json

from fluxcommon_optimization import invoke_batch


@dataclass(frozen=True)
class Model:
    slope: int
    curvature: int

    def predict(self, x):
        return self.slope * x + self.curvature * x * x


def quality(model, observations):
    mse = sum((model.predict(x) - y) ** 2 for x, y in observations) / len(observations)
    return 1 / (1 + mse)


def covariance(a, b):
    # This example's declared unit-bandwidth RBF kernel on coefficient space.
    return exp(-0.5 * ((a.slope - b.slope) ** 2 + (a.curvature - b.curvature) ** 2))


def request(operation, *args):
    return {"operation": operation, "args": list(args)}


def fit_models(*, evaluation_budget):
    if not isinstance(evaluation_budget, int) or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    # Synthetic ground truth: y = x + 2*x*x. Evaluation only sees this dataset.
    observed = ((-2, 6), (-1, 1), (1, 3), (2, 10))
    catalogue = list(Model(*pair) for pair in product(range(3), repeat=2))
    remaining = catalogue.copy()
    trials = []
    # An explicit cold-start coordinate, rather than a pre-known optimum.
    chosen = remaining[0]
    while True:
        score = quality(chosen, observed)
        trials.append((chosen, score))
        remaining.remove(chosen)
        decision, = invoke_batch([request("decideOptimizationStopping", {
            "catalogueSize": len(catalogue), "resolvedCount": len(trials),
            "searchTimedOut": False,
            "noProbeFitsRemainingBudget": bool(remaining and len(trials) >= evaluation_budget),
        })], timeout_seconds=10)
        if decision["shouldStop"]:
            break
        training = [model for model, _ in trials]
        model_input = {
            "observations": [{"value": value} for _, value in trials],
            "trainingMean": [0.5] * len(training),
            "trainingCovariance": [[covariance(a,b) for b in training] for a in training],
            "predictionMean": [0.5] * len(remaining),
            "predictionCovariance": [[covariance(a,b) for b in training] for a in remaining],
            "predictionVariance": [1.0] * len(remaining),
            "noiseVariance": 1e-6,
        }
        fit, = invoke_batch([request("fitGaussian", model_input)], timeout_seconds=10)
        incumbent = max(value for _, value in trials)
        scores = invoke_batch([
            request("boundedExpectedImprovement", incumbent, p["mean"], p["sd"], 1)
            for p in fit["predictions"]
        ], timeout_seconds=10)
        chosen = remaining[max(range(len(remaining)), key=scores.__getitem__)]
    best, score = max(trials, key=lambda row: row[1])
    return {
        "parameters": {"slope": best.slope, "curvature": best.curvature},
        "quality": score, "validation_quality": quality(best, ((-3, 15), (3, 21))),
        "evaluations": len(trials), "unique_evaluations": len(set(model for model, _ in trials)),
        "stopping": decision,
    }


if __name__ == "__main__":
    print(json.dumps(fit_models(evaluation_budget=9), indent=2))
