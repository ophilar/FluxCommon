"""Synthetic inverse problem: infer a small polynomial model from observations.

The evaluator and kernel belong to the problem; FluxCommon owns fitting,
acquisition and stopping. No training labels enter the Gaussian prior.
"""
from dataclasses import dataclass
from itertools import product
from math import exp
import json

from fluxcommon_optimization import search_catalogue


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


def fit_models(*, evaluation_budget):
    observed = ((-2, 6), (-1, 1), (1, 3), (2, 10))
    catalogue = list(Model(*pair) for pair in product(range(3), repeat=2))
    result = search_catalogue(catalogue, lambda model: quality(model, observed),
                              covariance, evaluation_budget=evaluation_budget,
                              initial_index=0, timeout_seconds=10)
    best, score = result["coordinate"], result["quality"]
    trials, decision = result["trials"], result["stopping"]
    return {
        "parameters": {"slope": best.slope, "curvature": best.curvature},
        "quality": score, "validation_quality": quality(best, ((-3, 15), (3, 21))),
        "evaluations": len(trials), "unique_evaluations": len(set(model for model, _ in trials)),
        "stopping": decision,
    }


if __name__ == "__main__":
    print(json.dumps(fit_models(evaluation_budget=9), indent=2))
