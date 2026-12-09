import math
import subprocess
import unittest

from fluxcommon_optimization import invoke_batch


class OptimizationTransportTests(unittest.TestCase):
    def invoke(self, *requests):
        return invoke_batch(requests, timeout_seconds=10)

    def test_batch_and_stopping(self):
        out = self.invoke(
            {"operation": "boundedExpectedImprovement", "args": [.9, .9, .1, 1]},
            {"operation": "logBoundedExpectedImprovement", "args": [1, .9, .1, 1]},
            {"operation": "decideOptimizationStopping", "args": [{
                "catalogueSize": 10, "resolvedCount": 4,
                "searchTimedOut": False, "noProbeFitsRemainingBudget": False,
            }]},
            {"operation": "dispatchBudgetBlock", "args": [10]},
        )
        self.assertAlmostEqual(out[0], .0315627, places=6)
        self.assertEqual(out[1], -math.inf)
        self.assertEqual(out[2]["reason"], "unresolved-measurements")
        self.assertIsNone(out[3])

    def test_gaussian_batch_with_exact_and_censored_evidence(self):
        model = {
            "observations": [{"value": 2}],
            "trainingMean": [0],
            "trainingCovariance": [[1]],
            "predictionMean": [0, 0],
            "predictionCovariance": [[1], [0]],
            "predictionVariance": [1, 1],
            "noiseVariance": .01,
        }
        exact, censored = self.invoke(
            {"operation": "fitGaussian", "args": [model]},
            {"operation": "fitGaussian", "args": [
                {**model, "observations": [{"value": 2, "censored": True}]}
            ]},
        )
        self.assertAlmostEqual(exact["predictions"][0]["mean"], 2 / 1.01)
        self.assertAlmostEqual(exact["predictions"][0]["sd"], math.sqrt(.01 / 1.01))
        self.assertEqual(exact["predictions"][1], {"mean": 0, "sd": 1})
        self.assertGreater(censored["predictions"][0]["mean"], 2)
        self.assertGreater(censored["predictions"][0]["sd"], exact["predictions"][0]["sd"])

    def test_invalid_requests_fail(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke({"operation": "unknown", "args": []})
        with self.assertRaises(ValueError):
            self.invoke({"operation": "logNormalCdf", "args": [math.nan]})


if __name__ == "__main__":
    unittest.main()
