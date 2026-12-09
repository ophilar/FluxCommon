import math
import subprocess
import unittest

from fluxcommon_optimization import invoke_batch, evaluate_pareto_probes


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

    def test_pareto_probe_batch_uses_canonical_compiled_gain(self):
        frontier = [[.5, .5], [.25, .75]]
        probes = [
            {"channels": [{"mean": .8, "sd": 0, "transform": "identity"},
                          {"mean": .8, "sd": 0, "transform": "identity"}], "cost": .2},
            {"channels": [{"mean": -.5, "sd": .25, "transform": "survival"},
                          {"mean": .2, "sd": .1, "transform": "inverse-exp"}], "cost": .05},
            {"channels": [{"mean": .1, "sd": 0, "transform": "identity"},
                          {"mean": .1, "sd": 0, "transform": "identity"}], "cost": .01},
        ]
        boxes, = self.invoke({"operation": "uncoveredParetoBoxes", "args": [frontier, 2]})
        out = evaluate_pareto_probes(frontier, probes, dimensions=2, timeout_seconds=10)
        self.assertAlmostEqual(out[0]["expectedGain"], .8*.8 - (.5*.5 + .25*.25))
        self.assertAlmostEqual(out[0]["netValue"], out[0]["expectedGain"] - .2)
        self.assertEqual(out[2], {"expectedGain": 0, "netValue": -.01})
        for probe, row in zip(probes, out, strict=True):
            gain, = self.invoke({"operation": "expectedParetoGain", "args": [boxes, probe["channels"]]})
            net, = self.invoke({"operation": "bayesianProbeValue", "args": [gain, probe["cost"]]})
            self.assertEqual(row, {"expectedGain": gain, "netValue": net})
        self.assertEqual(evaluate_pareto_probes(frontier, [], dimensions=2, timeout_seconds=10), [])

    def test_pareto_probe_batch_rejects_invalid_forecasts(self):
        for channels, cost in [
            ([{"mean": 0, "sd": -1, "transform": "identity"}], 0),
            ([{"mean": 0, "sd": 1, "transform": "unknown"}], 0),
            ([{"mean": 0, "sd": 1, "transform": "identity"}], -1),
            ([], 0),
        ]:
            with self.subTest(channels=channels, cost=cost), self.assertRaises(subprocess.CalledProcessError):
                evaluate_pareto_probes([], [{"channels": channels, "cost": cost}],
                                      dimensions=1, timeout_seconds=10)

    def test_invalid_requests_fail(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke({"operation": "unknown", "args": []})
        with self.assertRaises(ValueError):
            self.invoke({"operation": "logNormalCdf", "args": [math.nan]})


if __name__ == "__main__":
    unittest.main()
