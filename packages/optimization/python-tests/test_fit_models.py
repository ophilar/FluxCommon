import importlib.util
from pathlib import Path
import sys
import unittest


# Load only the synthetic example from source; the engine is imported from
# the installed wheel under test by the example itself.
path = Path(__file__).resolve().parents[1] / "examples" / "fit_models.py"
spec = importlib.util.spec_from_file_location("fit_models_example", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ModelConstructionTests(unittest.TestCase):
    def test_exhaustive_catalogue_recovers_synthetic_model_and_holdout(self):
        result = module.fit_models(evaluation_budget=9)
        self.assertEqual(result["parameters"], {"slope": 1, "curvature": 2})
        self.assertEqual(result["quality"], 1)
        self.assertEqual(result["validation_quality"], 1)
        self.assertEqual(result["evaluations"], 9)
        self.assertEqual(result["unique_evaluations"], 9)
        self.assertEqual(result["stopping"]["reason"], "catalogue-exhausted")
        self.assertFalse(result["stopping"]["optimalityCertified"])

    def test_bounded_search_retains_measured_result_without_certificate(self):
        result = module.fit_models(evaluation_budget=3)
        self.assertEqual(result["evaluations"], 3)
        self.assertEqual(result["unique_evaluations"], 3)
        self.assertGreaterEqual(result["quality"], module.quality(module.Model(0,0), ((-2,6),(-1,1),(1,3),(2,10))))
        self.assertEqual(result["stopping"]["reason"], "no-probe-fits-remaining-budget")
        self.assertFalse(result["stopping"]["optimalityCertified"])
