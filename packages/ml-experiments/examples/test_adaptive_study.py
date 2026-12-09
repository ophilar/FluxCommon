"""Optional integration test with actual native Optuna storage and artifacts."""
import hashlib
import math
from pathlib import Path
import tempfile
import unittest

from fluxcommon_ml_experiments.optuna_workflow import optimize_adaptive_study, publish_checkpoint


class AdaptiveStudyTest(unittest.TestCase):
    def test_resume_and_checkpoint_admission(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            manifest = {
                "direction": "maximize", "grid": {"x": [0, 1, 2, 3]},
                "seed": 7, "metric": "synthetic_quality", "source": "synthetic-v1",
                "adaptive": {"initial_index": 0, "prior_mean": .5,
                             "noise_variance": 1e-6,
                             "covariance_sha256": hashlib.sha256(b"test-rbf-v1").hexdigest()},
            }
            evaluated = []
            def covariance(a, b):
                return math.exp(-.5 * (a[0]-b[0])**2)
            def objective(trial, store):
                x = trial.params["x"]
                evaluated.append(x)
                checkpoint = root / "state.bin"
                checkpoint.write_bytes(bytes([x]))
                publish_checkpoint(trial, store, checkpoint)
                return 1 / (1 + (x-2)**2)
            def run(budget, protocol=manifest, db="study.db"):
                return optimize_adaptive_study("model", root / db, protocol,
                    objective, covariance, evaluation_budget=budget, timeout_seconds=10)
            first = run(2)
            self.assertEqual(first["trials"], 2)
            final = run(4)
            self.assertEqual(final["best_params"], {"x": 2})
            self.assertEqual(final["best_value"], 1)
            self.assertEqual(len(set(evaluated)), 4)
            self.assertEqual(run(4), final)
            self.assertEqual(len(evaluated), 4)
            prefix = evaluated.copy()
            evaluated.clear()
            self.assertEqual(run(4, db="fresh.db"), final)
            self.assertEqual(evaluated, prefix)
            with self.assertRaisesRegex(ValueError, "different or unbound protocol"):
                run(4, {**manifest, "seed": 8})
            artifact = next((root / "study.db.artifacts").iterdir())
            artifact.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Checkpoint digest mismatch"):
                run(4)


if __name__ == "__main__":
    unittest.main()
