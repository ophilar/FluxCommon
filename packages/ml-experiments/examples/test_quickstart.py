"""Optional integration test: real training, persistence and protocol admission."""
import gc
import json
import warnings
from contextlib import ExitStack
from hashlib import sha256
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import optuna
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from quickstart import dataset, SEED
from fluxcommon_ml_experiments.optuna_workflow import open_grid_study, publish_checkpoint

SCRIPT = Path(__file__).with_name("quickstart.py")


class QuickstartTest(unittest.TestCase):
    def test_native_minimization_with_caller_owned_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            db = Path(root) / "native.db"
            manifest = {"direction": "minimize", "grid": {"x": [1, 2]}, "seed": 7,
                        "metric": "squared_error", "source": "synthetic-native-test"}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with open_grid_study("native", db, manifest) as (study, store):
                    def objective(trial):
                        x = trial.suggest_categorical("x", manifest["grid"]["x"])
                        checkpoint = Path(root) / "state.bin"
                        checkpoint.write_bytes(str(x).encode() * (1024 * 1024 + 1))
                        publish_checkpoint(trial, store, checkpoint)
                        return (x - 1) ** 2

                    study.optimize(objective, n_trials=2)
                with open_grid_study("native", db, manifest) as (reopened, _):
                    self.assertEqual(reopened.best_value, 0)
                    self.assertEqual(len(reopened.trials), 2)
                with self.assertRaisesRegex(ValueError, "different or unbound protocol"):
                    with open_grid_study("native", db, {**manifest, "seed": 8}):
                        self.fail("Changed protocol was admitted")
                with self.assertRaisesRegex(RuntimeError, "caller failed"):
                    with open_grid_study("native", db, manifest):
                        raise RuntimeError("caller failed")
                del study, reopened, objective
                gc.collect()
                self.assertFalse([w.message for w in caught if issubclass(w.category, ResourceWarning)])


    def test_vision_and_text_resume(self):
        with tempfile.TemporaryDirectory() as root, ExitStack() as cleanup:
            db = Path(root) / "studies.db"

            def invoke(task, budget):
                return subprocess.run([sys.executable, str(SCRIPT), "--task", task,
                                       "--db", str(db), "--trials", str(budget)],
                                      capture_output=True, text=True, timeout=120)

            def result(task, budget):
                process = invoke(task, budget)
                self.assertEqual(process.returncode, 0, process.stderr)
                return json.loads(process.stdout)

            initial = result("vision", 2)
            completed = result("vision", 4)
            self.assertEqual(initial["trials"], 2)
            self.assertEqual(completed["trials"], 4)
            self.assertEqual(initial["protocol_sha256"], completed["protocol_sha256"])
            self.assertEqual(result("vision", 4), completed)
            text = result("text", 4)
            self.assertEqual(text["trials"], 4)
            self.assertNotEqual(text["protocol_sha256"], completed["protocol_sha256"])
            self.assertFalse(text["test_evaluated"])
            self.assertFalse(completed["test_evaluated"])
            self.assertGreater(completed["ranking"][0]["macro_f1"], 0.8)
            self.assertGreater(text["ranking"][0]["macro_f1"], 0.8)

            storage = optuna.storages.RDBStorage(f"sqlite:///{db.as_posix()}")
            cleanup.callback(storage.engine.dispose)
            cleanup.callback(storage.remove_session)
            study = optuna.load_study(study_name="vision", storage=storage)
            self.assertEqual(len({(t.params["model"], t.params["C"]) for t in study.trials}), 4)
            # Read the actual persisted checkpoints via the native artifact API.
            artifact_root = db.with_name(db.name + ".artifacts")
            store = optuna.artifacts.FileSystemArtifactStore(artifact_root)
            for task in ("vision", "text"):
                current = optuna.load_study(study_name=task, storage=storage)
                x, y = dataset(task)
                _, remaining = train_test_split(list(range(len(y))), test_size=0.4,
                                                random_state=SEED, stratify=y)
                validation, _ = train_test_split(remaining, test_size=0.5, random_state=SEED,
                                                 stratify=[y[i] for i in remaining])
                for trial in current.trials:
                    metadata = optuna.artifacts.get_all_artifact_meta(trial, storage=storage)
                    self.assertEqual(len(metadata), 1)
                    checkpoint = Path(root) / f"{task}-{trial.number}.pkl"
                    optuna.artifacts.download_artifact(artifact_store=store, file_path=str(checkpoint),
                                                       artifact_id=metadata[0].artifact_id)
                    raw = checkpoint.read_bytes()
                    self.assertEqual(sha256(raw).hexdigest(), trial.user_attrs["checkpoint_sha256"])
                    # Trusted local test artifact created by this test's subprocess.
                    model = pickle.loads(raw)
                    prediction = model.predict([x[i] for i in validation])
                    target = [y[i] for i in validation]
                    self.assertEqual(f1_score(target, prediction, average="macro"), trial.value)
                    self.assertEqual(accuracy_score(target, prediction), trial.user_attrs["accuracy"])
            self.assertEqual(len(list(artifact_root.iterdir())), 8)
            # An existing directory alone is insufficient evidence of intact artifacts.
            artifact = artifact_root / optuna.artifacts.get_all_artifact_meta(study.trials[0], storage=storage)[0].artifact_id
            original = artifact.read_bytes()
            artifact.write_bytes(original + b"corruption")
            rejected = invoke("vision", 4)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Checkpoint digest mismatch", rejected.stderr)
            artifact.unlink()
            rejected = invoke("vision", 4)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("ArtifactNotFound", rejected.stderr)
            artifact.write_bytes(original)
            self.assertEqual(result("vision", 4), completed)
            missing = artifact_root.with_name("moved-artifacts")
            artifact_root.rename(missing)
            rejected = invoke("vision", 4)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("requires its artifact store", rejected.stderr)
            missing.rename(artifact_root)
            study.set_user_attr("protocol", {})
            rejected = invoke("vision", 4)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("different or unbound protocol", rejected.stderr)
            self.assertEqual(len(study.trials), 4)


if __name__ == "__main__":
    unittest.main()
