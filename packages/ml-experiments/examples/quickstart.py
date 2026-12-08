"""Two local ML workflows using native scikit-learn and Optuna APIs."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import pickle
from tempfile import TemporaryDirectory

from sklearn.datasets import load_digits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from fluxcommon_ml_experiments import Evaluation, Sample, partition_audit, rank_candidates
from fluxcommon_ml_experiments import optuna_workflow
from fluxcommon_ml_experiments.optuna_workflow import open_grid_study, publish_checkpoint

SEED = 42
GRID = {"model": ["logistic", "linear-svm"], "C": [0.1, 1.0]}


def dataset(task):
    if task == "vision":
        data = load_digits()
        return data.data.tolist(), data.target.tolist()
    # Original synthetic text, no external corpus or credentials.
    documents = []
    labels = []
    for i in range(120):
        label = i % 2
        topic = "garden flower soil" if label == 0 else "orbit rocket planet"
        documents.append(f"{topic} document {i}")
        labels.append(label)
    return documents, labels


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def run(task, db, trial_budget):
    x, y = dataset(task)
    indices = list(range(len(y)))
    train, remaining = train_test_split(indices, test_size=0.4, random_state=SEED, stratify=y)
    validation, test = train_test_split(remaining, test_size=0.5, random_state=SEED,
                                        stratify=[y[i] for i in remaining])
    splits = {"train": train, "validation": validation, "test": test}
    membership = partition_audit(Sample(str(i), split) for split, ids in splits.items() for i in ids)
    manifest = {
        "task": task, "dataset_sha256": fingerprint([x, y]), "membership": membership,
        "metric": "macro_f1", "direction": "maximize", "seed": SEED, "grid": GRID,
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "workflow_sha256": sha256(Path(optuna_workflow.__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("scikit-learn", "optuna", "fluxcommon-ml-experiments")},
        "python": platform.python_version(),
    }
    protocol = fingerprint(manifest)
    with open_grid_study(task, db, manifest) as (study, artifact_store):

        def objective(trial):
            kind = trial.suggest_categorical("model", GRID["model"])
            c = trial.suggest_categorical("C", GRID["C"])
            model = (LogisticRegression(C=c, max_iter=2000, random_state=SEED)
                     if kind == "logistic" else LinearSVC(C=c, random_state=SEED))
            features = StandardScaler() if task == "vision" else TfidfVectorizer()
            pipeline = make_pipeline(features, model)
            pipeline.fit([x[i] for i in train], [y[i] for i in train])
            prediction = pipeline.predict([x[i] for i in validation])
            target = [y[i] for i in validation]
            trial.set_user_attr("accuracy", float(accuracy_score(target, prediction)))
            # The model is locally generated and trusted. Never unpickle external artifacts.
            with TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "pipeline.pkl"
                with checkpoint.open("wb") as stream:
                    pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
                publish_checkpoint(trial, artifact_store, checkpoint)
            return float(f1_score(target, prediction, average="macro"))

        remaining_trials = len(GRID["model"]) * len(GRID["C"]) - len(study.trials)
        if remaining_trials > 0:
            study.optimize(objective, n_trials=min(trial_budget, remaining_trials))
        results = [Evaluation(str(t.number), protocol,
                              {"macro_f1": t.value, "accuracy": t.user_attrs["accuracy"]}) for t in study.trials]
        ranked = rank_candidates(results, "macro_f1", direction="maximize")
        print(json.dumps({"study": task, "protocol_sha256": protocol,
                          "trials": len(results), "ranking": [{"trial": r.candidate, **r.metrics} for r in ranked],
                          "test_evaluated": False}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("vision", "text"))
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--trials", required=True, type=int)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run(args.task, args.db, args.trials)


if __name__ == "__main__":
    main()
