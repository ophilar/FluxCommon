"""Small, equal-budget native grid versus adaptive ML qualification benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import math
import random
import time
import pickle

import optuna
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from fluxcommon_ml_experiments.optuna_workflow import (
    optimize_adaptive_study, publish_checkpoint, open_grid_study,
)


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, y = load_digits(return_X_y=True)
    train, rem = train_test_split(list(range(len(y))), test_size=.4,
                                 random_state=42, stratify=y)
    val, test = train_test_split(rem, test_size=.5, random_state=42, stratify=y[rem])
    grid = {"C": [.001, .01, .1, 1., 10., 100.],
            "model": ["logistic", "linear-svm"]}
    coords = [(c, m) for c in grid["C"] for m in grid["model"]]

    def kernel(a, b):
        return math.exp(-.5 * ((math.log10(a[0])-math.log10(b[0]))**2 + (a[1]!=b[1])))

    rows = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for seed in [0, 1, 2]:
            initial = random.Random(seed).randrange(len(coords))
            for method in ["grid", "adaptive"]:
                trace = []
                manifest = {
                    "direction": "maximize", "grid": grid, "seed": seed,
                    "metric": "macro_f1",
                    "dataset_sha256": sha256(X.tobytes()+y.tobytes()).hexdigest(),
                    "split_sha256": sha256(json.dumps([train,val,test]).encode()).hexdigest(),
                }

                def objective(trial, store):
                    c = trial.suggest_categorical("C", grid["C"])
                    m = trial.suggest_categorical("model", grid["model"])
                    estimator = (LogisticRegression(C=c, max_iter=2000, random_state=seed)
                                 if m == "logistic" else LinearSVC(C=c, random_state=seed))
                    pipe = make_pipeline(StandardScaler(), estimator)
                    pipe.fit(X[train], y[train])
                    score = float(f1_score(y[val], pipe.predict(X[val]), average="macro"))
                    # Trusted local temporary checkpoint; never deserialize outside this run.
                    p = root / "model.pkl"
                    p.write_bytes(pickle.dumps(pipe))
                    publish_checkpoint(trial, store, p)
                    trace.append({"C": c, "model": m, "macro_f1": score})
                    return score

                start = time.perf_counter()
                db = root / f"{seed}-{method}.db"
                if method == "adaptive":
                    manifest["adaptive"] = {
                        "initial_index": initial, "prior_mean": .5, "noise_variance": 1e-6,
                        "covariance_sha256": sha256(b"rbf log10 C categorical model unit length v1").hexdigest(),
                    }
                    optimize_adaptive_study("digits", db, manifest, objective, kernel,
                                            evaluation_budget=4, timeout_seconds=10)
                else:
                    with open_grid_study("digits", db, manifest) as (study, store):
                        study.enqueue_trial(dict(zip(sorted(grid), coords[initial])))
                        study.optimize(lambda trial: objective(trial, store), n_trials=4)
                if len(trace) != 4 or len({(r["C"], r["model"]) for r in trace}) != 4:
                    raise RuntimeError("Expected four unique measured candidates")
                rows.append({"seed": seed, "method": method,
                             "best": max(r["macro_f1"] for r in trace),
                             "seconds": time.perf_counter()-start, "trace": trace})
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
