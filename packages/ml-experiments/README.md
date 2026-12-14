# ML experiments — operator guide

An initial dependency-free harness for verifying partition integrity and comparing measured candidate results across model families.

See [universal benchmarking](BENCHMARKING.md) for matched workload evaluation and the integration plan.

## Setup and verification

From the repository root, with Python 3.10 or later:

```sh
python -m pip install --no-build-isolation --no-deps ./packages/ml-experiments
python -m unittest discover -s packages/ml-experiments/tests -v
```

The repository packaging script also builds a wheel and tests it independently of the source directory.

## Data flow

```mermaid
flowchart LR
  A[Project-owned dataset and split] --> B[Partition audit]
  B --> C[Project-owned split policy]
  C --> D[Native training library]
  D --> E[Validation metrics and protocol identity]
  E --> F[Candidate ranking]
  F --> G[Project-owned protected test evaluation]
```

Use native model libraries for training, splitting, metrics and checkpoints. Existing run-provenance records external invocations. This package owns generic partition evidence, comparable ranking, and reusable data and artifact contracts; dataset identity, label semantics, storage, experiment scheduling and test admission remain caller-owned.

## Independent example

```python
from hashlib import sha256
from fluxcommon_ml_experiments import Sample, Evaluation, partition_audit, rank_candidates

report = partition_audit([
    Sample("image-1", "train", "scene-a"),
    Sample("image-2", "validation", "scene-b"),
])
assert report["group_overlap"] == {}
# Illustrative protocol only; a real protocol manifest must include exact
# membership, label content identity, preprocessing and metric definitions.
protocol = sha256(b"synthetic-example-protocol-v1").hexdigest()
results = [
    Evaluation("baseline", protocol, {"recall": 0.6}),
    Evaluation("candidate", protocol, {"recall": 0.8}),
]
print(rank_candidates(results, "recall", direction="maximize")[0].candidate)
```

Expected output: candidate. The numbers are illustrative, not measured model results. Change the scores or optimization direction and explain the result.

## Runnable experiments: native training and study storage

From the repository root, use an isolated environment with the build tools from the root README. The examples extra defines compatibility bounds, not approved deployed versions. Before installation, generate a candidate lock for the actual target Python and platform with an approved uv version:

```sh
uv pip compile packages/ml-experiments/pyproject.toml --extra examples --generate-hashes --only-binary :all: --output-file examples.lock.txt
```

Review the entire candidate graph and artifact provenance under the root dependency admission contract. Use an independently provisioned, pinned and reviewed pip-audit tool to scan it:

```sh
pip-audit --strict --require-hashes -r examples.lock.txt
```

After successful review, retain the approved lock in the consuming project's existing dependency authority. Install the exact approved wheels and the local project without resolving new dependencies, then run the examples:

```sh
python -m pip --isolated install --require-hashes --only-binary :all: --index-url https://pypi.org/simple -r examples.lock.txt
python -m pip install --no-build-isolation --no-deps ./packages/ml-experiments
python -m pip check
python packages/ml-experiments/examples/quickstart.py --task vision --db runs/studies.db --trials 2
python packages/ml-experiments/examples/quickstart.py --task vision --db runs/studies.db --trials 4
python packages/ml-experiments/examples/quickstart.py --task text --db runs/studies.db --trials 4
python -m unittest discover -s packages/ml-experiments/examples -p test_quickstart.py -v
```

The same example trains logistic regression and linear SVMs on public digits or original synthetic text. It uses scikit-learn pipelines to fit preprocessing only on training data, native stratified splitting, and macro F1 and accuracy on validation data. The test partition is reserved, never scored. Optuna owns all trial configuration, results and local SQLite persistence; no parallel registry is introduced. A single process per database is assumed for this example. The four-candidate grid resumes after an orderly stop; repeating a completed study produces the same stored ranking and no extra trials. Failed/incomplete trials or changed protocol metadata require inspection and a new study database rather than silent reuse.

The protocol records dataset content, partition membership, objective, seed, grid, script hash, Python and package versions. This is a local reproducibility example, not independent evidence of exact cross-platform reruns or a tamper-proof registry. Tested with Python 3.13, Optuna 4.8.0 and scikit-learn 1.8.0. Change the grid or task-specific preprocessing, then use a new database to preserve comparable evidence. Synthetic text performance is only a smoke test; the digits example is classification, not object detection.

For future projects, copy the small example's structure or use native Optuna/scikit-learn APIs directly. Use existing model-library training and checkpoint facilities for deep models. Do not copy domain-specific code or create additional experiment storage. The shared contracts stay dependency-free; these libraries are optional example dependencies.

## Reuse from your own project

Import the optional native integration after installing approved Optuna dependencies in the consuming environment:

```python
from fluxcommon_ml_experiments.optuna_workflow import open_grid_study, publish_checkpoint
# Supply a JSON manifest with direction, grid, seed, exact dataset,
# training/evaluation code, metrics and dependency identities.
with open_grid_study(study_name, database_path, manifest) as (study, store):
    def objective(trial):
        # Caller-owned training and serialization with native model libraries.
        score, checkpoint_path = train_and_evaluate(trial)
        publish_checkpoint(trial, store, checkpoint_path)
        return score

    study.optimize(objective, n_trials=trial_budget)
```

This is an integration sketch; the actual runnable vision/text commands above provide all inputs. The context manager yields the native Optuna study and artifact store. Keep study operations inside its scope: Optuna's storage session and SQLAlchemy engine pool are released on normal exit and exceptions, including failed admission. This is a single-process, single-thread study contract; do not keep using the study after exit. The early-stage Python API now requires a `with` statement rather than returning an unscoped pair; no compatibility wrapper is provided. Training, trial budgets, model choice, serialization and validation remain caller-owned. The shared workflow admits only complete trials with one verified checkpoint; objectives must publish exactly one checkpoint and return a finite scalar. A single process owns the local study. The dependency-free core imports no Optuna. Both example tasks use this one implementation. The example manifest binds the workflow's source identity as well as the script. Standalone minimization and caller-owned binary checkpoints are covered by the optional integration tests.

## Model artifacts

The same study now saves each locally trained pipeline via [Optuna's native artifact store](https://optuna.readthedocs.io/en/stable/reference/artifacts.html). Keep the study database and its adjacent `studies.db.artifacts` directory together. The study owns artifact metadata and the checkpoint SHA-256; the artifact store owns the bytes. The integration test downloads all eight checkpoints using the native API, verifies their hashes, and reproduces their validation metrics. An absent artifact directory, missing checkpoint, wrong checkpoint digest or ambiguous artifact metadata blocks resume before further training. Each newly uploaded checkpoint is read back once before marking its trial complete. Each prior checkpoint is verified once per resumed invocation because the local artifact store is mutable. Verification streams bytes through the native artifact reader without deserializing the model.

The example serializes small, trusted local scikit-learn pipelines with pickle. Never load untrusted pickle files. Production deep-learning workflows should retain their existing safe checkpoint formats, optimizer and RNG state, content-addressed identities and resume contracts; this example does not replace those capabilities. The study database and artifact directory must be trusted and access-controlled; a matching digest does not authenticate an attacker-controlled database and artifact store. Verification is not a substitute for safe deserialization. Database and file storage are not one atomic transaction.

The script hash is part of the protocol, so use a new study database after this example changes; preserve earlier databases and their evidence.

## Configuration and troubleshooting

- Supply stable sample IDs and, when available, independent group IDs (e.g. scene, document or source).
- Duplicate sample IDs are rejected. Group overlap is evidence, not automatically a failure; enforce group disjointness when required by the experimental design. Null group overlap means group metadata was absent, not that disjointness was verified.
- Construct and hash an immutable evaluation protocol manifest in the calling project before comparing candidates. A matching digest does not independently prove the manifest is valid.
- Use a predeclared validation metric and direction; reserve protected test results for final evaluation. The ranking function does not enforce test-set access.
- Different protocol digests, missing metrics and nonfinite metrics are rejected. Ties retain input order; declare a tie policy if selecting a single candidate.
- For a missing import, install the package in the active environment.

## Scope and next steps

The shared contracts and runnable examples provide the first end-to-end workflow, not a complete deep-learning framework. Additional tracking, training, optimization and artifact integrations should be driven by proven cross-project reuse and existing libraries. Keep proprietary task data, labels, source and experiment results outside this repository. Actual model execution and consumer integration require their own verification.


## Candidate shared Torch state identity

The optional `fluxcommon_ml_experiments.torch_state` module provides deterministic state fingerprints with a stable encoding. This candidate API requires compatibility verification in the consuming environment before adoption. Preserve persisted identities and existing public interfaces when migrating.

Use the consuming project's already approved Torch and NumPy environment; no new mandatory dependencies or second dependency authority are introduced. The ordinary ML contracts remain dependency-free. In that environment, after installing the wheel:

```python
import torch
from fluxcommon_ml_experiments.torch_state import compute_state_hash

state = {"weight": torch.arange(4)}
print(compute_state_hash(state))
```

```sh
python -m unittest discover -s packages/ml-experiments/examples -p test_torch_state.py -v
```

The test covers eight synthetic digest fixtures, native optimizer state changes, layout invariance, integer versus string mapping keys and compiled-module naming. CPU tests used Python 3.13.5, Torch 2.10.0+cpu and NumPy 2.3.5; this is compatibility evidence, not dependency security approval or device-specific qualification. Tensor state must remain immutable during hashing. Existing object-array pointer-byte identity and other legacy encoding limitations remain unchanged; do not treat this legacy state fingerprint as a general canonical serialization or as authentication of an untrusted checkpoint. Storage, safe loading, checkpoint publication, recovery and domain policy remain caller-owned. Distribution and dependency admission requirements in the root guide still apply.

## Adaptive model search with native Optuna storage

For a reviewed finite architecture or hyperparameter grid, install the shared optimization wheel and the already approved Optuna environment. `optimize_adaptive_study` reuses the existing protocol-bound study and artifact verification path. It delegates proposals to `fluxcommon_optimization.propose_catalogue`, enqueues exactly one coordinate per trial, and rebuilds history from completed native Optuna trials on resume. There is no additional registry. Supply a maximized validation metric normalized to [0,1], a covariance function on tuples ordered by sorted grid parameter names, and an immutable manifest including the existing dataset, metric, training and dependency identities plus `adaptive` with `initial_index`, `prior_mean`, `noise_variance`, and `covariance_sha256`. The installed shared engine source hashes are derived and bound automatically. The caller is responsible for verifying the covariance identity. The budget is total completed evaluations, not additional trials; increases may resume the same study. A changed protocol, corrupted checkpoint, failed trial or missing runtime blocks further training. No implicit retry, protected-test evaluation or promotion is performed.

```python
from fluxcommon_ml_experiments.optuna_workflow import optimize_adaptive_study, publish_checkpoint

# manifest and covariance are approved and frozen by the consumer.
def objective(trial, store):
    score, checkpoint = train_and_validate(trial.params)
    publish_checkpoint(trial, store, checkpoint)
    return score

result = optimize_adaptive_study(name, db, manifest, objective, covariance,
                                 evaluation_budget=8, timeout_seconds=30)
```

Run the optional integration test in the reviewed environment after installing both shared wheels: `python -m unittest discover -s packages/ml-experiments/examples -p test_adaptive_study.py -v`. Native storage and the artifact directory must remain trusted and single-owner. This is a small-grid proposal policy; use the existing native training, evaluation and promotion mechanisms. The runtime dependency on Node applies only to adaptive studies.

### Initial CPU qualification

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python packages/ml-experiments/examples/benchmark_adaptive.py` in the admitted environment with both wheels. The benchmark uses the public scikit-learn digits dataset, a frozen stratified 60/20/20 split, 12 possible configurations, four distinct trials per method and identical initial coordinates within each seed. The protected test partition is never scored.

An isolated CPU run used the installed wheels from commit `96216699baba1e0aae067d8116ff0171125b8e0d` (Python 3.13, Node 22.16.0, Optuna 4.8.0, scikit-learn 1.8.0). The runtime resume test recovered the same trial order as an uninterrupted study, and rejected protocol changes and checkpoint corruption. The benchmark configuration produced the following best validation macro F1 values (rounded):

| Seed | Native grid | Adaptive |
| --- | ---: | ---: |
| 0 | 0.96901 | 0.96645 |
| 1 | 0.96901 | 0.94423 |
| 2 | 0.96093 | 0.94423 |

A linear SVM emitted a convergence warning. The chosen fixed prior/kernel underperformed the baseline in all three runs. This small screening comparison is not independent held-out qualification or a GPU result, and the local installed dependency versions are compatibility evidence, not security admission. Retain native grid as the default; investigate proposal calibration on separate tasks before changing the policy. Do not tune on the protected test partition.

### Separate-task prior sensitivity replay

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python packages/ml-experiments/examples/replay_prior_sensitivity.py`. This experiment trains all twelve candidates on each of three separate validation tasks for seeds 0–2, then replays four distinct measured evaluations per policy using only the selected observations. It is an offline sample-efficiency comparison, not a live-training speed benchmark. The protected test sets are untouched. Compare the original unit-variance RBF kernel, a task-level random offset plus smaller coordinate residual (covariance 0.09 + 0.01 times the original RBF), and a uniform random permutation of the remaining grid (not the native Optuna sampler). Both Bayesian policies retain the same 0.5 prior mean and noise variance. All use the same initial coordinate within each paired run.

Measured in the isolated CPU environment using the checksum-verified packaging artifact from commit `7701cf2cdc66444c43f216ec1d729df78e4b0ff7`, Python 3.13.5, Node 22.16.0 and scikit-learn 1.8.0. Mean best validation macro F1 across three seeds per task:

| Task | Random grid | Original RBF | Shared offset |
| --- | ---: | ---: | ---: |
| Wine | 0.991440 | 1.000000 | 1.000000 |
| Breast cancer | 0.987464 | 0.990621 | 0.987399 |
| Synthetic noisy classification | 0.589357 | 0.589357 | 0.589357 |
| Overall | 0.856087 | 0.859993 | 0.858919 |

All 108 fitted candidate runs completed without convergence warnings. These nine paired replays do not establish statistical superiority or a new default: the shared-offset prior did not improve the original policy. The earlier digits comparison also favored native grid search. Retain the existing selectable policies and native grid default. Further qualification requires harder, independently specified search tasks and measured expensive evaluations. This run is compatibility and exploratory evidence, not deployment dependency admission or GPU qualification.

## Reusable assignment and experiment primitives

The core package remains dependency-free. Use these APIs with caller-owned data, models, native metrics and frozen evaluation protocols:

- `artifacts.stream_sha256` and `artifacts.file_sha256` hash exact bytes with bounded memory. The existing Optuna artifact workflow uses the same stream implementation.
- `artifacts.publish_no_replace` links a verified, quiescent staged file to a new destination without overwriting existing content. The caller creates staging and cleans it up; publication requires same-volume hard-link support. POSIX syncs the destination directory; Windows directory durability is not claimed.
- `records.read_csv_records` streams UTF-8 CSV dictionaries with strict unique headers, required columns and exact field counts. Explicitly select blank-row policy.
- `calibration.select_recall_cutoff` selects maximum empirical precision subject to a recall floor from native-library threshold counts. Use a separate validation population and report the resulting metrics on a protected evaluation set. Caller owns score semantics and admissible population.

Use existing `partition_audit` to report ID uniqueness and independent group overlap. The caller must enforce disjointness appropriate to the task. No model, dataset or result is bundled.
