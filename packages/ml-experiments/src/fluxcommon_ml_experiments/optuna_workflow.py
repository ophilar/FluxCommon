"""Optional native Optuna integration for protocol-bound studies.

Install Optuna in the consuming environment; training and serialization remain
caller-owned. One process owns the study and local artifact directory.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from itertools import product
from math import isfinite
from uuid import UUID

import optuna


def stream_sha256(stream):
    digest = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(store, artifact_id, expected_digest):
    """Read back the native artifact without deserializing executable objects."""
    if str(UUID(artifact_id)) != artifact_id:
        raise ValueError("Noncanonical artifact identity")
    with store.open_reader(artifact_id) as stream:
        digest = stream_sha256(stream)
    if digest != expected_digest:
        raise ValueError(f"Checkpoint digest mismatch: {artifact_id}")


@contextmanager
def open_grid_study(name, db, manifest):
    """Open a local single-objective grid study, admitting prior evidence.

    The JSON manifest must contain grid, seed and direction (minimize or
    maximize), plus the caller's immutable dataset, code and metric identities.
    Yields the native Study and FileSystemArtifactStore for the caller's scope.
    Do not use the study after leaving that scope.
    """
    with _open_study(name, db, manifest, optuna.samplers.GridSampler(manifest["grid"], seed=manifest["seed"])) as opened:
        yield opened


@contextmanager
def _open_study(name, db, manifest, sampler):
    # Optuna is the sole run registry; native storage holds trial parameters,
    # outcomes and protocol metadata. No additional experiment database.
    db = Path(db).resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{db.as_posix()}")
    try:
        study = optuna.create_study(study_name=name, storage=storage,
                                    direction=manifest["direction"], sampler=sampler,
                                    load_if_exists=True)
        bound = study.user_attrs.get("protocol")
        if bound is None and not study.trials:
            study.set_user_attr("protocol", manifest)
        elif bound != manifest:
            raise ValueError("Existing study uses a different or unbound protocol; use another database")
        if study.direction.name.lower() != manifest["direction"]:
            raise ValueError("Existing study direction differs from the protocol")
        if any(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials):
            raise ValueError("Study contains incomplete or failed trials; inspect before resuming")

        # Keep artifact bytes in Optuna's native file store, adjacent to the DB.
        artifact_root = db.with_name(db.name + ".artifacts")
        if study.trials and not artifact_root.is_dir():
            raise FileNotFoundError(f"Existing study requires its artifact store: {artifact_root}")
        artifact_root.mkdir(exist_ok=True)
        artifact_store = optuna.artifacts.FileSystemArtifactStore(artifact_root)

        # Reconcile mutable artifact storage before scheduling any new work.
        for trial in study.trials:
            metadata = optuna.artifacts.get_all_artifact_meta(trial, storage=storage)
            if len(metadata) != 1:
                raise ValueError(f"Expected one checkpoint for trial {trial.number}")
            verify_checkpoint(artifact_store, metadata[0].artifact_id, trial.user_attrs["checkpoint_sha256"])

        yield study, artifact_store
    finally:
        try:
            storage.remove_session()
        finally:
            storage.engine.dispose()


def publish_checkpoint(trial, store, checkpoint):
    """Upload one caller-produced checkpoint and verify it before completion."""
    with Path(checkpoint).open("rb") as stream:
        digest = stream_sha256(stream)
    artifact_id = optuna.artifacts.upload_artifact(artifact_store=store,
                                                  file_path=str(checkpoint), study_or_trial=trial)
    verify_checkpoint(store, artifact_id, digest)
    trial.set_user_attr("checkpoint_sha256", digest)
    return artifact_id

def optimize_adaptive_study(name, db, manifest, objective, covariance, *,
                            evaluation_budget, timeout_seconds):
    """Train measured finite-grid candidates using the shared proposal policy.

    The objective receives the native trial and artifact store; it must return
    normalized validation quality and publish exactly one verified checkpoint.
    The caller's manifest binds the dataset, metric, training and covariance
    source identities. This function never evaluates a protected test set.
    """
    import fluxcommon_optimization as engine

    if manifest["direction"] != "maximize":
        raise ValueError("Adaptive quality must be maximized in [0,1]")
    if type(evaluation_budget) is not int or evaluation_budget < 1:
        raise ValueError("evaluation_budget must be a positive integer")
    grid = manifest["grid"]
    if not grid or any(not isinstance(key, str) or not key for key in grid):
        raise ValueError("Require an explicitly named finite grid")
    names = sorted(grid)
    for key in names:
        choices = grid[key]
        if (not isinstance(choices, list) or not choices
                or any(type(v) not in (str, int, float, bool, type(None))
                       or (type(v) is float and not isfinite(v)) for v in choices)
                or len(set(choices)) != len(choices)):
            raise ValueError("Require distinct finite Optuna categorical choices")
    size = 1
    for key in names:
        size *= len(grid[key])
        if size > 4096:
            raise ValueError("Reference adaptive grid is limited to 4096 coordinates")
    catalogue = tuple(product(*(grid[key] for key in names)))
    policy = manifest["adaptive"]
    if set(policy) != {"initial_index", "prior_mean", "noise_variance", "covariance_sha256"}:
        raise ValueError("Require explicit adaptive prior and covariance identity")
    digest = policy["covariance_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Require lowercase SHA-256 covariance identity")
    source = Path(engine.__file__).resolve().parent
    identity = {filename: sha256((source / filename).read_bytes()).hexdigest()
                for filename in ("__init__.py", "index.js", "bridge.mjs", "package.json")}
    if "adaptive_engine" in manifest:
        raise ValueError("Adaptive engine identity is derived, not caller supplied")
    bound = {**manifest, "adaptive_engine": identity}
    options = {key: policy[key] for key in ("initial_index", "prior_mean", "noise_variance")}
    domain = set(catalogue)
    with _open_study(name, db, bound, optuna.samplers.RandomSampler(seed=manifest["seed"])) as (study, store):
        def coordinate(trial):
            if set(trial.params) != set(names):
                raise ValueError("Adaptive trial parameters differ from the frozen grid")
            values = tuple(trial.params[key] for key in names)
            if values not in domain:
                raise ValueError("Adaptive trial lies outside the frozen grid")
            return values

        def quality(value):
            value = float(value)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Adaptive validation quality must be in [0,1]")
            return value

        # The native study is the only persistent registry. Rebuild proposals
        # from the ordered completed trials that _open_study already verified.
        history = [(coordinate(trial), quality(trial.value)) for trial in study.trials]
        while True:
            proposal = engine.propose_catalogue(catalogue, history, covariance,
                evaluation_budget=evaluation_budget, timeout_seconds=timeout_seconds, **options)
            if proposal["stopping"]["shouldStop"]:
                return {"trials": len(history), "best_params": study.best_params,
                        "best_value": study.best_value, "stopping": proposal["stopping"]}
            chosen = proposal["coordinate"]
            study.enqueue_trial(dict(zip(names, chosen, strict=True)))

            def evaluate(trial):
                for key in names:
                    trial.suggest_categorical(key, grid[key])
                if coordinate(trial) != chosen:
                    raise ValueError("Native trial differs from the shared proposal")
                value = quality(objective(trial, store))
                if coordinate(trial) != chosen:
                    raise ValueError("Objective changed the frozen trial coordinate")
                metadata = optuna.artifacts.get_all_artifact_meta(trial)
                if len(metadata) != 1:
                    raise ValueError("Adaptive trial requires exactly one checkpoint")
                verify_checkpoint(store, metadata[0].artifact_id, trial.user_attrs["checkpoint_sha256"])
                return value

            study.optimize(evaluate, n_trials=1)
            completed = study.trials[-1]
            if completed.state != optuna.trial.TrialState.COMPLETE:
                raise ValueError("Adaptive trial did not complete")
            history.append((coordinate(completed), quality(completed.value)))
