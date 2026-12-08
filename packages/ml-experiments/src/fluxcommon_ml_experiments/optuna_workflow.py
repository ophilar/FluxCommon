"""Optional native Optuna integration for protocol-bound grid studies.

Install Optuna in the consuming environment; training and serialization remain
caller-owned. One process owns the study and local artifact directory.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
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
    # Optuna is the sole run registry; native storage holds trial parameters,
    # outcomes and protocol metadata. No additional experiment database.
    db = Path(db).resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{db.as_posix()}")
    try:
        study = optuna.create_study(study_name=name, storage=storage,
                                    direction=manifest["direction"], sampler=optuna.samplers.GridSampler(manifest["grid"], seed=manifest["seed"]),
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
