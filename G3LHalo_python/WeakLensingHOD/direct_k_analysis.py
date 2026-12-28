"""Read-only analysis helpers for the direct-k optimization."""

import json
from pathlib import Path

import numpy as np
import optuna
from tensorflow import keras

import gm_direct_k_optimize as optimizer


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "gm_direct_k_1m"
RUN = ROOT / "NN_builds" / "gm_direct_k_optuna"


def load_training_data(data_dir=DATA, run_dir=RUN):
    """Load only training chunks and reproduce the saved group split."""
    data_dir, run_dir = Path(data_dir), Path(run_dir)
    meta_path, complete_path = data_dir / "metadata.json", data_dir / "complete.json"
    meta = json.loads(meta_path.read_text())
    complete = json.loads(complete_path.read_text())
    config = json.loads((run_dir / "config.json").read_text())
    scaling = json.loads((run_dir / "preprocessing.json").read_text())
    if meta["feature_names"] != optimizer.FEATURES or meta["target_names"] != optimizer.TARGETS:
        raise ValueError("Unexpected dataset feature or target names")
    if scaling["feature_names"] != optimizer.FEATURES or scaling["target_names"] != optimizer.TARGETS:
        raise ValueError("Saved preprocessing has unexpected feature or target names")
    fingerprint = config["dataset_fingerprint"]
    if (optimizer.sha256(meta_path) != fingerprint["metadata_sha256"]
            or optimizer.sha256(complete_path) != fingerprint["completion_sha256"]):
        raise ValueError("Dataset metadata or completion marker differs from the optimization")
    x, y, ids, hashes = optimizer.load_split(data_dir, "train", meta, complete)
    expected_hashes = {k: v for k, v in fingerprint["chunks_sha256"].items()
                       if k.startswith("train/")}
    if hashes != expected_hashes:
        raise ValueError("Training chunks differ from the optimization")
    validation_ids = np.asarray(scaling["validation_group_ids"])
    if len(np.unique(validation_ids)) != len(validation_ids):
        raise ValueError("Duplicate validation group IDs in preprocessing")
    if not np.all(np.isin(validation_ids, np.unique(ids))):
        raise ValueError("Unknown validation group IDs in preprocessing")
    validation = np.isin(ids, validation_ids)
    if not np.any(validation) or np.all(validation):
        raise ValueError("Training or validation split is empty")
    feature_means, feature_stds = [], []
    for column in range(x.shape[1]):
        values = x[~validation, column]
        if column == x.shape[1] - 1:
            values = np.log10(values)
        feature_means.append(values.mean())
        feature_stds.append(values.std())
    target_means, target_stds = [], []
    for column in range(y.shape[1]):
        values = np.log(y[~validation, column])
        target_means.append(values.mean())
        target_stds.append(values.std())
    for key, actual in (("feature_mean", feature_means), ("feature_std", feature_stds),
                        ("target_mean", target_means), ("target_std", target_stds)):
        if not np.allclose(actual, scaling[key], rtol=1e-8, atol=1e-10):
            raise ValueError(f"Saved preprocessing differs from the training data: {key}")
    return meta, scaling, x, y, ids, validation


def load_best_model(run_dir=RUN):
    """Load the best completed Optuna trial without including the running trial."""
    run_dir = Path(run_dir)
    journal = run_dir / "study.journal"
    if not journal.is_file():
        raise FileNotFoundError(f"Optuna study not found: {journal}")
    storage = optimizer.study_storage(journal)
    study = optuna.load_study(study_name=optimizer.STUDY_NAME, storage=storage)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise ValueError("No completed trial is available")
    best = study.best_trial
    path = run_dir / "trials" / f"trial_{best.number:05d}" / "model.keras"
    if not path.is_file():
        raise FileNotFoundError(f"Best completed trial has no model: {path}")
    model = keras.models.load_model(path, compile=False)
    if model.input_shape[-1] != len(optimizer.FEATURES) or model.output_shape[-1] != len(optimizer.TARGETS):
        raise ValueError(f"Unexpected model input/output shape: {path}")
    return study, best, model, path


def predict_validation(model, scaling, features, targets):
    """Predict physical spectra and standardized-log MSE for validation rows."""
    x = np.array(features, dtype=np.float64, copy=True)
    x[:, -1] = np.log10(x[:, -1])
    x_mean, x_std = np.asarray(scaling["feature_mean"]), np.asarray(scaling["feature_std"])
    y_mean, y_std = np.asarray(scaling["target_mean"]), np.asarray(scaling["target_std"])
    if np.any(x_std <= 0) or np.any(y_std <= 0):
        raise ValueError("Invalid preprocessing standard deviations")
    normalized_x = ((x - x_mean) / x_std).astype(np.float32)
    normalized_y = ((np.log(targets) - y_mean) / y_std).astype(np.float32)
    prediction = model.predict(normalized_x, batch_size=4096, verbose=0)
    if prediction.shape != normalized_y.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Model produced invalid predictions")
    with np.errstate(over="raise", invalid="raise"):
        relative = np.expm1((prediction - normalized_y) * y_std)
        physical = np.exp(prediction * y_std + y_mean)
    return prediction, normalized_y, physical, relative
