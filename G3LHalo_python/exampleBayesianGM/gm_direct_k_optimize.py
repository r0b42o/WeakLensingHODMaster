#!/usr/bin/env python3
"""Resume a sequential Optuna search for the direct-k galaxy-matter emulator.

The generated train split is divided by parameter group; the independent test
split is never used by the optimizer. Progress is stored after every epoch.
Run with --help for configuration and output paths.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import fcntl
import hashlib
import json
import logging
import signal
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import optuna
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "Om_c", "Om_b", "h", "sigma_8", "n_s", "alpha", "sigma",
    "log10_Mth", "log10_Mprime", "beta", "z", "k",
]
TARGETS = ["Pk_sl_1h", "Pk_sl_2h", "Pk_sl"]
PARAMETER_NAMES = {"n_layers", "n_units", "activation", "optimizer", "lr", "batch_size", "dropout"}
STUDY_NAME = "gm_direct_k"
SEED = 9721


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write((json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def save_model(model, path):
    temporary = path.with_name(f".partial-{uuid.uuid4().hex}.keras")
    try:
        model.save(temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_split(data_dir, split, meta, complete):
    expected_rows = meta[f"{split}_rows"]
    rows_per_group = meta["rows_per_group"]
    group_count = (expected_rows + rows_per_group - 1) // rows_per_group
    if complete[split] != {"rows": expected_rows, "groups": group_count}:
        raise ValueError(f"{split}: completion marker does not match metadata")
    groups_per_chunk = meta["groups_per_chunk"]
    expected_files = [
        f"chunk_{first:06d}_{min(first + groups_per_chunk, group_count):06d}.npz"
        for first in range(0, group_count, groups_per_chunk)
    ]
    directory = data_dir / split
    files = sorted(directory.glob("chunk_*.npz"))
    if [path.name for path in files] != expected_files:
        raise ValueError(f"{split}: missing or unexpected dataset chunks")

    xs, ys, ids, hashes = [], [], [], {}
    for path in files:
        first, end = (int(value) for value in path.stem.split("_")[1:])
        sizes = np.minimum(rows_per_group, expected_rows - np.arange(first, end) * rows_per_group)
        expected_ids = np.repeat(np.arange(first, end), sizes)
        with np.load(path, allow_pickle=False) as chunk:
            x, y, group_ids = chunk["features"], chunk["targets"], chunk["group_id"]
            if x.shape != (len(expected_ids), 12) or y.shape != (len(expected_ids), 3):
                raise ValueError(f"{path}: invalid array shapes")
            if not np.array_equal(group_ids, expected_ids):
                raise ValueError(f"{path}: invalid group IDs")
            if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(y <= 0):
                raise ValueError(f"{path}: all three spectra must be finite and positive for log training")
            if np.any((x[:, -1] < meta["k_bounds_per_mpc"][0]) |
                      (x[:, -1] > meta["k_bounds_per_mpc"][1])):
                raise ValueError(f"{path}: k outside dataset bounds")
            if not np.allclose(y[:, 0] + y[:, 1], y[:, 2], rtol=1e-12, atol=0):
                raise ValueError(f"{path}: spectrum components do not sum to total")
            for group_id in range(first, end):
                group = x[group_ids == group_id, :-1]
                if not np.array_equal(group, np.broadcast_to(group[0], group.shape)):
                    raise ValueError(f"{path}: inconsistent parameters in group {group_id}")
            xs.append(x)
            ys.append(y)
            ids.append(group_ids)
        hashes[str(path.relative_to(data_dir))] = sha256(path)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids), hashes


def load_data(data_dir, seed=SEED):
    metadata_path = data_dir / "metadata.json"
    complete_path = data_dir / "complete.json"
    if not complete_path.is_file():
        raise FileNotFoundError(f"Dataset not complete: {complete_path} is missing")
    meta = json.loads(metadata_path.read_text())
    complete = json.loads(complete_path.read_text())
    if meta["feature_names"] != FEATURES or meta["target_names"] != TARGETS:
        raise ValueError("Unexpected dataset feature or target names")
    x, y, group_ids, train_hashes = load_split(data_dir, "train", meta, complete)
    test_x, test_y, _, test_hashes = load_split(data_dir, "test", meta, complete)
    unique_groups = np.unique(group_ids)
    if len(unique_groups) < 2:
        raise ValueError("At least two independent training groups are required")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    n_validation = max(1, int(round(0.1 * len(unique_groups))))
    val_groups = shuffled[:n_validation]
    val_mask = np.isin(group_ids, val_groups)
    if np.all(val_mask) or not np.any(val_mask):
        raise ValueError("Training/validation split is empty")

    x[:, -1] = np.log10(x[:, -1])
    test_x[:, -1] = np.log10(test_x[:, -1])
    y = np.log(y)
    test_y = np.log(test_y)
    x_mean, x_std = x[~val_mask].mean(axis=0), x[~val_mask].std(axis=0)
    y_mean, y_std = y[~val_mask].mean(axis=0), y[~val_mask].std(axis=0)
    if np.any(x_std <= 0) or np.any(y_std <= 0):
        raise ValueError("A training feature or target has zero variance")
    preprocessing = {
        "feature_names": FEATURES, "target_names": TARGETS,
        "k_transform": "log10(k / (1/Mpc))", "target_transform": "natural logarithm",
        "feature_mean": x_mean.tolist(), "feature_std": x_std.tolist(),
        "target_mean": y_mean.tolist(), "target_std": y_std.tolist(),
        "validation_group_seed": seed, "validation_group_fraction": 0.1,
        "validation_group_ids": val_groups.tolist(),
    }

    def normalized(inputs, targets):
        return (((inputs - x_mean) / x_std).astype(np.float32),
                ((targets - y_mean) / y_std).astype(np.float32))

    train = normalized(x[~val_mask], y[~val_mask])
    validation = normalized(x[val_mask], y[val_mask])
    test = normalized(test_x, test_y)
    fingerprint = {
        "metadata_sha256": sha256(metadata_path),
        "completion_sha256": sha256(complete_path),
        "chunks_sha256": {**train_hashes, **test_hashes},
    }
    return train, validation, test, preprocessing, fingerprint


def suggest(trial):
    return {
        "n_layers": trial.suggest_int("n_layers", 1, 10),
        "n_units": trial.suggest_int("n_units", 16, 512, step=16),
        "activation": trial.suggest_categorical(
            "activation", ["relu", "selu", "leaky_relu", "elu", "gelu", "swish", "sigmoid", "tanh"]
        ),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024, 2048]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5, step=0.05),
    }


def build_model(params, seed):
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.layers.Input(shape=(len(FEATURES),))])
    for _ in range(params["n_layers"]):
        if params["activation"] == "leaky_relu":
            model.add(keras.layers.Dense(params["n_units"]))
            model.add(keras.layers.LeakyReLU())
        else:
            model.add(keras.layers.Dense(params["n_units"], activation=params["activation"]))
        model.add(keras.layers.Dropout(params["dropout"]))
    model.add(keras.layers.Dense(len(TARGETS), activation="linear"))
    optimizer = (
        keras.optimizers.Adam(learning_rate=params["lr"])
        if params["optimizer"] == "adam"
        else keras.optimizers.AdamW(learning_rate=params["lr"], weight_decay=1e-4)
    )
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def prune_checkpoints(directory, keep):
    for path in directory.glob("checkpoint_*.keras"):
        if path.name not in keep:
            path.unlink()


class EpochCheckpoint(keras.callbacks.Callback):
    def __init__(self, directory, state, max_epochs, patience):
        super().__init__()
        self.directory, self.state = directory, state
        self.max_epochs, self.patience = max_epochs, patience
        self.started = None

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.monotonic()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss, val_loss = float(logs["loss"]), float(logs["val_loss"])
        if not np.isfinite(loss) or not np.isfinite(val_loss):
            raise ValueError(f"Non-finite training loss at epoch {epoch + 1}")
        state = self.state.copy()
        checkpoint = f"checkpoint_s{state['stage']}_e{epoch + 1:05d}.keras"
        save_model(self.model, self.directory / checkpoint)
        state["checkpoint"] = checkpoint
        state["epoch"] = epoch + 1
        if state["best_loss"] is None or val_loss < state["best_loss"]:
            state["best_loss"], state["best_checkpoint"], state["wait"] = val_loss, checkpoint, 0
        else:
            state["wait"] += 1
        state["stage_done"] = state["wait"] >= self.patience or state["epoch"] >= self.max_epochs
        state["last_loss"], state["last_val_loss"] = loss, val_loss
        write_json(self.directory / "state.json", state)
        self.state.clear()
        self.state.update(state)
        prune_checkpoints(self.directory, {state["checkpoint"], state["best_checkpoint"]})
        logging.info("trial=%d stage=%d epoch=%d loss=%.6g val_loss=%.6g best=%.6g elapsed=%.1fs",
                     state["trial"], state["stage"] + 1, state["epoch"], loss, val_loss,
                     state["best_loss"], time.monotonic() - self.started)
        if state["stage_done"]:
            self.model.stop_training = True


def run_trial(number, params, data, directory, max_epochs, patience):
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["trial"] != number or state["params"] != params:
            raise ValueError(f"Trial {number}: checkpoint parameters do not match Optuna")
        model = keras.models.load_model(directory / state["checkpoint"])
        logging.info("Resuming trial=%d stage=%d epoch=%d", number, state["stage"] + 1, state["epoch"])
    else:
        model = build_model(params, SEED + number)
        checkpoint = "checkpoint_s0_e00000.keras"
        save_model(model, directory / checkpoint)
        state = {"trial": number, "params": params, "stage": 0, "epoch": 0, "wait": 0,
                 "checkpoint": checkpoint, "best_checkpoint": None, "best_loss": None,
                 "stage_done": False, "score": None}
        write_json(state_path, state)
    train, validation = data
    while state["stage"] < 3:
        if state["stage_done"]:
            model = keras.models.load_model(directory / state["best_checkpoint"])
            score = state["best_loss"]
            next_stage = state["stage"] + 1
            if next_stage < 3:
                model.optimizer.learning_rate.assign(params["lr"] / (10 ** next_stage))
            checkpoint = f"checkpoint_s{next_stage}_e00000.keras"
            save_model(model, directory / checkpoint)
            state.update(stage=next_stage, epoch=0, wait=0, checkpoint=checkpoint,
                         best_checkpoint=None, best_loss=None, stage_done=False, score=score)
            write_json(state_path, state)
            prune_checkpoints(directory, {checkpoint})
            continue
        checkpoint = EpochCheckpoint(directory, state, max_epochs, patience)
        model.fit(
            train[0], train[1], validation_data=validation,
            batch_size=params["batch_size"], initial_epoch=state["epoch"], epochs=max_epochs,
            callbacks=[checkpoint], verbose=0, shuffle=True,
        )
        if not state["stage_done"]:
            raise RuntimeError(f"Trial {number}: training ended before a stage completed")
    final_model = directory / "model.keras"
    if not final_model.exists():
        save_model(model, final_model)
    logging.info("trial=%d completed with validation MSE %.6g", number, state["score"])
    return state["score"]


def study_storage(path):
    return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(path)))


def run(args):
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    data_dir, output = args.data.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".optimization.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Optimization already running in {output}") from None
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(output / "training.log"), logging.StreamHandler()],
        )
        try:
            logging.info("Checking complete dataset and loading grouped splits from %s", data_dir)
            train, validation, test, preprocessing, fingerprint = load_data(data_dir)
            logging.info("Rows: train=%d validation=%d independent test=%d (not used by Optuna)",
                         len(train[0]), len(validation[0]), len(test[0]))
            config = {
                "dataset": str(data_dir), "dataset_fingerprint": fingerprint,
                "generator_script_sha256": sha256(Path(__file__)),
                "seed": SEED, "max_epochs_per_stage": args.max_epochs,
                "patience_per_stage": args.patience, "stages": 3,
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "tensorflow": tf.__version__, "optuna": optuna.__version__},
            }
            config_path = output / "config.json"
            if config_path.exists():
                if json.loads(config_path.read_text()) != config:
                    raise ValueError("Existing optimization configuration, dataset, code or versions differ")
                if json.loads((output / "preprocessing.json").read_text()) != preprocessing:
                    raise ValueError("Saved preprocessing does not match the dataset")
            else:
                if (output / "study.journal").exists():
                    raise ValueError("Study journal already exists without configuration")
                write_json(output / "preprocessing.json", preprocessing)
                write_json(config_path, config)
            storage = study_storage(output / "study.journal")
            study = optuna.create_study(study_name=STUDY_NAME, storage=storage,
                                        direction="minimize", load_if_exists=True)
            while True:
                trials = study.get_trials(deepcopy=False)
                completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
                running = [t for t in trials if t.state == optuna.trial.TrialState.RUNNING]
                if len(running) > 1:
                    raise RuntimeError("Multiple running trials found; inspect study before resuming")
                logging.info("Optuna: %d/%d completed trials", completed, args.trials)
                if completed >= args.trials:
                    if running:
                        raise RuntimeError("Study already reached its target but has a running trial")
                    break
                if running:
                    trial = running[0]
                    if set(trial.params) != PARAMETER_NAMES:
                        logging.warning("Trial %d was interrupted before all parameters were sampled", trial.number)
                        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                        continue
                    number, params = trial.number, trial.params
                else:
                    study.sampler = optuna.samplers.TPESampler(seed=SEED + len(trials))
                    trial = study.ask()
                    number, params = trial.number, suggest(trial)
                    logging.info("Starting trial=%d parameters=%s", number, params)
                directory = output / "trials" / f"trial_{number:05d}"
                score = run_trial(number, params, (train, validation), directory,
                                  args.max_epochs, args.patience)
                study.tell(number, score)
                keras.backend.clear_session()
            logging.info("Optimization complete. Best trial=%d validation MSE=%.6g params=%s",
                         study.best_trial.number, study.best_value, study.best_params)
        except KeyboardInterrupt:
            logging.error("Interrupted: restart the same command to continue from the last saved epoch")
            raise
        except Exception:
            logging.exception("Optimization failed; inspect the error before restarting")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Data" / "gm_direct_k_1m")
    parser.add_argument("--output", type=Path, default=ROOT / "NN_builds" / "gm_direct_k_optuna")
    parser.add_argument("--trials", type=positive_int, default=100,
                        help="target number of completed trials, including earlier runs")
    parser.add_argument("--max-epochs", type=positive_int, default=1000, help="maximum epochs per stage")
    parser.add_argument("--patience", type=positive_int, default=100, help="early-stopping patience per stage")
    parser.add_argument("--threads", type=positive_int, default=4, help="TensorFlow CPU threads")
    args = parser.parse_args()

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    signal.signal(signal.SIGTERM, interrupt)
    run(args)


if __name__ == "__main__":
    main()
