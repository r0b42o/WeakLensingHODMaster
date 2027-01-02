"""Export the fixed Optuna trial and its training preprocessing for NumPy inference."""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
from scipy.special import expit
from tensorflow import keras

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "G3LHalo_python/NN_builds/gm_direct_k_optuna"
DATA = ROOT / "G3LHalo_python/Data/gm_direct_k_1m"
MODEL = RUN / "trials/trial_00011/model.keras"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    output = HERE / "trial11.npz"
    if output.exists():
        raise FileExistsError(f"Modell-Snapshot existiert bereits: {output}")
    config = json.loads((RUN / "config.json").read_text())
    meta = json.loads((DATA / "metadata.json").read_text())
    scaling = json.loads((RUN / "preprocessing.json").read_text())
    if digest(DATA / "metadata.json") != config["dataset_fingerprint"]["metadata_sha256"]:
        raise ValueError("Trainingsmetadaten stimmen nicht mit der Optimierung überein.")
    if digest(DATA / "complete.json") != config["dataset_fingerprint"]["completion_sha256"]:
        raise ValueError("Datensatzabschluss stimmt nicht mit der Optimierung überein.")
    expected = ["Om_c", "Om_b", "h", "sigma_8", "n_s", "alpha", "sigma",
                "log10_Mth", "log10_Mprime", "beta", "z", "k"]
    if (meta["feature_names"] != expected or scaling["feature_names"] != expected
            or scaling["target_names"] != ["Pk_sl_1h", "Pk_sl_2h", "Pk_sl"]):
        raise ValueError("Feature- oder Target-Reihenfolge unerwartet.")
    model = keras.models.load_model(MODEL, compile=False)
    weights, biases, activations = [], [], []
    for layer in model.layers:
        if isinstance(layer, keras.layers.Dense):
            w, b = layer.get_weights()
            weights.append(w)
            biases.append(b)
            activations.append(layer.get_config()["activation"])
        elif not isinstance(layer, keras.layers.Dropout):
            raise TypeError(f"Nicht unterstützter Layer: {type(layer)}")
    if activations != ["silu", "silu", "silu", "silu", "linear"]:
        raise ValueError(f"Unerwartete Trial-11-Aktivierungen: {activations}")
    payload = dict(n_layers=len(weights), feature_mean=scaling["feature_mean"],
                   feature_std=scaling["feature_std"], target_mean=scaling["target_mean"],
                   target_std=scaling["target_std"], k_bounds=meta["k_bounds_per_mpc"],
                   z_bounds=meta["parameter_bounds"]["z"], source_sha256=digest(MODEL),
                   preprocessing_sha256=digest(RUN / "preprocessing.json"),
                   metadata_sha256=digest(DATA / "metadata.json"), trial=11)
    for i, (w, b) in enumerate(zip(weights, biases)):
        payload[f"W{i}"], payload[f"b{i}"] = w, b
    rng = np.random.default_rng(42)
    x = rng.uniform(-2.5, 2.5, (1024, 12)).astype(np.float32)
    ref = model(x, training=False).numpy()
    out = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        out = out @ w + b
        if i < len(weights) - 1:
            out *= expit(out)
    error = float(np.max(np.abs(out - ref)))
    physical_relative_error = float(np.max(np.abs(np.expm1(
        (out.astype(np.float64) - ref) * np.asarray(scaling["target_std"])))))
    if physical_relative_error > 5e-4:
        raise RuntimeError(f"NumPy/Keras relativer P-Fehler zu groß: {physical_relative_error}")
    payload["keras_max_abs_error"] = error
    payload["keras_max_relative_power_error"] = physical_relative_error
    with output.open("xb") as f:
        np.savez(f, **payload)
    print(f"Trial 11 exportiert: {output}; max relativer P-Fehler={physical_relative_error:.3g}")


if __name__ == "__main__":
    main()
