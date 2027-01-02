"""Direct-k emulator and unchanged GGL likelihood on frozen input snapshots."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Modelling"))
import g2l_nn as g

BASE = {
    "photo": ROOT / "Modelling/mcmc_runs/20261227_current_legacy_nn",
    "correctedZ": ROOT / "correctedZ/mcmc",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs():
    manifests = {}
    for sample, run in BASE.items():
        manifest = json.loads((run / "manifest.json").read_text())
        for name, digest in manifest["inputs_sha256"].items():
            path = run / "inputs" / name
            if sha256(path) != digest:
                raise RuntimeError(f"{sample}: Eingabe verändert: {path}")
        if sha256(Path(g.__file__)) != manifest["inputs_sha256"]["Modelling/g2l_nn.py"]:
            raise RuntimeError("Theoriecode stimmt nicht mit Referenz-Snapshot überein.")
        manifests[sample] = manifest
    return manifests


class DirectKEmulator:
    def __init__(self, path=HERE / "trial11.npz"):
        with np.load(path, allow_pickle=False) as d:
            self.w = [d[f"W{i}"].copy() for i in range(int(d["n_layers"]))]
            self.b = [d[f"b{i}"].copy() for i in range(int(d["n_layers"]))]
            self.mean = d["feature_mean"].astype(np.float64)
            self.std = d["feature_std"].astype(np.float64)
            self.target_mean = d["target_mean"].astype(np.float64)
            self.target_std = d["target_std"].astype(np.float64)
            self.k_range = tuple(d["k_bounds"])
            self.z_range = tuple(d["z_bounds"])
        if (self.mean.shape != (12,) or self.std.shape != (12,)
                or self.target_mean.shape != (3,) or np.any(self.std <= 0)
                or np.any(self.target_std <= 0)):
            raise ValueError("Ungültige Direct-k-Normierung.")
        self.has_z = True

    def ln_pk(self, features):
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 12 or not np.isfinite(features).all():
            raise ValueError("Direct-k-Eingaben müssen endlich und (N,12) sein.")
        k, z = features[:, -1], features[:, -2]
        if np.any((k < self.k_range[0]) | (k > self.k_range[1])):
            raise ValueError(f"k außerhalb des Trainingsbereichs: {k.min()} bis {k.max()}")
        if np.any((z < self.z_range[0]) | (z > self.z_range[1])):
            raise ValueError(f"z außerhalb des Trainingsbereichs: {z.min()} bis {z.max()}")
        x = features.copy()
        x[:, -1] = np.log10(k)
        x = ((x - self.mean) / self.std).astype(np.float32)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x *= expit(x)
        result = x.astype(np.float64) * self.target_std + self.target_mean
        if not np.isfinite(result).all():
            raise ValueError("Direct-k-NN liefert nicht-endliche Werte.")
        return result


class DirectKTheory(g.G2LTheory):
    """Evaluate the total P_gm directly at every (lens-z, ell/chi) point."""

    def predict(self, cosmo_vals, hod_vals, pmats=None):
        if pmats is None:
            bg = self.background(cosmo_vals)
            hod_vals = np.asarray(hod_vals)
            pmats = {}
            for i, lens in enumerate(self.lens_names):
                indices = self.z_indices[lens]
                k = self.ell_c[None, :] / bg["chi_l"][indices, None]
                z = np.broadcast_to(self.z_l[indices, None], k.shape)
                params = np.r_[cosmo_vals, hod_vals[i]]
                x = np.empty((k.size, 12))
                x[:, :10] = params
                x[:, 10] = z.ravel()
                x[:, 11] = k.ravel()
                p = np.exp(self.emu.ln_pk(x)[:, 2]).reshape(k.shape)
                pmats[lens] = np.zeros((len(self.z_l), len(self.ell_c)))
                pmats[lens][indices] = p
        return super().predict(cosmo_vals, hod_vals, pmats=pmats)


def build(sample, lens=None):
    if sample not in BASE:
        raise ValueError(f"Unbekanntes Sample: {sample}")
    snap = BASE[sample] / "inputs"
    zmax, nz = (5., 5001) if sample == "correctedZ" else (2., 2001)
    z, lenses, sources = g.load_nz(snap / "Tomobins", zmax=zmax, nz=nz)
    data = g.GGLData(meas_file=snap / "Modelling/Compare/ggl_measurements.npz",
                     cov_file=snap / "G2L/onecov_run/output/covariance_list.dat",
                     cuts_file=snap / "G2L/theta_cuts.json", lens=lens)
    theory = DirectKTheory(data.combos, data.theta, z, lenses, sources,
                           emulator=DirectKEmulator())
    space = g.ParamSpace(data.lens_names)
    return data, theory, space, g.G2LPosterior(data, theory, space)
