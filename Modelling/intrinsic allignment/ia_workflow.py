"""Exploratory IA and lens/source-bin-cut analysis on the correctedZ snapshot."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_RUN = ROOT / "correctedZ/mcmc"
SNAPSHOT = BASE_RUN / "inputs"
RESULTS = HERE / "results"
sys.path.insert(0, str(SNAPSHOT / "Modelling"))

import corrected_z_model as corrected
import g2l_nn as g

DELTA_Z = 0.2
IA_BOUNDS = (-2.0, 2.0)
RP_MIN = 1.0  # comoving Mpc/h at the median lens redshift


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_baseline():
    path = BASE_RUN / "manifest.json"
    manifest = json.loads(path.read_text())
    for relative, expected in manifest["inputs_sha256"].items():
        if sha256(SNAPSHOT / relative) != expected:
            raise RuntimeError(f"CorrectedZ-Snapshot verändert: {relative}")
    expected_manifest = sha256(path)
    for lens in manifest["lenses"]:
        with np.load(BASE_RUN / f"chain_lens_{lens}.npz", allow_pickle=False) as chain:
            if str(chain["manifest_hash"]) != expected_manifest:
                raise RuntimeError(f"Kette passt nicht zum correctedZ-Manifest: {lens}")
            if chain["chain"].shape != (manifest["nsteps"], manifest["nwalkers"], 10):
                raise RuntimeError(f"Unvollständige correctedZ-Kette: {lens}")
    return manifest


def weighted_median(z, density):
    cumulative = cumulative_trapezoid(density, z, initial=0)
    if not np.all(np.isfinite(cumulative)) or cumulative[-1] <= 0:
        raise ValueError("Ungültige Verteilung für Median.")
    return float(np.interp(cumulative[-1] / 2, cumulative, z))


def selections(manifest):
    z, lenses, sources = g.load_nz(SNAPSHOT / "Tomobins", zmax=5.0, nz=5001)
    lm = {name: weighted_median(z, density) for name, density in lenses.items()}
    sm = {source: weighted_median(z, density) for source, density in sources.items()}
    rows = []
    for lens, info in manifest["lenses"].items():
        for _, source in info["combos"]:
            rows.append({"lens": lens, "source": source, "lens_median": lm[lens],
                         "source_median": sm[source],
                         "delta": sm[source] - lm[lens],
                         "keep": bool(sm[source] > lm[lens] + DELTA_Z)})
    return rows


class SubsetData:
    """Exact subset of the original data vector and its covariance."""

    def __init__(self, data, keep, lens_median, scale_cut=False):
        indices = []
        self.combos, self.theta, self.gt, self.slices = [], [], [], []
        pos = 0
        cosmology = g.ccl.Cosmology(Omega_c=g.FIDUCIAL_COSMO[0],
                                    Omega_b=g.FIDUCIAL_COSMO[1],
                                    h=g.FIDUCIAL_COSMO[2],
                                    sigma8=g.FIDUCIAL_COSMO[3], n_s=g.FIDUCIAL_COSMO[4])
        distance = float(g.ccl.comoving_radial_distance(cosmology, 1 / (1 + lens_median)))
        for combo, theta, signal, sl in zip(data.combos, data.theta, data.gt, data.slices):
            if combo not in keep:
                continue
            rp = np.deg2rad(theta / 60) * distance * g.FIDUCIAL_COSMO[2]
            mask = rp >= RP_MIN if scale_cut else np.ones(theta.size, dtype=bool)
            if not np.any(mask):
                continue
            selected = np.flatnonzero(mask) + sl.start
            indices.extend(selected.tolist())
            self.combos.append(combo)
            self.theta.append(theta[mask])
            self.gt.append(signal[mask])
            self.slices.append(slice(pos, pos + len(selected)))
            pos += len(selected)
        if not indices:
            raise ValueError("Keine Datenpunkte nach Auswahl.")
        self.indices = np.array(indices, dtype=int)
        self.d = data.d[self.indices]
        self.cov = data.cov[np.ix_(self.indices, self.indices)]
        self.n = len(indices)
        self.lens_names = list(dict.fromkeys(lens for lens, _ in self.combos))
        self._cho = cho_factor(self.cov, lower=True)

    def chi2(self, model):
        residual = self.d - model
        return float(residual @ cho_solve(self._cho, residual))


def build(lens, sample, scale_cut=False):
    manifest = json.loads((BASE_RUN / "manifest.json").read_text())
    rows = [r for r in selections(manifest) if r["lens"] == lens]
    if not rows or sample not in ("full", "cut"):
        raise ValueError(f"Unbekannter Linsen-Bin oder Sample: {lens}, {sample}")
    original, old_theory, space, _ = corrected.build(lens=lens)
    keep = {(r["lens"], r["source"]) for r in rows if sample == "full" or r["keep"]}
    data = SubsetData(original, keep, rows[0]["lens_median"], scale_cut)
    theory = g.G2LTheory(data.combos, data.theta, old_theory.zs, old_theory.n_lenses,
                         old_theory.n_sources, emulator=old_theory.emu)
    return data, theory, space


def baseline_samples(lens):
    with np.load(BASE_RUN / f"chain_lens_{lens}.npz", allow_pickle=False) as f:
        chain = f["chain"]
        logp = f["lnprob"]
    burn = len(chain) // 2
    return chain[burn:].reshape(-1, chain.shape[-1]), logp[burn:].reshape(-1)


class IAPosterior:
    def __init__(self, data, theory, space, free_ia):
        self.data, self.theory, self.space = data, theory, space
        self.free_ia = free_ia

    def __call__(self, theta):
        base = theta[:-1] if self.free_ia else theta
        amplitude = float(theta[-1]) if self.free_ia else 0.0
        if self.free_ia and not IA_BOUNDS[0] <= amplitude <= IA_BOUNDS[1]:
            return -np.inf
        prior = self.space.lnprior(base)
        if not np.isfinite(prior):
            return -np.inf
        self.theory.corrections.ia_amplitude = amplitude
        prediction = self.theory.model_vector(base, self.space)
        if not np.all(np.isfinite(prediction)):
            raise RuntimeError("Nicht-endliche IA-Modellvorhersage.")
        return prior - 0.5 * self.data.chi2(prediction)


def jobs(manifest):
    rows = selections(manifest)
    result = []
    for lens in manifest["lenses"]:
        result.append({"lens": lens, "sample": "full", "free_ia": True, "scale_cut": False})
        result.append({"lens": lens, "sample": "full", "free_ia": True, "scale_cut": True})
        lens_rows = [r for r in rows if r["lens"] == lens]
        if any(not row["keep"] for row in lens_rows):
            result.extend([
                {"lens": lens, "sample": "cut", "free_ia": False, "scale_cut": False},
                {"lens": lens, "sample": "cut", "free_ia": True, "scale_cut": False},
            ])
    return result


def job_name(job):
    suffix = "rp1" if job["scale_cut"] else "originalscale"
    return f'{job["lens"]}__{job["sample"]}__{"freeIA" if job["free_ia"] else "noIA"}__{suffix}'
