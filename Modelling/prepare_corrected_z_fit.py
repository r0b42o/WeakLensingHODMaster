"""Freeze correctedZ measurement, covariance and theory inputs for new fits."""

import json
import platform
import shutil
from pathlib import Path

import emcee
import numpy as np
import scipy

import corrected_z_model as corrected
import g2l_nn as g
from run_mcmc_corrected_z import sha256

ROOT = corrected.ROOT
OUT = ROOT / "correctedZ"
RUN = corrected.RUN
SNAP = corrected.SNAPSHOT


def main():
    if RUN.exists():
        raise FileExistsError(f"Fitverzeichnis existiert bereits: {RUN}")
    files = {
        "G2L/onecov_run/output/covariance_list.dat": OUT / "onecov_run/output/covariance_list.dat",
        "G2L/onecov_run/config_g2l.ini": OUT / "onecov_run/config_g2l.ini",
        "G2L/theta_cuts.json": OUT / "theta_cuts.json",
        "Modelling/Compare/ggl_measurements.npz": OUT / "ggl_measurements.npz",
        "Modelling/NN_GM/gm_emulator.npz": Path(g.EMU_FILE),
        "Modelling/g2l_nn.py": Path(g.__file__),
        "Modelling/corrected_z_model.py": Path(corrected.__file__),
        "Modelling/run_mcmc_corrected_z.py": Path(__file__).with_name("run_mcmc_corrected_z.py"),
        "Calibration/KiDZ_Legacy_unblind_final.fits":
            Path("/DATA02/rhoffmann/KiDs/Calibration/KiDZ_Legacy_unblind_final.fits"),
    }
    for subdir in ("KiDS", "DESI"):
        paths = sorted((OUT / "Tomobins" / subdir).glob("*_nz.ascii"))
        if len(paths) != (6 if subdir == "KiDS" else 5):
            raise ValueError(f"Unerwartete n(z)-Dateien in {subdir}: {paths}")
        files.update({f"Tomobins/{subdir}/{p.name}": p for p in paths})
    for source in files.values():
        if not source.is_file():
            raise FileNotFoundError(f"Fit-Eingabe fehlt: {source}")
    RUN.mkdir(parents=True)
    for relative, source in files.items():
        target = SNAP / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != sha256(source):
            raise RuntimeError(f"Fehler beim Sichern von {source}")
    data, theory, space, _ = corrected.build()
    model = theory.model_vector(space.fiducial(), space)
    if not np.all(np.isfinite(model)) or not np.isfinite(data.chi2(model)):
        raise ValueError("Die fiduzielle correctedZ-Vorhersage ist nicht endlich.")
    lenses = {}
    for lens in data.lens_names:
        lens_data, _, lens_space, _ = corrected.build(lens=lens)
        lenses[lens] = {
            "combos": [list(combo) for combo in lens_data.combos],
            "n_data": lens_data.n,
            "parameter_names": lens_space.names,
        }
    if len(lenses) != 5:
        raise ValueError(f"Erwartet werden fünf Linsen-Bins: {list(lenses)}")
    manifest = {
        "schema_version": 1,
        "model": "existing z-input emulator, fixed global KiDZ n(z), neutral residual corrections",
        "calibration_assumption": "global KiDZ weights transferred to footprint; no n(z) uncertainty",
        "nsteps": 15000, "nwalkers": 40, "workers_per_lens": 2, "seed": 1,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pyccl": g.ccl.__version__,
                     "emcee": emcee.__version__},
        "inputs_sha256": {name: sha256(SNAP / name) for name in sorted(files)},
        "lenses": lenses,
    }
    manifest_path = RUN / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Snapshot und Manifest gesichert: {RUN}", flush=True)


if __name__ == "__main__":
    main()
