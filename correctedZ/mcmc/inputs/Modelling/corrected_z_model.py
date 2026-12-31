"""Fit the existing G2L model against an isolated fixed-KiDZ input snapshot."""

from pathlib import Path

import numpy as np

import g2l_nn as g

ROOT = Path("/home/rhoffmann/MA")
RUN = ROOT / "correctedZ/mcmc"
SNAPSHOT = RUN / "inputs"
M_GOLD = {1: -0.0229, 2: -0.0160, 3: -0.0113, 4: 0.0199, 5: 0.0295, 6: 0.0445}


def build(theta_min=None, theta_max=None, lens=None, **theory_kwargs):
    """Construct the existing likelihood on saved correctedZ inputs."""
    zs, lenses, sources = g.load_nz(SNAPSHOT / "Tomobins", zmax=5.0, nz=5001)
    measurement = SNAPSHOT / "Modelling/Compare/ggl_measurements.npz"
    covariance = SNAPSHOT / "G2L/onecov_run/output/covariance_list.dat"
    cuts = SNAPSHOT / "G2L/theta_cuts.json"
    data = g.GGLData(meas_file=measurement, cov_file=covariance, lens=lens,
                     theta_min=theta_min, theta_max=theta_max, cuts_file=cuts)
    with np.load(measurement, allow_pickle=False) as meas:
        for (lens_name, source), theta, sl in zip(data.combos, data.theta, data.slices):
            key = f"{lens_name}_S{source}"
            full_theta = meas[f"theta_{key}"]
            positions = np.searchsorted(full_theta, theta)
            if (np.any(positions >= len(full_theta))
                    or not np.array_equal(full_theta[positions], theta)):
                raise ValueError(f"Winkelzuordnung fehlgeschlagen: {key}")
            factor = meas[f"boost_{key}"][positions] / (1 + M_GOLD[source])
            if not np.allclose(data.cov_scale[sl], factor, rtol=2e-6, atol=1e-10):
                raise ValueError(f"Kovarianz-Skalierung passt nicht zu KiDS-m und Boost: {key}")
    emu_path = SNAPSHOT / "Modelling/NN_GM/gm_emulator.npz"
    if "emulator" not in theory_kwargs:
        theory_kwargs["emulator"] = g.GMEmulator(emu_path)
    theory = g.G2LTheory(data.combos, data.theta, zs, lenses, sources, **theory_kwargs)
    space = g.ParamSpace(data.lens_names)
    return data, theory, space, g.G2LPosterior(data, theory, space)
