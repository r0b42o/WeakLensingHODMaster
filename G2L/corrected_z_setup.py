"""Inputs for the isolated, fixed-KiDZ-redshift GGL workflow."""

import configparser
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/rhoffmann/MA")
sys.path.insert(0, str(ROOT / "Modelling"))
from kidz_analysis import calibrated_nz, load_calibration


def write_kidz_distributions(output_dir, zmax=5.0, dz=0.001, *, left_edges=False):
    """Write normalized n(z) on a fine grid with explicit coordinate semantics."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Quell-n(z)-Verzeichnis fehlt: {output_dir}")
    if not np.isfinite(dz) or not np.isfinite(zmax) or dz <= 0 or zmax <= 0:
        raise ValueError("Ungültiges Rotverschiebungsgitter.")
    n = round(zmax / dz)
    if n < 1 or not np.isclose(n * dz, zmax, rtol=0, atol=1e-10):
        raise ValueError("Ungültiges Rotverschiebungsgitter.")
    z = np.linspace(0, zmax, n + 1)
    sources, info = calibrated_nz(load_calibration(), z)
    centers = (np.arange(n) + 0.5) * dz
    coordinates = np.arange(n) * dz if left_edges else centers
    for bin_id, nz in sources.items():
        y = np.interp(centers, z, nz)
        area = np.trapezoid(y, centers)
        if not np.isfinite(area) or area <= 0 or abs(area - 1) > 1e-3:
            raise ValueError(f"Ungültige KiDZ-Normierung in Bin {bin_id}: {area}")
        y /= area
        path = output_dir / f"source_bin{bin_id}_nz.ascii"
        np.savetxt(path, np.column_stack((coordinates, y)), header=(
            f"KiDZ global TOMOBIN {bin_id}: z_spec, final_weight; "
            f"{'left bin edges' if left_edges else 'bin centers'}; "
            "fixed calibration, transfer to footprint assumed"
        ))
        print(f"KiDZ Bin {bin_id}: {info[bin_id]['n']} Spektren, "
              f"N_eff={info[bin_id]['n_eff']:.1f}, Integral={np.trapezoid(y, centers):.8f}")


def configure_onecovariance(ini_path, source_dir, ncores=50):
    """Replace source n(z) only after the standard overlap statistics are built."""
    ini_path = Path(ini_path)
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str
    if not cp.read(ini_path):
        raise FileNotFoundError(ini_path)
    if not 1 <= ncores <= 50:
        raise ValueError("OneCovariance benötigt zwischen 1 und 50 Kernen.")
    write_kidz_distributions(source_dir, left_edges=True)
    cp["misc"]["num_cores"] = str(ncores)
    cp["redshift"]["value_loc_in_lensbin"] = "left"
    # Avoid writing alms into the shared OneCovariance working directory.
    cp["output settings"]["save_alms"] = "False"
    with ini_path.open("w", encoding="utf-8") as file:
        cp.write(file)
