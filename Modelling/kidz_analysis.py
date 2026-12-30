"""Exploratory KiDZ source-redshift comparison for the existing G2L model.

The published KiDZ weights describe the full Legacy population. Their
applicability to the selected KiDS footprint and pair weighting is an
assumption, not established by this module.
"""

import gzip
import sys
from pathlib import Path

import numpy as np
from astropy import constants, units as u
from astropy.io import fits

import g2l_nn as g

ROOT = Path("/home/rhoffmann/MA")
KIDZ_FILE = Path("/DATA02/rhoffmann/KiDs/Calibration/KiDZ_Legacy_unblind_final.fits")
SOURCE_FILE = Path("/DATA02/rhoffmann/KiDs/KiDS_Legacy_NS_unblind_final.fits.gz")
SNAPSHOT = ROOT / "Modelling/mcmc_runs/20261227_current_legacy_nn/inputs"
sys.path.insert(0, str(ROOT / "G2L"))
from footprint import _pixels_in_footprint, load_kids_footprint

TRAPZ = g.TRAPZ
FEATURES = ("Z_B", "MAG_GAAP_u", "MAG_GAAP_g", "MAG_GAAP_r", "MAG_GAAP_i1")


def load_calibration(path=KIDZ_FILE):
    """Read and validate the KiDZ columns used for the published global n(z)."""
    fields = (*FEATURES, "TOMOBIN", "z_spec", "final_weight")
    with fits.open(path, memmap=True) as hdus:
        missing = set(fields) - set(hdus[1].columns.names)
        if missing:
            raise ValueError(f"KiDZ-Spalten fehlen: {sorted(missing)}")
        data = {field: np.array(hdus[1].data[field]) for field in fields}
    for bin_id in range(1, 7):
        sel = data["TOMOBIN"] == bin_id
        z, weight = data["z_spec"][sel], data["final_weight"][sel]
        if (not sel.any() or not np.all(np.isfinite(z)) or np.any(z < 0)
                or not np.all(np.isfinite(weight)) or np.any(weight < 0)
                or weight.sum() <= 0):
            raise ValueError(f"Ungültige KiDZ-Rotverschiebungen oder Gewichte in Bin {bin_id}.")
    return data


def calibrated_nz(calibration, zs, bin_width=0.05):
    """Return normalized z_spec distributions on zs without discarding tails."""
    zs = np.asarray(zs, dtype=float)
    if (zs.ndim != 1 or len(zs) < 2 or not np.all(np.isfinite(zs))
            or zs[0] != 0 or np.any(np.diff(zs) <= 0)
            or not np.isfinite(bin_width) or bin_width <= 0):
        raise ValueError("Das Quellgitter muss endlich, aufsteigend und bei z=0 beginnen.")
    if np.max(np.diff(zs)) > bin_width / 2:
        raise ValueError("Das Quellgitter ist für die Histogrammbreite zu grob.")
    n_bins = int(round(zs[-1] / bin_width))
    if n_bins < 1 or not np.isclose(n_bins * bin_width, zs[-1], rtol=0, atol=1e-10):
        raise ValueError("Gitterende muss ein ganzzahliges Vielfaches der Histogrammbreite sein.")
    edges = np.linspace(0, zs[-1], n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    result, info = {}, {}
    for bin_id in range(1, 7):
        sel = calibration["TOMOBIN"] == bin_id
        z = np.asarray(calibration["z_spec"][sel], dtype=float)
        w = np.asarray(calibration["final_weight"][sel], dtype=float)
        if (z.size == 0 or not np.all(np.isfinite(z)) or np.any(z < 0)
                or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0):
            raise ValueError(f"Ungültige Kalibrationsdaten in Bin {bin_id}.")
        if np.any(z > edges[-1]):
            raise ValueError(f"KiDZ-Bin {bin_id} reicht über das Gitterende {edges[-1]}.")
        hist, _ = np.histogram(z, bins=edges, weights=w)
        bin_density = hist / np.diff(edges)
        density = np.interp(zs, centers, bin_density, left=bin_density[0], right=bin_density[-1])
        area = TRAPZ(density, zs)
        if not np.isfinite(area) or area <= 0:
            raise ValueError(f"Histogramm von Bin {bin_id} ist auf dem Gitter leer.")
        result[bin_id] = density / area
        info[bin_id] = {
            "n": int(len(z)), "n_zero": int(np.count_nonzero(w == 0)),
            "n_eff": float(w.sum() ** 2 / np.sum(w ** 2)),
            "fraction_above_2": float(w[z > 2].sum() / w.sum()),
            "max_z": float(z.max()), "integral": float(TRAPZ(result[bin_id], zs)),
        }
    return result, info


def read_source_coverage(path=SOURCE_FILE, stride=32, chunk_size=131072):
    """Count all selected sources and sample photometry every `stride`th FITS row.

    The systematic sample can be affected by catalog ordering; it is not a
    random sample and cannot establish high-dimensional representativeness.
    """
    if stride < 1 or chunk_size < 1:
        raise ValueError("stride und chunk_size müssen positiv sein.")
    footprint = load_kids_footprint()
    fields = (*FEATURES, "TOMOBIN", "weight")
    samples = {field: [] for field in fields}
    counts = np.zeros(6, dtype=np.int64)
    out_of_range_weight = np.zeros(6)
    valid_weight = np.zeros(6)
    total = 0
    with gzip.open(path, "rb") as stream:
        primary = fits.Header.fromfile(stream, sep="", endcard=True, padding=True)
        if primary.get("NAXIS") != 0:
            raise ValueError("Nicht unterstützte FITS-Primärdaten.")
        header = fits.Header.fromfile(stream, sep="", endcard=True, padding=True)
        columns = fits.ColDefs([
            fits.Column(name=header[f"TTYPE{i}"], format=header[f"TFORM{i}"])
            for i in range(1, header["TFIELDS"] + 1)
        ])
        dtype = columns.dtype.newbyteorder(">")
        if dtype.itemsize != header["NAXIS1"]:
            raise ValueError("FITS-Zeilenlänge stimmt nicht.")
        missing = set((*fields, "RAJ2000", "DECJ2000")) - set(dtype.names)
        if missing:
            raise ValueError(f"KiDS-Spalten fehlen: {sorted(missing)}")
        while total < header["NAXIS2"]:
            count = min(chunk_size, header["NAXIS2"] - total)
            payload = stream.read(count * dtype.itemsize)
            if len(payload) != count * dtype.itemsize:
                raise EOFError("KiDS-FITS-Katalog ist unvollständig.")
            rows = np.frombuffer(payload, dtype=dtype)
            ra, dec = rows["RAJ2000"], rows["DECJ2000"]
            valid = np.isfinite(ra) & np.isfinite(dec) & (dec >= -15) & (dec <= 90)
            idx = np.flatnonzero(valid)
            _, inside = _pixels_in_footprint(
                ra[idx], dec[idx], footprint.pixels, footprint.nside, footprint.nest
            )
            idx = idx[inside]
            selected = rows[idx]
            for bin_id in range(1, 7):
                group = selected[selected["TOMOBIN"] == bin_id]
                counts[bin_id - 1] += len(group)
                z, w = group["Z_B"], group["weight"]
                if np.any(~np.isfinite(w)) or np.any(w < 0):
                    raise ValueError(f"Ungültige KiDS-Shape-Gewichte in Bin {bin_id}.")
                good = np.isfinite(z)
                valid_weight[bin_id - 1] += w[good].sum()
                out_of_range_weight[bin_id - 1] += w[good & ((z < 0) | (z > 2))].sum()
            sample = rows[idx[(total + idx) % stride == 0]]
            for field in fields:
                samples[field].append(np.array(sample[field]))
            total += count
    if np.any(valid_weight <= 0):
        raise ValueError("Mindestens ein Bin enthält kein gültiges Shape-Gewicht.")
    return {
        "counts": counts, "rows_read": total, "stride": stride,
        "photo_weight_outside_0_2": out_of_range_weight / valid_weight,
        "sample": {field: np.concatenate(parts) for field, parts in samples.items()},
    }


def photometric_values(data, field):
    """Common 1D photometry, excluding invalid magnitudes."""
    x = np.asarray(data[field], dtype=float)
    if field == "Z_B":
        return x, np.isfinite(x)
    r = np.asarray(data["MAG_GAAP_r"], dtype=float)
    valid = np.isfinite(x) & (x > 0) & (x < 40)
    if field != "MAG_GAAP_r":
        valid &= np.isfinite(r) & (r > 0) & (r < 40)
        x = x - r
    return x, valid


def load_combinations(path):
    """Use exactly the lens/source combinations stored with the measurement."""
    combos, theta = [], []
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            if key.startswith("gammat_"):
                lens, source = key[len("gammat_"):].rsplit("_S", 1)
                combos.append((lens, int(source)))
                theta.append(np.array(data[f"theta_{lens}_S{source}"]))
    if not combos:
        raise ValueError(f"Keine Messkombinationen in {path}.")
    return combos, theta


def source_distributions(calibration, tomo_dir=SNAPSHOT / "Tomobins", zmax=5.0, dz=0.001):
    """Old and KiDZ distributions on the same extended grid and unchanged lens n(z)."""
    if not np.isfinite(zmax) or not np.isfinite(dz) or dz <= 0 or zmax <= 0:
        raise ValueError("zmax und dz müssen endlich und positiv sein.")
    intervals = round(zmax / dz)
    if intervals < 1 or not np.isclose(intervals * dz, zmax, rtol=0, atol=1e-10):
        raise ValueError("zmax muss ein ganzzahliges Vielfaches von dz sein.")
    zs, lenses, photo = g.load_nz(tomo_dir=tomo_dir, zmax=zmax, nz=intervals + 1)
    calibrated, info = calibrated_nz(calibration, zs)
    if set(photo) != set(calibrated):
        raise ValueError("Photo-z- und KiDZ-Tomobins stimmen nicht überein.")
    return zs, lenses, photo, calibrated, info


def efficiency_grid(zs, n_source, lens_z, cosmo):
    """Physical Sigma_crit^-1 in pc^2/Msun, with foreground contribution zero."""
    zs = np.asarray(zs)
    lens_z = np.atleast_1d(lens_z)
    chi_s = g.ccl.comoving_radial_distance(cosmo, 1 / (1 + zs))
    chi_l = g.ccl.comoving_radial_distance(cosmo, 1 / (1 + lens_z))
    ratio = np.divide(chi_l[:, None], chi_s[None, :],
                      out=np.zeros((len(lens_z), len(zs))), where=chi_s[None, :] > 0)
    geometry = np.where((zs[None, :] > lens_z[:, None]) & (chi_s[None, :] > 0),
                        np.maximum(1 - ratio, 0), 0)
    dl = chi_l / (1 + lens_z)
    factor = (4 * np.pi * constants.G / constants.c**2 * u.Mpc).to(u.pc**2 / u.M_sun).value
    inverse = factor * dl * TRAPZ(n_source[None, :] * geometry, zs, axis=1)
    foreground = TRAPZ(n_source[None, :] * (zs[None, :] <= lens_z[:, None]), zs, axis=1)
    return inverse, foreground


def lens_averaged_efficiencies(zs, lenses, sources, cosmo):
    """Average source efficiency and foreground fraction over each lens n(z)."""
    result = {}
    for lens, nl in lenses.items():
        norm = TRAPZ(nl, zs)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"Ungültiges Linsen-n(z): {lens}")
        nonzero = np.flatnonzero(nl > 0)
        indices = np.arange(max(0, nonzero[0] - 1), min(len(zs), nonzero[-1] + 2))
        for source, ns in sources.items():
            inverse, foreground = efficiency_grid(zs, ns, zs[indices], cosmo)
            result[lens, source] = (
                float(TRAPZ(nl[indices] * inverse, zs[indices]) / norm),
                float(TRAPZ(nl[indices] * foreground, zs[indices]) / norm),
            )
    return result


def lens_averaged_calibration_foreground(zs, lenses, calibration):
    """Weighted fraction with z_spec <= z_l, averaged over the lens distribution."""
    result = {}
    for source in range(1, 7):
        selected = calibration["TOMOBIN"] == source
        z, w = calibration["z_spec"][selected], calibration["final_weight"][selected]
        order = np.argsort(z)
        z, w = z[order], w[order]
        cumulative = np.r_[0.0, np.cumsum(w)] / w.sum()
        fraction = cumulative[np.searchsorted(z, zs, side="right")]
        for lens, nl in lenses.items():
            result[lens, source] = float(TRAPZ(nl * fraction, zs) / TRAPZ(nl, zs))
    return result
