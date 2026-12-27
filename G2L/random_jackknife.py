"""Cached random-source jackknife covariance and approximate null tests."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import healpy
import numpy as np
import treecorr
from scipy import stats

import jackknife_cov


CACHE_VERSION = 1
_ARRAY_NAMES = ("r", "gamma_t", "gamma_x", "cov", "cov_x")


def _update_file_hash(digest, path):
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)


def _base_fingerprint(config, mask_path, npatch):
    digest = hashlib.sha256()
    parameters = {
        "cache_version": CACHE_VERSION,
        "config": config,
        "npatch": int(npatch),
        "treecorr": treecorr.__version__,
        "healpy": healpy.__version__,
        "numpy": np.__version__,
    }
    digest.update(json.dumps(parameters, sort_keys=True, allow_nan=False).encode("utf-8"))
    _update_file_hash(digest, mask_path)
    _update_file_hash(digest, Path(jackknife_cov.__file__))
    _update_file_hash(digest, Path(__file__))
    return digest


def _array_fingerprint(digest, name, array):
    array = np.ascontiguousarray(array, dtype=np.float64)
    digest.update(name.encode("utf-8"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return array


def _empty_cache():
    return {"version": CACHE_VERSION, "entries": {}, "correlations": {}}, {}


def _load_cache(path):
    if not path.exists():
        return _empty_cache()

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata.get("version") != CACHE_VERSION:
            raise ValueError(f"Unbekannte Random-Jackknife-Cacheversion: {path}")
        if not isinstance(metadata.get("entries"), dict):
            raise ValueError(f"Ungültige Random-Jackknife-Metadaten: {path}")
        if not isinstance(metadata.get("correlations", {}), dict):
            raise ValueError(f"Ungültige Random-Korrelationsmetadaten: {path}")
        metadata.setdefault("correlations", {})
        arrays = {
            key: np.array(archive[key])
            for key in archive.files
            if key != "metadata"
        }
    return metadata, arrays


def _save_cache(path, metadata, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as file:
            temporary_path = Path(file.name)
            np.savez(
                file,
                metadata=np.array(json.dumps(metadata, sort_keys=True, allow_nan=False)),
                **arrays,
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _validate_result(result, n_bins, key):
    if int(result["npatch"]) < 2:
        raise ValueError(f"Zu wenige Random-Jackknife-Patches: {key}")
    for name in ("r", "gamma_t", "gamma_x"):
        value = np.asarray(result[name])
        if value.shape != (n_bins,) or not np.all(np.isfinite(value)):
            raise ValueError(f"Ungültiger Random-Jackknife-Vektor {name}: {key}")
    for name in ("cov", "cov_x"):
        value = np.asarray(result[name])
        if (
            value.shape != (n_bins, n_bins)
            or not np.all(np.isfinite(value))
            or not np.allclose(value, value.T, rtol=1e-10, atol=1e-20)
            or np.any(np.diag(value) < 0)
        ):
            raise ValueError(f"Ungültige Random-Jackknife-Kovarianz {name}: {key}")


def _correlation_fingerprint(config, random_cat, source_cat):
    digest = hashlib.sha256()
    parameters = {
        "cache_version": CACHE_VERSION,
        "kind": "random_source_correlation",
        "config": config,
        "treecorr": treecorr.__version__,
        "numpy": np.__version__,
        "random_coords": random_cat.coords,
        "source_coords": source_cat.coords,
    }
    digest.update(json.dumps(parameters, sort_keys=True, allow_nan=False).encode("utf-8"))
    _update_file_hash(digest, Path(__file__))
    for label, cat, fields in (
        ("random", random_cat, ("ra", "dec", "w", "wpos")),
        ("source", source_cat, ("ra", "dec", "w", "wpos", "g1", "g2")),
    ):
        for field in fields:
            array = getattr(cat, field)
            if array is None:
                digest.update(f"{label}.{field}=None".encode("utf-8"))
            else:
                _array_fingerprint(digest, f"{label}.{field}", array)
    return digest.hexdigest()


def _correlation_to_array(correlation):
    with tempfile.TemporaryDirectory(prefix="random-correlation-") as directory:
        path = Path(directory) / "correlation.fits"
        correlation.write(str(path), file_type="FITS")
        return np.frombuffer(path.read_bytes(), dtype=np.uint8).copy()


def _correlation_from_array(data):
    with tempfile.TemporaryDirectory(prefix="random-correlation-") as directory:
        path = Path(directory) / "correlation.fits"
        path.write_bytes(np.asarray(data, dtype=np.uint8).tobytes())
        return treecorr.NGCorrelation.from_file(str(path), file_type="FITS")


def load_or_compute_random_correlations(samples, source_cats, config, *, cache_path):
    """Cache full-survey TreeCorr random-source correlations for GGL subtraction."""
    cache_path = Path(cache_path)
    metadata, arrays = _load_cache(cache_path)
    results = {}

    for sample in samples.values():
        for lens_name, source_bin_numbers in sample["allowed"].items():
            random_cat = sample["randoms"][lens_name]
            for source_bin in source_bin_numbers:
                key = (lens_name, int(source_bin))
                if key in results:
                    raise ValueError(f"Doppelte Random-Korrelationskombination: {key}")
                source_cat = source_cats[source_bin]
                fingerprint = _correlation_fingerprint(config, random_cat, source_cat)
                cache_key = hashlib.sha256(
                    json.dumps(key, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                entry = metadata["correlations"].get(cache_key)
                if entry is not None and entry["fingerprint"] == fingerprint:
                    correlation = _correlation_from_array(arrays[f"{cache_key}_correlation"])
                    print(f"Random-Korrelation geladen: {lens_name} x source {source_bin}")
                else:
                    if entry is not None:
                        print(f"Random-Korrelation-Eingaben geändert: {lens_name} x source {source_bin}")
                    print(f"Random-Korrelation berechnen: {lens_name} x source {source_bin}", flush=True)
                    correlation = treecorr.NGCorrelation(config)
                    correlation.process(random_cat, source_cat)
                    arrays[f"{cache_key}_correlation"] = _correlation_to_array(correlation)
                    metadata["correlations"][cache_key] = {
                        "fingerprint": fingerprint,
                        "lens_name": lens_name,
                        "source_bin": int(source_bin),
                    }
                    _save_cache(cache_path, metadata, arrays)
                results[key] = correlation

    return results


def load_or_compute_random_jackknife(
    samples,
    source_bins,
    config,
    *,
    mask_path,
    cache_path,
    npatch=100,
):
    """Load or calculate the uncalibrated random-source signals and covariances.

    Each sample contains ``allowed``, ``randoms``, ``ra_column`` and
    ``dec_column``. The cache is updated atomically after each combination.
    """
    cache_path = Path(cache_path)
    metadata, arrays = _load_cache(cache_path)
    base = _base_fingerprint(config, mask_path, npatch)
    results = {}

    for sample in samples.values():
        for lens_name, source_bin_numbers in sample["allowed"].items():
            random_df = sample["randoms"][lens_name]
            for source_bin in source_bin_numbers:
                key = (lens_name, int(source_bin))
                if key in results:
                    raise ValueError(f"Doppelte Random-Jackknife-Kombination: {key}")

                source_df = source_bins[source_bin]
                digest = base.copy()
                values = {}
                columns = (
                    ("random_ra", random_df, sample["ra_column"]),
                    ("random_dec", random_df, sample["dec_column"]),
                    ("source_ra", source_df, "RAJ2000"),
                    ("source_dec", source_df, "DECJ2000"),
                    ("source_g1", source_df, "e1"),
                    ("source_g2", source_df, "e2"),
                    ("source_weight", source_df, "weight"),
                )
                for name, df, column in columns:
                    values[name] = _array_fingerprint(digest, name, df[column].to_numpy())
                fingerprint = digest.hexdigest()
                cache_key = hashlib.sha256(
                    json.dumps(key, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                entry = metadata["entries"].get(cache_key)

                if entry is not None and entry["fingerprint"] == fingerprint:
                    result = {name: arrays[f"{cache_key}_{name}"] for name in _ARRAY_NAMES}
                    result["npatch"] = entry["npatch"]
                    _validate_result(result, config["nbins"], key)
                    print(f"Random-Jackknife geladen: {lens_name} x source {source_bin}")
                else:
                    if entry is not None:
                        print(f"Random-Jackknife-Eingaben geändert: {lens_name} x source {source_bin}")
                    print(f"Random-Jackknife berechnen: {lens_name} x source {source_bin}", flush=True)
                    result = jackknife_cov.jackknife_covariance(
                        values["random_ra"],
                        values["random_dec"],
                        values["source_ra"],
                        values["source_dec"],
                        values["source_g1"],
                        values["source_g2"],
                        config,
                        src_w=values["source_weight"],
                        mask_path=mask_path,
                        npatch=npatch,
                        include_cross_covariance=True,
                    )
                    _validate_result(result, config["nbins"], key)
                    for name in _ARRAY_NAMES:
                        arrays[f"{cache_key}_{name}"] = np.asarray(result[name])
                    metadata["entries"][cache_key] = {
                        "fingerprint": fingerprint,
                        "lens_name": lens_name,
                        "source_bin": int(source_bin),
                        "npatch": int(result["npatch"]),
                    }
                    _save_cache(cache_path, metadata, arrays)
                    result = {name: result[name] for name in _ARRAY_NAMES} | {
                        "npatch": int(result["npatch"])
                    }

                results[key] = result

    return results


def random_null_test(result, theta_max=100.0):
    """Approximate two-sided-component null tests using full covariance blocks."""
    if not np.isfinite(theta_max) or theta_max <= 0:
        raise ValueError("theta_max muss endlich und positiv sein.")
    r = np.asarray(result["r"])
    selected = np.isfinite(r) & (r > 0) & (r <= theta_max)
    dof = int(np.count_nonzero(selected))
    npatch = int(result["npatch"])
    if dof == 0:
        raise ValueError("Keine Winkelbins innerhalb der Random-Jackknife-Grenze.")
    if npatch <= dof + 2:
        raise ValueError(
            f"Zu wenige Jackknife-Patches ({npatch}) für {dof} Winkelbins "
            "und die Hartlap-Näherung."
        )

    hartlap = (npatch - dof - 2) / (npatch - 1)
    outcome = {"dof": dof, "npatch": npatch, "hartlap": hartlap, "selected": selected}
    for component, signal_name, cov_name in (
        ("t", "gamma_t", "cov"),
        ("x", "gamma_x", "cov_x"),
    ):
        vector = np.asarray(result[signal_name])[selected]
        covariance = np.asarray(result[cov_name])[np.ix_(selected, selected)]
        if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(covariance)):
            raise ValueError(f"Nicht-endliches Random-Jackknife-Signal oder Kovarianz: {component}")
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"Random-Jackknife-Kovarianz für {component} ist nicht positiv definit."
            ) from error
        whitened = np.linalg.solve(cholesky, vector)
        chi2 = float(hartlap * (whitened @ whitened))
        outcome[f"chi2_{component}"] = chi2
        outcome[f"p_{component}"] = float(stats.chi2.sf(chi2, dof))

    return outcome
