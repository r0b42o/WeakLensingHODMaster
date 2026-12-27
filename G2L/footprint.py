"""KiDS HEALPix footprint loading and catalog-selection helpers."""

import json
from dataclasses import dataclass

import numpy as np


DEFAULT_FOOTPRINT_PATH = (
    "/home/rhoffmann/MA/Footprint/Overlap/"
    "kids_north_healpix_native_mask.npz"
)


@dataclass(frozen=True)
class HealpixFootprint:
    pixels: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    metadata: dict
    nside: int
    ordering: str
    nest: bool


def _healpy():
    import healpy

    return healpy


def load_kids_footprint(path=DEFAULT_FOOTPRINT_PATH):
    hp = _healpy()
    with np.load(path, allow_pickle=False) as saved:
        pixels = saved["healpix_index"]
        ra_deg = saved["ra_deg"]
        dec_deg = saved["dec_deg"]
        metadata = json.loads(str(saved["metadata_json"]))

    if metadata["pixelization"] != "HEALPIX":
        raise ValueError("Der Footprint ist keine HEALPix-Maske.")
    if metadata.get("mask_scope") != "KiDS-only":
        raise ValueError("Erwartet wird die KiDS-only-HEALPix-Maske ohne DESI-Abzug.")
    nside = int(metadata["nside"])
    ordering = metadata["ordering"]
    if ordering not in ("RING", "NESTED"):
        raise ValueError(f"Unbekanntes HEALPix-Ordering: {ordering!r}")
    nest = ordering == "NESTED"
    if not hp.isnsideok(nside, nest=nest):
        raise ValueError(f"Ungültiges HEALPix-NSIDE: {nside}")
    if (
        pixels.ndim != 1
        or not np.issubdtype(pixels.dtype, np.integer)
        or len(pixels) == 0
        or len(pixels) != metadata["n_pixels"]
        or len(pixels) != len(ra_deg)
        or len(pixels) != len(dec_deg)
        or np.any(pixels < 0)
        or np.any(pixels >= hp.nside2npix(nside))
        or np.any(np.diff(pixels) <= 0)
    ):
        raise ValueError(
            "KiDS-HEALPix-Maske enthält ungültige oder nicht eindeutig sortierte Pixel."
        )

    return HealpixFootprint(
        pixels=pixels,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        metadata=metadata,
        nside=nside,
        ordering=ordering,
        nest=nest,
    )


def _valid_coordinates(ra, dec):
    return (
        np.isfinite(ra)
        & np.isfinite(dec)
        & (dec >= -90.0)
        & (dec <= 90.0)
    )


def _pixels_in_footprint(ra, dec, footprint_pixels, footprint_nside, footprint_nest):
    hp = _healpy()
    pixels = hp.ang2pix(
        footprint_nside,
        np.mod(ra, 360.0),
        dec,
        nest=footprint_nest,
        lonlat=True,
    )
    positions = np.searchsorted(footprint_pixels, pixels)
    matches = positions < len(footprint_pixels)
    matches[matches] = footprint_pixels[positions[matches]] == pixels[matches]
    return pixels, matches


def filter_catalog_by_footprint(
    df,
    ra_column,
    dec_column,
    footprint_pixels,
    footprint_nside,
    footprint_nest,
    chunk_size=1_000_000,
):
    if chunk_size < 1:
        raise ValueError("chunk_size muss mindestens 1 sein.")

    ra = np.asarray(df[ra_column], dtype=np.float64)
    dec = np.asarray(df[dec_column], dtype=np.float64)
    selected = np.zeros(len(df), dtype=bool)

    for start in range(0, len(df), chunk_size):
        stop = min(start + chunk_size, len(df))
        ra_chunk = ra[start:stop]
        dec_chunk = dec[start:stop]
        valid = _valid_coordinates(ra_chunk, dec_chunk)
        _, matches = _pixels_in_footprint(
            ra_chunk[valid],
            dec_chunk[valid],
            footprint_pixels,
            footprint_nside,
            footprint_nest,
        )
        selected[start:stop][valid] = matches

    return df.iloc[np.flatnonzero(selected)].copy()


def random_coverage_pixels(
    df,
    ra_column,
    dec_column,
    footprint_pixels,
    footprint_nside,
    footprint_nest,
    chunk_size=1_000_000,
):
    if chunk_size < 1:
        raise ValueError("chunk_size muss mindestens 1 sein.")

    covered_pixels = np.empty(0, dtype=np.int64)
    for start in range(0, len(df), chunk_size):
        stop = min(start + chunk_size, len(df))
        ra = np.asarray(df[ra_column].iloc[start:stop], dtype=np.float64)
        dec = np.asarray(df[dec_column].iloc[start:stop], dtype=np.float64)
        valid = _valid_coordinates(ra, dec)
        if not np.any(valid):
            continue
        pixels, matches = _pixels_in_footprint(
            ra[valid],
            dec[valid],
            footprint_pixels,
            footprint_nside,
            footprint_nest,
        )
        if not np.all(matches):
            raise ValueError(
                "Ein zuvor auf KiDS gefilterter Random liegt außerhalb der KiDS-Maske."
            )
        covered_pixels = np.union1d(covered_pixels, pixels)

    if covered_pixels.size == 0:
        raise ValueError(
            "Der Randomkatalog enthält keine gültigen Positionen innerhalb der KiDS-Maske."
        )
    return covered_pixels


def count_rows_outside_random_coverage(
    df,
    ra_column,
    dec_column,
    coverage_pixels,
    footprint_nside,
    footprint_nest,
):
    ra = np.asarray(df[ra_column], dtype=np.float64)
    dec = np.asarray(df[dec_column], dtype=np.float64)
    valid = _valid_coordinates(ra, dec)
    _, matches = _pixels_in_footprint(
        ra[valid],
        dec[valid],
        coverage_pixels,
        footprint_nside,
        footprint_nest,
    )
    return int(np.count_nonzero(~valid) + np.count_nonzero(~matches))


def iter_rows_in_pixel_set(
    df,
    ra_column,
    dec_column,
    pixel_set,
    footprint_nside,
    footprint_nest,
    chunk_size=1_000_000,
):
    if chunk_size < 1:
        raise ValueError("chunk_size muss mindestens 1 sein.")

    for start in range(0, len(df), chunk_size):
        stop = min(start + chunk_size, len(df))
        ra = np.asarray(df[ra_column].iloc[start:stop], dtype=np.float64)
        dec = np.asarray(df[dec_column].iloc[start:stop], dtype=np.float64)
        valid = _valid_coordinates(ra, dec)
        if not np.any(valid):
            continue
        pixels, matches = _pixels_in_footprint(
            ra[valid],
            dec[valid],
            pixel_set,
            footprint_nside,
            footprint_nest,
        )
        if np.any(matches):
            yield start + np.flatnonzero(valid)[matches]
