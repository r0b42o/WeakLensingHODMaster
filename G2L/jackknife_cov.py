"""Jackknife-Kovarianz fuer GGL (gamma_t) mit TreeCorr auf Basis von HEALPix-Patches.

Die Patches sind 100 gleich grosse Gruppen von Pixeln der KiDS-HEALPix-Maske
(NEST-Reihenfolge, raeumlich kompakt). Leave-one-out:
TreeCorr laesst jeweils einen Patch weg und bestimmt daraus die Streuung.

Hauptfunktion: jackknife_covariance(...)
"""

import json

import numpy as np
import healpy as hp
import treecorr

DEFAULT_MASK = "/home/rhoffmann/MA/Footprint/Overlap/kids_north_healpix_native_mask.npz"
DEFAULT_NPATCH = 100  # ~5.8 deg^2 pro Patch


def load_mask_pixels(mask_path=DEFAULT_MASK):
    """Liefert (nside, nest, sortierte Pixelliste) der KiDS-HEALPix-Maske."""
    m = np.load(mask_path, allow_pickle=True)
    meta = json.loads(str(m["metadata_json"]))
    nest = meta["ordering"].upper() == "NEST"
    return int(meta["nside"]), nest, np.sort(m["healpix_index"].astype(np.int64))


def make_patch_edges(nside_mask, nest, mask_pixels, npatch=DEFAULT_NPATCH):
    """Teilt die Maskenpixel in npatch gleich grosse Patches.

    Die Pixel werden in NEST-Reihenfolge (raeumlich kompakte Kurve) sortiert und in
    gleich lange Stuecke geteilt. Rueckgabe: Start-Pixel (NEST) jedes Patches.
    """
    pix_nest = mask_pixels if nest else hp.ring2nest(nside_mask, mask_pixels)
    pix_nest = np.sort(pix_nest)
    return pix_nest[np.linspace(0, len(pix_nest), npatch, endpoint=False).astype(int)]


def assign_patches(ra, dec, nside_mask, nest, mask_pixels, starts):
    """Patch-Index je Objekt; -1 fuer Objekte ausserhalb der Maske."""
    pix = hp.ang2pix(nside_mask, np.mod(np.asarray(ra, dtype=np.float64), 360.0),
                     np.asarray(dec, dtype=np.float64), nest=nest, lonlat=True)
    pos = np.clip(np.searchsorted(mask_pixels, pix), 0, len(mask_pixels) - 1)
    inside = mask_pixels[pos] == pix
    pix_nest = pix if nest else hp.ring2nest(nside_mask, pix)
    return np.where(inside, np.searchsorted(starts, pix_nest, side="right") - 1, -1)


def _make_cat(ra, dec, patch, g1=None, g2=None, w=None):
    sel = patch >= 0
    kw = dict(ra=np.asarray(ra)[sel], dec=np.asarray(dec)[sel], ra_units="deg",
              dec_units="deg", patch=patch[sel])
    if g1 is not None:
        kw["g1"] = np.asarray(g1)[sel]
        kw["g2"] = np.asarray(g2)[sel]
    if w is not None:
        kw["w"] = np.asarray(w)[sel]
    return treecorr.Catalog(**kw)


def jackknife_covariance(
    lens_ra, lens_dec, src_ra, src_dec, src_g1, src_g2,
    config, src_w=None, rand_ra=None, rand_dec=None,
    m_calibration=1.0, mask_path=DEFAULT_MASK, npatch=DEFAULT_NPATCH,
    include_cross_covariance=False,
):
    """Jackknife-Kovarianz von gamma_t (und gamma_x) fuer ein Lens/Source-Paar.

    Mit Randoms: Kovarianz des random-subtrahierten Signals
    gamma_t = M * (xi_lens - xi_rand), gemeinsam ueber die Patches bestimmt
    (Korrelation zwischen Lens- und Random-Signal wird beruecksichtigt).
    Ohne Randoms: Kovarianz des reinen Lens-Signals.

    config: TreeCorr-Dict (nbins, min_sep, max_sep, sep_units).
    Rueckgabe dict: r, gamma_t, gamma_x, cov (nbins x nbins), sigma, npatch,
    cov_lens, cov_rand (nur mit Randoms). Optional enthalten cov_x und
    cov_lens_x die Kreuzschub-Kovarianzen des korrigierten bzw. reinen
    Lens-Signals; gamma_lens_x ist das zugehoerige reine Lens-Signal.
    """
    nside_mask, nest, pixels = load_mask_pixels(mask_path)
    starts = make_patch_edges(nside_mask, nest, pixels, npatch)
    keep = starts
    args = (nside_mask, nest, pixels, starts)

    # Patches muessen in allen Katalogen besetzt sein, sonst Probleme in TreeCorr
    sets = [assign_patches(src_ra, src_dec, *args),
            assign_patches(lens_ra, lens_dec, *args)]
    if rand_ra is not None:
        sets.append(assign_patches(rand_ra, rand_dec, *args))
    populated = np.ones(len(keep), dtype=bool)
    for p in sets:
        populated &= np.bincount(p[p >= 0], minlength=len(keep)) > 0
    new_id = np.cumsum(populated) - 1
    remap = lambda p: np.where((p >= 0) & populated[np.clip(p, 0, None)], new_id[np.clip(p, 0, None)], -1)
    sets = [remap(p) for p in sets]
    npatch = int(populated.sum())
    if npatch < 2:
        raise ValueError("Zu wenige Patches fuer Jackknife")

    src = _make_cat(src_ra, src_dec, sets[0], src_g1, src_g2, src_w)
    lens = _make_cat(lens_ra, lens_dec, sets[1])

    ng = treecorr.NGCorrelation(config)
    ng.process(lens, src)
    corrs = [ng]
    if rand_ra is not None:
        rand = _make_cat(rand_ra, rand_dec, sets[2])
        rg = treecorr.NGCorrelation(config)
        rg.process(rand, src)
        corrs.append(rg)

    def f_t(cs):
        return m_calibration * (cs[0].xi - cs[1].xi if len(cs) > 1 else cs[0].xi)

    def f_x(cs):
        return m_calibration * (cs[0].xi_im - cs[1].xi_im if len(cs) > 1 else cs[0].xi_im)

    cov = treecorr.estimate_multi_cov(corrs, "jackknife", func=f_t, cross_patch_weight="match")
    out = {
        "r": ng.meanr,
        "gamma_t": f_t(corrs),
        "gamma_x": f_x(corrs),
        "cov": cov,
        "sigma": np.sqrt(np.diag(cov)),
        "npatch": npatch,
    }
    if include_cross_covariance:
        out["cov_x"] = treecorr.estimate_multi_cov(
            corrs, "jackknife", func=f_x, cross_patch_weight="match"
        )
        out["gamma_lens_x"] = m_calibration * ng.xi_im
        out["cov_lens_x"] = treecorr.estimate_multi_cov(
            [ng], "jackknife",
            func=lambda cs: m_calibration * cs[0].xi_im,
            cross_patch_weight="match",
        )
    out["cov_lens"] = m_calibration ** 2 * ng.estimate_cov("jackknife", cross_patch_weight="match")
    if rand_ra is not None:
        out["cov_rand"] = m_calibration ** 2 * rg.estimate_cov("jackknife", cross_patch_weight="match")
    return out
