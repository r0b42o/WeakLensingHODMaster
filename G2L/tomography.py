"""Catalog construction and tomographic source/lens selection helpers."""

import numpy as np


def _treecorr():
    import treecorr

    return treecorr


def build_kids_source_catalogs(
    df,
    tomo_bins,
    tomo_column="TOMOBIN",
    ra_column="RAJ2000",
    dec_column="DECJ2000",
    g1_column="e1",
    g2_column="e2",
    weight_column="weight",
):
    treecorr = _treecorr()
    tomo_dfs = {}
    source_cats = {}

    for tomo_bin in tomo_bins:
        tomo_df = df.loc[df[tomo_column] == tomo_bin].copy()
        tomo_dfs[tomo_bin] = tomo_df
        source_cats[tomo_bin] = treecorr.Catalog(
            ra=tomo_df[ra_column].to_numpy(dtype=np.float64),
            dec=tomo_df[dec_column].to_numpy(dtype=np.float64),
            ra_units="deg",
            dec_units="deg",
            g1=tomo_df[g1_column].to_numpy(dtype=np.float64),
            g2=tomo_df[g2_column].to_numpy(dtype=np.float64),
            w=tomo_df[weight_column].to_numpy(dtype=np.float64),
        )

    return tomo_dfs, source_cats


def build_tomo_catalogs(
    df,
    z_column,
    ra_column,
    dec_column,
    z_bins,
):
    treecorr = _treecorr()
    tomo_dfs = {}
    tomo_cats = {}

    for tomo_name, (z_min, z_max) in z_bins.items():
        z = df[z_column]
        mask = np.isfinite(z) & (z >= z_min) & (z < z_max)
        tomo_df = df.loc[mask].copy()
        tomo_dfs[tomo_name] = tomo_df
        tomo_cats[tomo_name] = treecorr.Catalog(
            ra=tomo_df[ra_column].to_numpy(dtype=np.float64),
            dec=tomo_df[dec_column].to_numpy(dtype=np.float64),
            ra_units="deg",
            dec_units="deg",
        )

    return tomo_dfs, tomo_cats


def median_redshift(df, z_column):
    z = df[z_column].to_numpy(dtype=np.float64)
    z = z[np.isfinite(z)]
    return np.median(z) if len(z) > 0 else np.nan


def source_fraction_behind(source_df, z_source_column, z_lens):
    z_source = source_df[z_source_column].to_numpy(dtype=np.float64)
    z_source = z_source[np.isfinite(z_source)]
    if len(z_source) == 0:
        return np.nan
    return np.mean(z_source > z_lens)


def filter_source_bins(
    lens_z_medians,
    source_dfs,
    source_z_medians,
    source_z_column,
):
    allowed_combinations = {}
    behind_fraction = {}

    for lens_name, z_lens_median in lens_z_medians.items():
        allowed_combinations[lens_name] = []
        behind_fraction[lens_name] = {}

        for source_bin in sorted(source_dfs):
            fraction = source_fraction_behind(
                source_dfs[source_bin],
                source_z_column,
                z_lens_median,
            )
            behind_fraction[lens_name][source_bin] = fraction

            if (
                np.isfinite(source_z_medians[source_bin])
                and np.isfinite(z_lens_median)
                and np.isfinite(fraction)
                and fraction == 1.0
            ):
                allowed_combinations[lens_name].append(source_bin)

    return allowed_combinations, behind_fraction
