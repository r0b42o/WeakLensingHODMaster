"""Prepare n(z) inputs and configuration files for OneCovariance."""

import configparser
import os

import numpy as np

from footprint import iter_rows_in_pixel_set


def _format_values(values):
    return ", ".join(f"{value:.8g}" for value in values)


def prepare_onecovariance(
    *,
    bgs_tomo_dfs,
    allowed_bgs_combinations,
    lrg_tomo_dfs,
    allowed_lrg_combinations,
    kids_tomo_dfs,
    source_z_column,
    source_ra_column,
    source_dec_column,
    source_weight_column,
    source_e1_column,
    source_e2_column,
    random_union_pixels,
    footprint_nside,
    footprint_nest,
    random_union_area_deg2,
    bgs_z_column,
    lrg_z_column,
    bgs_area_deg2,
    lrg_area_deg2,
    onecov_dir,
    template_ini,
    config,
):
    onecov_dir = os.fspath(onecov_dir)
    nz_lens_dir = os.path.join(onecov_dir, "nz_lens")
    nz_src_dir = os.path.join(onecov_dir, "nz_source")
    out_dir = os.path.join(onecov_dir, "output")
    for directory in (nz_lens_dir, nz_src_dir, out_dir):
        os.makedirs(directory, exist_ok=True)

    onecov_lens_bins = []
    for sample, tomo_dfs, allowed in (
        ("BGS", bgs_tomo_dfs, allowed_bgs_combinations),
        ("LRG", lrg_tomo_dfs, allowed_lrg_combinations),
    ):
        for lens_name, source_bins in allowed.items():
            if source_bins:
                onecov_lens_bins.append((sample, lens_name, tomo_dfs[lens_name]))

    onecov_source_bins = sorted(kids_tomo_dfs)
    area_deg2 = random_union_area_deg2
    area_arcmin2 = area_deg2 * 3600.0
    print(f"OneCovariance-Flaeche (BGS∪LRG Randoms): {area_deg2:.3f} deg^2")

    z_edges_src = np.arange(0.0, 2.05, 0.05)
    z_mid_src = 0.5 * (z_edges_src[1:] + z_edges_src[:-1])
    n_eff_src = []
    sigma_e_src = []

    for source_bin in onecov_source_bins:
        df_source = kids_tomo_dfs[source_bin]
        nz = np.zeros(len(z_edges_src) - 1, dtype=np.float64)
        sum_w = 0.0
        sum_w2 = 0.0
        e2_numerator = 0.0
        n_source_rows_in_overlap = 0

        for row_indices in iter_rows_in_pixel_set(
            df_source,
            source_ra_column,
            source_dec_column,
            random_union_pixels,
            footprint_nside,
            footprint_nest,
        ):
            z = np.asarray(df_source[source_z_column].iloc[row_indices], dtype=np.float64)
            weight = np.asarray(
                df_source[source_weight_column].iloc[row_indices], dtype=np.float64
            )
            e1 = np.asarray(df_source[source_e1_column].iloc[row_indices], dtype=np.float64)
            e2 = np.asarray(df_source[source_e2_column].iloc[row_indices], dtype=np.float64)

            nz_chunk, _ = np.histogram(z, bins=z_edges_src, weights=weight)
            nz += nz_chunk
            sum_w += float(weight.sum())
            sum_w2 += float((weight**2).sum())
            e2_numerator += float(
                0.5 * ((weight**2) * (e1**2 + e2**2)).sum()
            )
            n_source_rows_in_overlap += len(row_indices)

        nz_norm = np.sum(
            0.5 * (nz[1:] + nz[:-1]) * np.diff(z_mid_src)
        )
        if nz_norm <= 0 or sum_w2 <= 0:
            raise ValueError(
                "Keine gültigen KiDS-Quellen in der DESI-Random-Union "
                f"für Tomobin {source_bin}."
            )

        nz = nz / nz_norm
        np.savetxt(
            os.path.join(nz_src_dir, f"source_bin{source_bin}_nz.ascii"),
            np.column_stack([z_mid_src, nz]),
        )
        n_eff_src.append(sum_w**2 / sum_w2 / area_arcmin2)
        sigma_e_src.append(float(np.sqrt(e2_numerator / sum_w2)))
        print(
            f"KiDS-Quellen in BGS∪LRG-Randommaske, Bin {source_bin}: "
            f"{n_source_rows_in_overlap:,}"
        )

    z_edges_lens = np.arange(0.0, 0.9, 0.01)
    z_mid_lens = 0.5 * (z_edges_lens[1:] + z_edges_lens[:-1])
    lens_z_columns = {"BGS": bgs_z_column, "LRG": lrg_z_column}
    area_by_sample_deg2 = {"BGS": bgs_area_deg2, "LRG": lrg_area_deg2}
    n_eff_lens = []

    for index, (sample, _, df_lens) in enumerate(onecov_lens_bins, start=1):
        z = df_lens[lens_z_columns[sample]].to_numpy(dtype=np.float64)
        nz, _ = np.histogram(z, bins=z_edges_lens)
        nz = nz / np.sum(0.5 * (nz[1:] + nz[:-1]) * np.diff(z_mid_lens))
        np.savetxt(
            os.path.join(nz_lens_dir, f"lens_bin{index}_nz.ascii"),
            np.column_stack([z_mid_lens, nz]),
        )
        n_eff_lens.append(
            len(df_lens) / (area_by_sample_deg2[sample] * 3600.0)
        )

    cp = configparser.ConfigParser(
        interpolation=None,
        inline_comment_prefixes=None,
    )
    cp.optionxform = str
    if not cp.read(template_ini):
        raise FileNotFoundError(f"OneCovariance-Vorlage fehlt: {template_ini}")

    n_src = len(onecov_source_bins)
    n_lens = len(onecov_lens_bins)
    cp["covariance terms"]["gauss"] = "True"
    cp["covariance terms"]["ssc"] = "True"
    cp["covariance terms"]["nongauss"] = "False"
    cp["observables"]["cosmic_shear"] = "False"
    cp["observables"]["clustering"] = "False"
    cp["observables"]["ggl"] = "True"
    cp["observables"]["est_ggl"] = "gamma_t"
    cp["output settings"]["directory"] = out_dir
    cp["covTHETAspace settings"]["theta_min"] = str(config["min_sep"])
    cp["covTHETAspace settings"]["theta_max"] = str(config["max_sep"])
    cp["covTHETAspace settings"]["theta_bins"] = str(config["nbins"])
    cp["covTHETAspace settings"]["theta_type"] = "log"
    cp["covELLspace settings"]["mult_shear_bias"] = _format_values([0.0] * n_src)
    cp["survey specs"]["survey_area_ggl_in_deg2"] = f"{area_deg2:.6g}"
    cp["survey specs"]["survey_area_lensing_in_deg2"] = f"{area_deg2:.6g}"
    cp["survey specs"]["survey_area_clust_in_deg2"] = f"{area_deg2:.6g}"
    cp["survey specs"]["ellipticity_dispersion"] = _format_values(sigma_e_src)
    cp["survey specs"]["n_eff_lensing"] = _format_values(n_eff_src)
    cp["survey specs"]["n_eff_clust"] = _format_values(n_eff_lens)
    cp["redshift"]["zlens_directory"] = nz_src_dir + "/"
    cp["redshift"]["zlens_file"] = ", ".join(
        f"source_bin{source_bin}_nz.ascii"
        for source_bin in onecov_source_bins
    )
    cp["redshift"]["zclust_directory"] = nz_lens_dir + "/"
    cp["redshift"]["zclust_file"] = ", ".join(
        f"lens_bin{index}_nz.ascii" for index in range(1, n_lens + 1)
    )
    cp["redshift"]["value_loc_in_lensbin"] = "mid"

    onecov_ini = os.path.join(onecov_dir, "config_g2l.ini")
    with open(onecov_ini, "w", encoding="utf-8") as file:
        cp.write(file)

    print(f"INI: {onecov_ini}")
    print(
        f"Lens-Bins ({n_lens}):",
        [f"{sample} {name}" for sample, name, _ in onecov_lens_bins],
    )
    print("n_eff_lens [arcmin^-2]:", _format_values(n_eff_lens))
    print("n_eff_src  [arcmin^-2]:", _format_values(n_eff_src))
    print("sigma_e   :", _format_values(sigma_e_src))

    return {
        "nz_lens_dir": nz_lens_dir,
        "nz_src_dir": nz_src_dir,
        "out_dir": out_dir,
        "onecov_lens_bins": onecov_lens_bins,
        "onecov_source_bins": onecov_source_bins,
        "area_deg2": area_deg2,
        "area_arcmin2": area_arcmin2,
        "n_eff_src": n_eff_src,
        "sigma_e_src": sigma_e_src,
        "n_eff_lens": n_eff_lens,
        "onecov_ini": onecov_ini,
    }
