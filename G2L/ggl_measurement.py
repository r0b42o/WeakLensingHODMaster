"""TreeCorr galaxy-galaxy lensing calculations."""

import numpy as np


def _treecorr():
    import treecorr

    return treecorr


def random_signal_error_rms(random_signal, lens_error, selection=None):
    """Return RMS(random signal / lens error) and number of selected bins."""
    random_signal = np.asarray(random_signal, dtype=float)
    lens_error = np.asarray(lens_error, dtype=float)
    if random_signal.ndim != 1 or lens_error.shape != random_signal.shape:
        raise ValueError("Random-Signal und Lens-Fehler müssen gleich große 1D-Arrays sein.")
    if selection is None:
        selection = np.ones(random_signal.shape, dtype=bool)
    else:
        selection = np.asarray(selection, dtype=bool)
        if selection.shape != random_signal.shape:
            raise ValueError("Die Auswahl muss dieselbe Form wie das Random-Signal haben.")
    if not np.any(selection):
        raise ValueError("Keine Winkelbins für den Random/Lens-Fehler-Vergleich ausgewählt.")
    signal = random_signal[selection]
    error = lens_error[selection]
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(error)) or np.any(error <= 0):
        raise ValueError("Random-Signal oder Lens-Fehler enthält ungültige Werte.")
    return float(np.sqrt(np.mean((signal / error) ** 2))), int(np.count_nonzero(selection))


def cross_shear_null_test(radius, signal, covariance, npatch, theta_max=100.0):
    """Approximate cross-shear null test using the full Jackknife covariance."""
    from scipy import stats

    radius = np.asarray(radius, dtype=float)
    signal = np.asarray(signal, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if radius.ndim != 1 or signal.shape != radius.shape or covariance.shape != (len(radius), len(radius)):
        raise ValueError("Kreuzschub, Winkel und Kovarianz haben unpassende Dimensionen.")
    if not np.isfinite(theta_max) or theta_max <= 0:
        raise ValueError("theta_max muss endlich und positiv sein.")
    if not np.all(np.isfinite(radius)):
        raise ValueError("Kreuzschub-Winkel enthalten ungültige Werte.")
    selected = (radius > 0) & (radius <= theta_max)
    dof = int(np.count_nonzero(selected))
    if dof == 0:
        raise ValueError("Keine Winkelbins für den Kreuzschub-Nulltest ausgewählt.")
    if npatch <= dof + 2:
        raise ValueError("Zu wenige Jackknife-Patches für die Hartlap-Näherung.")
    vector = signal[selected]
    block = covariance[np.ix_(selected, selected)]
    if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(block)):
        raise ValueError("Kreuzschub-Signal oder Kovarianz enthält ungültige Werte.")
    if not np.allclose(block, block.T, rtol=1e-10, atol=1e-20):
        raise ValueError("Kreuzschub-Kovarianz ist nicht symmetrisch.")
    try:
        factor = np.linalg.cholesky(block)
    except np.linalg.LinAlgError as error:
        raise ValueError("Kreuzschub-Kovarianz ist nicht positiv definit.") from error
    whitened = np.linalg.solve(factor, vector)
    hartlap = (npatch - dof - 2) / (npatch - 1)
    chi2 = float(hartlap * (whitened @ whitened))
    return {
        "selected": selected,
        "npatch": int(npatch),
        "dof": dof,
        "hartlap": hartlap,
        "chi2": chi2,
        "p": float(stats.chi2.sf(chi2, dof)),
    }


def calculate_lens_only_profile(lens_cat, source_cat, config):
    """Calculate the uncorrected tangential and cross-shear profile."""
    ng = _treecorr().NGCorrelation(config)
    ng.process(lens_cat, source_cat)

    return (
        ng.meanr,
        ng.xi,
        ng.xi_im,
        np.sqrt(ng.varxi),
        ng,
    )


def calculate_random_subtracted_profile(
    lens_cat,
    random_cat,
    source_cat,
    config,
    m_calibration,
    random_correlation=None,
):
    """Calculate random-subtracted shear and apply the source-bin calibration."""
    treecorr = _treecorr()
    ng = treecorr.NGCorrelation(config)
    ng.process(lens_cat, source_cat)

    if random_correlation is None:
        rg = treecorr.NGCorrelation(config)
        rg.process(random_cat, source_cat)
    else:
        rg = random_correlation

    return (
        ng.meanr,
        m_calibration * (ng.xi - rg.xi),
        m_calibration * (ng.xi_im - rg.xi_im),
        m_calibration * np.sqrt(ng.varxi + rg.varxi),
        ng,
        rg,
    )


def run_lens_only_ggl(label, lens_cats, source_cats, allowed_combinations, config):
    results = {}
    print("\n")
    print("=" * 75)
    print(f"Berechne {label} × KiDS tomographisches GGL")
    print("=" * 75)

    for lens_name, lens_cat in lens_cats.items():
        print(f"\n{lens_name}")
        for source_bin in allowed_combinations[lens_name]:
            print(f"    {lens_name} × KiDS TOMOBIN {source_bin}")
            results[(lens_name, source_bin)] = calculate_lens_only_profile(
                lens_cat,
                source_cats[source_bin],
                config,
            )
    return results


def run_ggl(
    label,
    lens_cats,
    random_cats,
    source_cats,
    allowed_combinations,
    m_gold_by_source,
    m_calibration_by_source,
    config,
    random_correlations=None,
):
    results = {}
    print("\n")
    print("=" * 75)
    print(f"Berechne {label} × KiDS tomographisches GGL (Randoms subtrahiert)")
    print("=" * 75)

    for lens_name, lens_cat in lens_cats.items():
        print(f"\n{lens_name}")
        for source_bin in allowed_combinations[lens_name]:
            m_gold = m_gold_by_source[source_bin]
            m_calibration = m_calibration_by_source[source_bin]
            print(
                f"    {lens_name} × KiDS TOMOBIN {source_bin}: "
                f"m_gold={m_gold:+.4f}, M_KiDS={m_calibration:.5f}"
            )
            results[(lens_name, source_bin)] = calculate_random_subtracted_profile(
                lens_cat,
                random_cats[lens_name],
                source_cats[source_bin],
                config,
                m_calibration,
                random_correlation=(
                    None if random_correlations is None
                    else random_correlations[(lens_name, source_bin)]
                ),
            )

    return results
