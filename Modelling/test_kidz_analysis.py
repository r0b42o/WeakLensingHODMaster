import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy import constants, units as u
from astropy.io import fits

import g2l_nn as g
import kidz_analysis as k


def calibration():
    return {
        "TOMOBIN": np.repeat(np.arange(1, 7), 3),
        "z_spec": np.tile([0.2, 0.5, 2.5], 6),
        "final_weight": np.tile([1.0, 2.0, 1.0], 6),
    }


class KiDZTests(unittest.TestCase):
    def test_histogram_weights_tails_and_normalization(self):
        zs = np.linspace(0, 3, 3001)
        sources, info = k.calibrated_nz(calibration(), zs)
        self.assertAlmostEqual(np.trapezoid(sources[1], zs), 1)
        self.assertAlmostEqual(info[1]["fraction_above_2"], 0.25)
        self.assertAlmostEqual(info[1]["n_eff"], 16 / 6)
        self.assertAlmostEqual(np.trapezoid(sources[1][zs > 2], zs[zs > 2]), 0.25)
        with self.assertRaisesRegex(ValueError, "Gitterende"):
            k.calibrated_nz(calibration(), np.linspace(0, 2, 2001))

    def test_invalid_weights_are_not_silently_discarded(self):
        data = calibration()
        data["final_weight"][0] = -1
        with self.assertRaisesRegex(ValueError, "Ungültige"):
            k.calibrated_nz(data, np.linspace(0, 3, 3001))
        with self.assertRaisesRegex(ValueError, "positiv"):
            k.source_distributions(calibration(), dz=0)

    def test_sigma_critical_matches_physical_formula_and_foreground_is_zero(self):
        zs = np.linspace(0, 3, 3001)
        source = np.exp(-0.5 * ((zs - 1.0) / 0.05) ** 2)
        source /= np.trapezoid(source, zs)
        cosmo = g.ccl.Cosmology(Omega_c=0.2645, Omega_b=0.0493, h=0.6736,
                                sigma8=0.8111, n_s=0.9649)
        lens = 0.4
        actual, _ = k.efficiency_grid(zs, source, [lens], cosmo)
        chi = g.ccl.comoving_radial_distance(cosmo, 1 / (1 + zs))
        chi_l = g.ccl.comoving_radial_distance(cosmo, 1 / (1 + lens))
        ds = chi / (1 + zs) * u.Mpc
        dls = np.maximum(chi - chi_l, 0) / (1 + zs) * u.Mpc
        geometry = np.divide(dls.value, ds.value, out=np.zeros_like(zs), where=ds.value > 0)
        expected = (4 * np.pi * constants.G / constants.c**2
                    * (chi_l / (1 + lens) * u.Mpc)).to(u.pc**2 / u.M_sun).value
        self.assertAlmostEqual(actual[0], expected * np.trapezoid(source * geometry, zs))
        behind_lens = np.where(zs < 0.2, 1.0, 0.0)
        behind_lens /= np.trapezoid(behind_lens, zs)
        actual, _ = k.efficiency_grid(zs, behind_lens, [lens], cosmo)
        self.assertEqual(actual[0], 0)

    def test_foreground_fraction_uses_individual_redshifts_and_lens_distribution(self):
        zs = np.array([0, 0.25, 0.5, 0.75, 1.0])
        nl = np.array([0, 0, 1, 0, 0])
        data = calibration()
        data["z_spec"] = np.tile([0.2, 0.5, 0.6], 6)
        fraction = k.lens_averaged_calibration_foreground(zs, {"lens": nl}, data)
        self.assertAlmostEqual(fraction["lens", 1], 0.75)

    def test_source_scan_counts_all_rows_and_samples_global_stride(self):
        fields = {
            "RAJ2000": list(range(9)), "DECJ2000": [0., 0., -16., 0., 0., 0., 0., 0., 0.],
            "TOMOBIN": [1, 1, 1, 2, 2, 3, 4, 5, 6],
            "Z_B": [0.3, 2.5, 0.4, 0.8, 0.9, 1., 1.1, 1.2, 1.3],
            "weight": [1., 3., 1., 1., 1., 1., 1., 1., 1.],
        }
        fields.update({name: [20.] * 9 for name in k.FEATURES if name != "Z_B"})
        cols = [fits.Column(name=name, format="D", array=values)
                for name, values in fields.items()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sources.fits.gz"
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)
            footprint = SimpleNamespace(pixels=None, nside=1, nest=False)
            def membership(ra, dec, pixels, nside, nest):
                return ra, ra != 4
            with patch.object(k, "load_kids_footprint", return_value=footprint), \
                    patch.object(k, "_pixels_in_footprint", side_effect=membership):
                result = k.read_source_coverage(path, stride=2, chunk_size=3)
        np.testing.assert_array_equal(result["counts"], [2, 1, 1, 1, 1, 1])
        np.testing.assert_allclose(result["sample"]["Z_B"], [0.3, 1.1, 1.3])
        self.assertAlmostEqual(result["photo_weight_outside_0_2"][0], 0.75)


if __name__ == "__main__":
    unittest.main()
