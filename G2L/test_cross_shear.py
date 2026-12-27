import json
import tempfile
import unittest
from pathlib import Path

import healpy as hp
import numpy as np
import treecorr

import jackknife_cov
from ggl_measurement import cross_shear_null_test


class CrossShearTest(unittest.TestCase):
    def test_full_covariance_and_angular_cut(self):
        radius = np.array([10.0, 20.0, 150.0])
        signal = np.array([1.0, 2.0, 100.0])
        covariance = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
        result = cross_shear_null_test(radius, signal, covariance, npatch=20)
        factor = (20 - 2 - 2) / 19
        expected = factor * signal[:2] @ np.linalg.solve(covariance[:2, :2], signal[:2])
        self.assertAlmostEqual(result["chi2"], expected)
        self.assertEqual(result["dof"], 2)
        np.testing.assert_array_equal(result["selected"], [True, True, False])

    def test_singular_covariance_and_insufficient_patches_fail(self):
        with self.assertRaisesRegex(ValueError, "nicht positiv definit"):
            cross_shear_null_test([1, 2], [1, 2], np.ones((2, 2)), npatch=20)
        with self.assertRaisesRegex(ValueError, "Zu wenige Jackknife-Patches"):
            cross_shear_null_test([1, 2], [1, 2], np.eye(2), npatch=4)

    def test_lens_cross_covariance_is_distinct_from_subtracted_estimator(self):
        rng = np.random.default_rng(202)
        lens_ra = rng.uniform(0, 360, 500)
        lens_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
        rand_ra = rng.uniform(0, 360, 500)
        rand_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
        src_ra = rng.uniform(0, 360, 700)
        src_dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 700)))
        g1 = rng.normal(0, 0.3, 700)
        g2 = rng.normal(0, 0.3, 700)
        config = {"nbins": 2, "min_sep": 60.0, "max_sep": 6000.0, "sep_units": "arcmin"}
        treecorr.set_omp_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            mask = Path(directory) / "mask.npz"
            np.savez(
                mask,
                healpix_index=np.arange(hp.nside2npix(2)),
                metadata_json=json.dumps({"nside": 2, "ordering": "RING"}),
            )
            args = (lens_ra, lens_dec, src_ra, src_dec, g1, g2, config)
            both = jackknife_cov.jackknife_covariance(
                *args, rand_ra=rand_ra, rand_dec=rand_dec, m_calibration=1.5,
                mask_path=mask, npatch=10, include_cross_covariance=True,
            )
            lens = jackknife_cov.jackknife_covariance(
                *args, m_calibration=1.5, mask_path=mask, npatch=10,
                include_cross_covariance=True,
            )
        self.assertEqual((both["npatch"], lens["npatch"]), (10, 10))
        np.testing.assert_allclose(both["gamma_lens_x"], lens["gamma_x"])
        np.testing.assert_allclose(both["cov_lens_x"], lens["cov_x"])
        self.assertFalse(np.allclose(both["gamma_lens_x"], both["gamma_x"]))


if __name__ == "__main__":
    unittest.main()
