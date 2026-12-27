import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import healpy as hp
import numpy as np
import pandas as pd
import treecorr

from ggl_measurement import calculate_random_subtracted_profile
import jackknife_cov
from random_jackknife import (
    load_or_compute_random_correlations,
    load_or_compute_random_jackknife,
    random_null_test,
)


class RandomJackknifeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        directory = Path(self.directory.name)
        self.mask_path = directory / "mask.npz"
        self.cache_path = directory / "random_jackknife.npz"
        np.savez(
            self.mask_path,
            healpix_index=np.arange(hp.nside2npix(2)),
            metadata_json=json.dumps({"nside": 2, "ordering": "RING"}),
        )
        self.config = {
            "nbins": 2,
            "min_sep": 60.0,
            "max_sep": 6000.0,
            "sep_units": "arcmin",
        }
        rng = np.random.default_rng(42)
        self.randoms = pd.DataFrame({
            "ra": rng.uniform(0, 360, 500),
            "dec": np.degrees(np.arcsin(rng.uniform(-1, 1, 500))),
        })
        self.sources = pd.DataFrame({
            "RAJ2000": rng.uniform(0, 360, 700),
            "DECJ2000": np.degrees(np.arcsin(rng.uniform(-1, 1, 700))),
            "e1": rng.normal(0, 0.3, 700),
            "e2": rng.normal(0, 0.3, 700),
            "weight": rng.uniform(0.5, 1.5, 700),
        })
        self.samples = {
            "BGS": {
                "allowed": {"BGS bin": [1]},
                "randoms": {"BGS bin": self.randoms},
                "ra_column": "ra",
                "dec_column": "dec",
            }
        }
        treecorr.set_omp_threads(1)

    def _compute(self):
        return load_or_compute_random_jackknife(
            self.samples,
            {1: self.sources},
            self.config,
            mask_path=self.mask_path,
            cache_path=self.cache_path,
            npatch=10,
        )[("BGS bin", 1)]

    def test_real_treecorr_result_is_reused_and_data_changes_invalidate_cache(self):
        with patch.object(
            jackknife_cov,
            "jackknife_covariance",
            wraps=jackknife_cov.jackknife_covariance,
        ) as calculate:
            first = self._compute()
            cached = self._compute()
            self.assertEqual(calculate.call_count, 1)
            self.assertTrue(self.cache_path.is_file())
            self.assertEqual(first["npatch"], 10)
            for name in ("r", "gamma_t", "gamma_x", "cov", "cov_x"):
                np.testing.assert_array_equal(first[name], cached[name])
            self.assertFalse(np.allclose(first["cov"], first["cov_x"], rtol=1e-8, atol=1e-20))

            self.sources.loc[0, "e1"] += 0.1
            updated = self._compute()
            self.assertEqual(calculate.call_count, 2)
            self.assertFalse(np.array_equal(first["gamma_t"], updated["gamma_t"]))
            load_or_compute_random_jackknife(
                self.samples,
                {1: self.sources},
                self.config,
                mask_path=self.mask_path,
                cache_path=self.cache_path,
                npatch=8,
            )
            self.assertEqual(calculate.call_count, 3)

    def test_raw_random_correlation_is_cached_separately_and_preserves_ggl(self):
        random_cat = treecorr.Catalog(
            ra=self.randoms["ra"].to_numpy(),
            dec=self.randoms["dec"].to_numpy(),
            ra_units="deg",
            dec_units="deg",
        )

        def make_source():
            return treecorr.Catalog(
                ra=self.sources["RAJ2000"].to_numpy(),
                dec=self.sources["DECJ2000"].to_numpy(),
                ra_units="deg",
                dec_units="deg",
                g1=self.sources["e1"].to_numpy(),
                g2=self.sources["e2"].to_numpy(),
                w=self.sources["weight"].to_numpy(),
            )

        samples = {
            "BGS": {"allowed": {"BGS bin": [1]}, "randoms": {"BGS bin": random_cat}}
        }
        source_cat = make_source()
        original_process = treecorr.NGCorrelation.process
        process_calls = []

        def record_process(correlation, *args, **kwargs):
            process_calls.append(1)
            return original_process(correlation, *args, **kwargs)

        with patch.object(treecorr.NGCorrelation, "process", new=record_process):
            original = load_or_compute_random_correlations(
                samples, {1: source_cat}, self.config, cache_path=self.cache_path
            )[("BGS bin", 1)]
            cached = load_or_compute_random_correlations(
                samples, {1: source_cat}, self.config, cache_path=self.cache_path
            )[("BGS bin", 1)]
            self.assertEqual(len(process_calls), 1)
            for name in ("xi", "xi_im", "varxi", "meanr", "weight", "npairs"):
                np.testing.assert_allclose(
                    getattr(original, name), getattr(cached, name), rtol=1e-14, atol=0
                )

            old_result = calculate_random_subtracted_profile(
                random_cat, random_cat, source_cat, self.config, 1.1
            )
            cached_result = calculate_random_subtracted_profile(
                random_cat, random_cat, source_cat, self.config, 1.1,
                random_correlation=cached,
            )
            for old, new in zip(old_result[:4], cached_result[:4]):
                np.testing.assert_allclose(old, new, rtol=1e-14, atol=1e-16)
            self.assertEqual(len(process_calls), 4)

            self.sources.loc[0, "e1"] += 0.1
            load_or_compute_random_correlations(
                samples, {1: make_source()}, self.config, cache_path=self.cache_path
            )
            self.assertEqual(len(process_calls), 5)

        self._compute()
        with np.load(self.cache_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            self.assertEqual(len(metadata["entries"]), 1)
            self.assertEqual(len(metadata["correlations"]), 1)
        with patch.object(treecorr.NGCorrelation, "process", side_effect=AssertionError):
            load_or_compute_random_correlations(
                samples, {1: make_source()}, self.config, cache_path=self.cache_path
            )

    def test_null_test_uses_full_separate_covariances_and_selected_bins(self):
        result = {
            "r": np.array([10.0, 50.0, 150.0]),
            "gamma_t": np.array([1.0, 2.0, 1e6]),
            "gamma_x": np.array([2.0, 1.0, 1e6]),
            "cov": np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "cov_x": np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]]),
            "npatch": 20,
        }
        test = random_null_test(result, theta_max=100)
        factor = (20 - 2 - 2) / 19
        expected_t = factor * np.array([1.0, 2.0]) @ np.linalg.solve(
            result["cov"][:2, :2], np.array([1.0, 2.0])
        )
        self.assertAlmostEqual(test["chi2_t"], expected_t)
        self.assertAlmostEqual(test["chi2_x"], factor * 4.25)
        self.assertEqual(test["dof"], 2)
        np.testing.assert_array_equal(test["selected"], [True, True, False])

    def test_invalid_covariance_and_insufficient_patches_are_explicit(self):
        result = {
            "r": np.array([10.0, 20.0]),
            "gamma_t": np.ones(2),
            "gamma_x": np.ones(2),
            "cov": np.ones((2, 2)),
            "cov_x": np.eye(2),
            "npatch": 20,
        }
        with self.assertRaisesRegex(ValueError, "nicht positiv definit"):
            random_null_test(result)
        result["npatch"] = 4
        with self.assertRaisesRegex(ValueError, "Zu wenige Jackknife-Patches"):
            random_null_test(result)

    def test_corrupt_cache_fails_instead_of_silently_recomputing(self):
        self.cache_path.write_bytes(b"not an npz")
        with self.assertRaises(ValueError):
            self._compute()


if __name__ == "__main__":
    unittest.main()
