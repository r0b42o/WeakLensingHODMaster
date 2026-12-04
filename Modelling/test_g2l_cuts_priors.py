import unittest

import numpy as np

import g2l_nn as g


class CutsAndPriorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuts = g.load_theta_cuts()
        cls.full = g.GGLData()

    def test_points_respect_cuts_for_every_combination(self):
        for combo, theta in zip(self.full.combos, self.full.theta):
            lo, hi = self.cuts[combo]
            self.assertTrue(np.all(theta >= lo * (1 - 1e-9)) and np.all(theta <= hi * (1 + 1e-9)))
            self.assertAlmostEqual(theta[0], lo, delta=1e-9 * lo)

    def test_cut_points_removed_from_data_and_covariance(self):
        uncut = g.GGLData(cuts_file=None)
        self.assertLess(self.full.n, uncut.n)
        self.assertEqual(self.full.cov.shape, (self.full.n, self.full.n))
        i = self.full.combos.index(("LRG_0.6-0.8", 4))
        j = uncut.combos.index(("LRG_0.6-0.8", 4))
        kept = np.isin(uncut.theta[j], self.full.theta[i])
        np.testing.assert_array_equal(uncut.gt[j][kept], self.full.gt[i])
        # Kovarianz-Block ist der passende Ausschnitt der ungeschnittenen Kovarianz
        sl_u, sl_f = uncut.slices[j], self.full.slices[i]
        sub = uncut.cov[sl_u, sl_u][np.ix_(kept, kept)]
        np.testing.assert_allclose(self.full.cov[sl_f, sl_f], sub, rtol=1e-10)

    def test_single_lens_data_is_block_of_full_data(self):
        lens = "LRG_0.4-0.6"
        one = g.GGLData(lens=lens)
        idx = np.concatenate([np.arange(s.start, s.stop) for c, s in zip(self.full.combos, self.full.slices)
                              if c[0] == lens])
        self.assertTrue(all(c[0] == lens for c in one.combos))
        np.testing.assert_array_equal(one.d, self.full.d[idx])
        np.testing.assert_allclose(one.cov, self.full.cov[np.ix_(idx, idx)], rtol=1e-10)

    def test_missing_cut_entry_raises(self):
        import json, tempfile, os
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cuts.json")
            with open(path, "w") as f:
                json.dump({"combinations": [{"lens": "BGS 0.1-0.2", "source_bin": 2,
                                             "theta_min_arcmin": 0.1, "theta_max_arcmin": 150.0}]}, f)
            with self.assertRaisesRegex(KeyError, "Keine Winkelgrenzen"):
                g.GGLData(cuts_file=path)

    def test_unusable_combination_is_dropped(self):
        import json, tempfile, os
        entries = [{"lens": l.replace("_", " "), "source_bin": s, "theta_min_arcmin": lo,
                    "theta_max_arcmin": hi} for (l, s), (lo, hi) in self.cuts.items()]
        entries[0]["theta_min_arcmin"] = None
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cuts.json")
            with open(path, "w") as f:
                json.dump({"combinations": entries}, f)
            data = g.GGLData(cuts_file=path)
        self.assertEqual(len(data.combos), len(self.full.combos) - 1)

    def test_prior_is_gaussian_for_four_parameters_and_flat_for_sigma8(self):
        space = g.ParamSpace(["LRG_0.6-0.8"])
        theta = space.fiducial()
        self.assertAlmostEqual(space.lnprior(theta), 0.0, places=12)
        for name, (mu, sig) in g.PRIOR_GAUSS.items():
            j = g.COSMO_NAMES.index(name)
            shifted = theta.copy()
            shifted[j] = mu + 2 * sig
            self.assertAlmostEqual(space.lnprior(shifted), -2.0, places=10)
        s8 = g.COSMO_NAMES.index("sigma_8")
        for value in (0.5, 1.1):
            shifted = theta.copy()
            shifted[s8] = value
            self.assertEqual(space.lnprior(shifted), 0.0)
        outside = theta.copy()
        outside[s8] = 1.3
        self.assertEqual(space.lnprior(outside), -np.inf)
        outside = theta.copy()
        outside[g.COSMO_NAMES.index("Om_b")] = 0.08
        self.assertEqual(space.lnprior(outside), -np.inf)

    def test_posterior_includes_prior_term(self):
        data, theory, space, post = g.build(lens="LRG_0.6-0.8")
        theta = space.fiducial()
        shifted = theta.copy()
        shifted[g.COSMO_NAMES.index("h")] += 0.0054
        expected = post.lnlike(shifted) + space.lnprior(shifted)
        self.assertAlmostEqual(post(shifted), expected, places=8)
        self.assertEqual(space.ndim, 10)


if __name__ == "__main__":
    unittest.main()
