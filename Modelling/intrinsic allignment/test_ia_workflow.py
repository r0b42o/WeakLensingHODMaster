import tempfile
import unittest
from pathlib import Path

import emcee
import numpy as np

import ia_workflow as ia
import run_ia_fits as runner


class IATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = ia.verify_baseline()
        cls.original, cls.original_theory, cls.space, cls.posterior = ia.corrected.build(
            lens="LRG_0.4-0.6")
        cls.full, cls.full_theory, _ = ia.build("LRG_0.4-0.6", "full")
        cls.cut, cls.cut_theory, _ = ia.build("LRG_0.4-0.6", "cut")

    def test_selection_matches_strict_median_rule(self):
        rows = ia.selections(self.manifest)
        self.assertTrue(all(r["keep"] == (r["source_median"] > r["lens_median"] + 0.2)
                            for r in rows))
        removed = {(r["lens"], r["source"]) for r in rows if not r["keep"]}
        self.assertEqual(removed, {("BGS_0.3-0.4", 2), ("LRG_0.4-0.6", 3),
                                   ("LRG_0.6-0.8", 4)})

    def test_covariance_is_exact_original_submatrix(self):
        np.testing.assert_array_equal(self.full.d, self.original.d)
        np.testing.assert_array_equal(self.full.cov, self.original.cov)
        idx = self.cut.indices
        np.testing.assert_array_equal(self.cut.d, self.original.d[idx])
        np.testing.assert_array_equal(self.cut.cov, self.original.cov[np.ix_(idx, idx)])
        self.assertNotIn(("LRG_0.4-0.6", 3), self.cut.combos)

    def test_zero_ia_reproduces_baseline_and_prior_bounds(self):
        params = ia.baseline_samples("LRG_0.4-0.6")[0][0]
        self.full_theory.corrections.ia_amplitude = 0
        old = self.original_theory.model_vector(params, self.space)
        new = self.full_theory.model_vector(params, self.space)
        np.testing.assert_allclose(new, old, rtol=1e-13, atol=1e-18)
        post = ia.IAPosterior(self.full, self.full_theory, self.space, True)
        self.assertAlmostEqual(post(np.r_[params, 0]), self.posterior(params), places=8)
        self.assertEqual(post(np.r_[params, 2.01]), -np.inf)

    def test_ia_is_additive_and_linear(self):
        params = ia.baseline_samples("LRG_0.4-0.6")[0][0]
        self.full_theory.corrections.ia_amplitude = 0
        base = self.full_theory.model_vector(params, self.space)
        self.full_theory.corrections.ia_amplitude = 0.5
        half = self.full_theory.model_vector(params, self.space)
        self.full_theory.corrections.ia_amplitude = 1
        one = self.full_theory.model_vector(params, self.space)
        self.assertGreater(np.max(np.abs(one - base)), 0)
        np.testing.assert_allclose(one - base, 2 * (half - base), rtol=1e-9, atol=1e-16)

    def test_scale_cut_takes_submatrix_and_excludes_small_scales(self):
        cut, _, _ = ia.build("LRG_0.4-0.6", "full", scale_cut=True)
        self.assertLess(cut.n, self.original.n)
        np.testing.assert_array_equal(cut.cov,
                                      self.original.cov[np.ix_(cut.indices, cut.indices)])

    def test_free_ia_checkpoint_resume(self):
        params = ia.baseline_samples("LRG_0.4-0.6")[0][0]
        rng = np.random.default_rng(42)
        positions = params + rng.normal(size=(24, 10)) * (self.space.hi-self.space.lo) * 1e-4
        positions = np.clip(positions, self.space.lo + 1e-9, self.space.hi - 1e-9)
        positions = np.column_stack((positions, rng.normal(0, .01, 24)))
        posterior = ia.IAPosterior(self.full, self.full_theory, self.space, True)
        sampler = emcee.EnsembleSampler(24, 11, posterior)
        initial = emcee.State(positions, random_state=np.random.RandomState(3).get_state())
        state = sampler.run_mcmc(initial, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.npz"
            runner.save(path, sampler.get_chain(), sampler.get_log_prob(), state,
                        {"lens": "LRG"}, "manifest")
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(str(saved["manifest_hash"]), "manifest")
                random = (str(saved["random_name"]), saved["random_keys"],
                          int(saved["random_pos"]), int(saved["random_has_gauss"]),
                          float(saved["random_cached_gaussian"]))
                restored = emcee.State(saved["chain"][-1], log_prob=saved["lnprob"][-1],
                                       random_state=random)
        direct = sampler.run_mcmc(state, 1)
        resumed = emcee.EnsembleSampler(24, 11, posterior).run_mcmc(restored, 1)
        np.testing.assert_array_equal(direct.coords, resumed.coords)
        np.testing.assert_array_equal(direct.log_prob, resumed.log_prob)


if __name__ == "__main__":
    unittest.main()
