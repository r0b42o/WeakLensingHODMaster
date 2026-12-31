import unittest

import numpy as np

import overlap10_workflow as workflow


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = workflow.ia.verify_baseline()
        cls.rows = workflow.selection(cls.base)

    def test_ten_percent_selection_uses_corrected_distributions(self):
        removed = {(lens, row["source"]) for lens, rows in self.rows.items()
                   for row in rows if not row["keep"]}
        self.assertEqual(removed, {("BGS_0.3-0.4", 2), ("LRG_0.4-0.6", 3),
                                   ("LRG_0.6-0.8", 4), ("LRG_0.6-0.8", 5)})
        row = next(r for r in self.rows["LRG_0.6-0.8"] if r["source"] == 6)
        self.assertAlmostEqual(row["foreground_probability"], 0.0705, places=4)

    def test_selected_signal_and_covariance_are_baseline_subsets(self):
        lens = "LRG_0.6-0.8"
        original, original_theory, space, _ = workflow.ia.corrected.build(lens=lens)
        data, theory, _ = workflow.build(lens, self.rows[lens])
        self.assertEqual(data.combos, [(lens, 6)])
        np.testing.assert_array_equal(data.d, original.d[data.indices])
        np.testing.assert_array_equal(data.cov, original.cov[np.ix_(data.indices, data.indices)])
        params = workflow.ia.baseline_samples(lens)[0][0]
        old_model = original_theory.model_vector(params, space)
        new_model = theory.model_vector(params, space)
        np.testing.assert_allclose(new_model, old_model[data.indices], rtol=1e-13, atol=1e-18)
        self.assertEqual(theory.corrections.ia_amplitude, 0)
        posterior = workflow.ia.IAPosterior(data, theory, space, free_ia=False)
        self.assertAlmostEqual(posterior(params),
                               space.lnprior(params) - 0.5 * data.chi2(new_model), places=8)


if __name__ == "__main__":
    unittest.main()
