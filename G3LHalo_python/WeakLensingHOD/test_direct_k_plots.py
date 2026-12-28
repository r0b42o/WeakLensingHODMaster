import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import direct_k_plots as plots


class DirectKPlotTests(unittest.TestCase):
    def test_binned_statistics_include_both_edges_and_empty_bins(self):
        k = np.array([1.0, 2.0, 4.0, 8.0])
        values = np.array([1.0, 3.0, 5.0, 7.0])
        stats, counts = plots.binned_summary(k, values, [1.0, 2.0, 4.0, 8.0])
        np.testing.assert_array_equal(counts, [1, 1, 2])
        np.testing.assert_allclose(stats, [[1.0, 0.0], [3.0, 0.0], [6.0, 1.0]])
        percentiles, counts = plots.binned_summary(
            k, values, [1.0, 1.5, 1.8, 8.0], percentiles=[50, 100]
        )
        self.assertEqual(counts[1], 0)
        self.assertTrue(np.isnan(percentiles[1]).all())
        np.testing.assert_allclose(percentiles[2], [5.0, 7.0])
        with self.assertRaisesRegex(ValueError, "outside"):
            plots.binned_summary([0.9], [1.0], [1.0, 8.0])

    def test_group_error_sums_and_group_first_indices(self):
        groups, first, errors = plots.group_errors([8, 4, 8, 4], [.2, .5, .3, 1.0])
        np.testing.assert_array_equal(groups, [4, 8])
        np.testing.assert_array_equal(first, [1, 0])
        np.testing.assert_allclose(errors, [1.5, .5])

    def test_corner_density_uses_one_shared_count_scale(self):
        rng = np.random.default_rng(42)
        data = rng.random((100, 11))
        fig = plots.density_corner(data)
        try:
            meshes = [mesh for ax in fig.axes[:121] for mesh in ax.collections]
            self.assertEqual(len(meshes), 55)
            self.assertEqual(len({id(mesh.norm) for mesh in meshes}), 1)
            self.assertEqual(fig.axes[-1].get_ylabel(), "Anzahl Gruppen pro 2D-Bin")
            for mesh in meshes:
                self.assertAlmostEqual(np.sum(mesh.get_array()), len(data))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
