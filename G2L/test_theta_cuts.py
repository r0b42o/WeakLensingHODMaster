import json
import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from theta_cuts import cut_mask, determine_cut, make_cuts, plot_cut_errorbar, shade_excluded_angles


class ThetaCutsTest(unittest.TestCase):
    def test_inclusive_first_bin_and_later_fluctuations(self):
        theta = np.array([1., 2., 3., 150., 151.])
        boost = np.array([1.1, 0.95, 1.2, 1.05, 1.0])
        minimum = determine_cut(theta, boost)
        self.assertEqual(minimum, 2.)
        cut = {"theta_min_arcmin": minimum, "theta_max_arcmin": 150.}
        np.testing.assert_array_equal(cut_mask(theta, cut), [False, True, True, True, False])

    def test_missing_and_invalid_bins(self):
        self.assertEqual(determine_cut([1, 2, 3], [np.nan, 1.05, 1]), 2)
        self.assertIsNone(determine_cut([1, 151], [np.nan, 1]))
        self.assertFalse(cut_mask([1, 2], {"theta_min_arcmin": None, "theta_max_arcmin": 150}).any())
        with self.assertRaises(ValueError):
            determine_cut([1, 2], [1])

    def test_config_and_plot_preserve_all_points(self):
        theta = np.array([1., 2., 3., 150., 151.])
        results = {("LRG", 4): {"r": theta, "boost": np.array([1.1, 1., 1.2, 1., 1.])}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cuts.json"
            cuts = make_cuts(results, path)
            data = json.loads(path.read_text())
            self.assertEqual(data["combinations"][0], cuts[("LRG", 4)])
            self.assertEqual(cuts[("LRG", 4)]["theta_min_arcmin"], 2.)
            fig, ax = plt.subplots()
            plot_cut_errorbar(ax, theta, np.ones(5), cuts[("LRG", 4)],
                              yerr=np.ones(5), fmt="o", color="tab:blue")
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [2, 3, 150])
            np.testing.assert_array_equal(ax.lines[1].get_xdata(), [1, 151])
            self.assertEqual(ax.lines[1].get_color(), "0.65")
            plt.close(fig)

    def test_no_valid_bin_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            path = Path(directory) / "cuts.json"
            cuts = make_cuts({("BGS", 2): {"r": [1, 2], "boost": [np.nan, 1.2]}}, path)
            self.assertEqual(cuts[("BGS", 2)]["status"], "no_valid_bin")
            self.assertIsNone(json.loads(path.read_text())["combinations"][0]["theta_min_arcmin"])
            self.assertEqual(len(seen), 1)

    def test_shading_clips_outside_bounds_and_keeps_limits(self):
        for minimum, maximum, expected in ((None, 150, [(1, 200)]),
                                           (20, 150, [(1, 20), (150, 200)]),
                                           (250, 300, [(1, 200)]),
                                           (0.1, 0.5, [(1, 200)]),
                                           (0.1, 300, [])):
            with self.subTest(minimum=minimum, maximum=maximum):
                fig, ax = plt.subplots()
                ax.set_xscale("log")
                ax.set_xlim(1, 200)
                shade_excluded_angles(ax, {"theta_min_arcmin": minimum,
                                           "theta_max_arcmin": maximum})
                actual = []
                for patch in ax.patches:
                    vertices = patch.get_path().transformed(patch.get_patch_transform()).vertices
                    actual.append((vertices[:, 0].min(), vertices[:, 0].max()))
                np.testing.assert_allclose(actual, expected)
                np.testing.assert_allclose(ax.get_xlim(), (1, 200))
                plt.close(fig)

    def test_invalid_boost_inside_cut_warns(self):
        results = {("BGS", 2): {"r": [1., 2., 3.], "boost": [1., np.nan, 1.1]}}
        with tempfile.TemporaryDirectory() as directory, warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            cuts = make_cuts(results, Path(directory) / "cuts.json")
            self.assertEqual(cuts[("BGS", 2)]["theta_min_arcmin"], 1.)
            self.assertEqual(len(seen), 1)
            self.assertIn("ungueltiger Boost innerhalb", str(seen[0].message))


if __name__ == "__main__":
    unittest.main()
