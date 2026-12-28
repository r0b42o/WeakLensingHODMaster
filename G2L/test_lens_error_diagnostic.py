import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ggl_measurement
import jackknife_cov
import random_jackknife
import theta_cuts
from ggl_measurement import random_signal_error_rms


class RandomLensErrorTest(unittest.TestCase):
    def test_rms_uses_requested_bins_and_each_error_model(self):
        random_signal = np.array([1.0, -4.0, 100.0])
        onecov_error = np.array([1.0, 2.0, 10.0])
        jackknife_error = np.array([2.0, 4.0, 1.0])
        selection = np.array([True, True, False])

        onecov, n_onecov = random_signal_error_rms(random_signal, onecov_error, selection)
        jackknife, n_jackknife = random_signal_error_rms(random_signal, jackknife_error, selection)
        self.assertAlmostEqual(onecov, np.sqrt(2.5))
        self.assertAlmostEqual(jackknife, np.sqrt(0.625))
        self.assertEqual((n_onecov, n_jackknife), (2, 2))

    def test_invalid_errors_and_missing_bins_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "ungültige Werte"):
            random_signal_error_rms([1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "Keine Winkelbins"):
            random_signal_error_rms([1.0], [1.0], [False])
        with self.assertRaisesRegex(ValueError, "gleich große"):
            random_signal_error_rms([1.0, 2.0], [1.0])

    def test_notebook_uses_lens_covariance_and_reuses_jackknife(self):
        notebook = json.loads(
            Path(__file__).with_name("G2LShearProfile.ipynb").read_text()
        )
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        lens_name = "BGS 0.1-0.2"
        prefix = "desi_dr1_lss_v1_5_bgs_any"
        source = pd.DataFrame({
            "RAJ2000": [1.0, 2.0],
            "DECJ2000": [0.0, 1.0],
            "e1": [0.1, 0.2],
            "e2": [-0.1, 0.2],
            "weight": [1.0, 1.0],
        })
        lens = pd.DataFrame({f"{prefix}_dat.ra": [1.0], f"{prefix}_dat.dec": [0.0]})
        randoms = pd.DataFrame({f"{prefix}_ran.ra": [2.0], f"{prefix}_ran.dec": [0.0]})
        radii = np.array([2.0, 20.0, 200.0])
        onecov_sigma = np.array([1.0, 2.0, 5.0])
        lens_correlation = SimpleNamespace(xi=np.array([0.0, 2.0, 2.0]), varxi=np.ones(3))
        random_correlation = SimpleNamespace(xi=np.array([1.0, 4.0, 50.0]), varxi=np.ones(3))
        jk_result = {
            "r": radii,
            "cov_lens": np.diag((2 * np.array([2.0, 4.0, 8.0])) ** 2),
            "cov_rand": np.eye(3),
            "cov": 4 * np.eye(3),
            "gamma_t": np.ones(3),
            "sigma": np.full(3, 2.0),
            "npatch": 100,
        }
        jk_result["cov_lens"][2, 2] = np.nan

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "covariance_list.dat"
            with path.open("w") as file:
                for i, theta1 in enumerate(radii):
                    for j, theta2 in enumerate(radii):
                        covariance = onecov_sigma[i] ** 2 if i == j else 0.0
                        file.write(f"ggl {theta1} {theta2} 0 0 1 1 1 1 {covariance}\n")
            context = {
                "allowed_bgs_combinations": {lens_name: [1]},
                "allowed_lrg_combinations": {},
                "bgs_tomo_dfs": {lens_name: lens},
                "lrg_tomo_dfs": {},
                "bgs_random_tomo_dfs": {lens_name: randoms},
                "lrg_random_tomo_dfs": {},
                "kids_tomo_dfs": {1: source},
                "kids_m_calibration": {1: 2.0},
                "config": {"nbins": 3, "min_sep": 1.0, "max_sep": 1000.0},
                "footprint_path": "unused-by-mock",
                "lens_index": {lens_name: 1},
                "onecov_lens_bins": [("BGS", lens_name, lens)],
                "onecov_sigma": {(1, 1): (radii, onecov_sigma)},
                "ggl_results": {
                    (lens_name, 1): (radii, None, None, None, lens_correlation, random_correlation)
                },
                "random_jk_results": {
                    (lens_name, 1): {
                        "r": radii,
                        "gamma_t": random_correlation.xi,
                        "cov": np.eye(3),
                    }
                },
                "out_dir": directory,
                "os": __import__("os"),
                "theta_cuts": {(lens_name, 1): {"theta_min_arcmin": 2.0,
                                                "theta_max_arcmin": 150.0}},
            }
            try:
                with (
                    patch("importlib.reload", side_effect=lambda module: module),
                    patch.object(jackknife_cov, "jackknife_covariance", return_value=jk_result) as calculate,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    for cell_id in ("lens-jk-setup-code", "c9d0e1f2meanshr", "jk-compare-code"):
                        exec(compile(cells[cell_id], cell_id, "exec"), context)

                self.assertEqual(calculate.call_count, 1)
                result = context["ratio_results"][(lens_name, 1)]
                self.assertAlmostEqual(result["rms_onecov_all"], np.sqrt(35.0))
                self.assertAlmostEqual(result["rms_onecov_common"], np.sqrt(2.5))
                self.assertAlmostEqual(result["rms_jackknife_common"], np.sqrt(0.625))
                self.assertEqual(result["n_common"], 2)
                np.testing.assert_array_equal(result["common_mask"], [True, True, False])
            finally:
                plt.close("all")

    def test_jackknife_plots_shade_per_source_theta_cuts(self):
        notebook = json.loads(Path(__file__).with_name("G2LShearProfile.ipynb").read_text())
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        name = "BGS"
        radii = np.array([2.0, 20.0, 120.0, 200.0])
        jk = {"r": radii, "gamma_t": np.ones(4), "sigma": np.ones(4),
              "cov": np.eye(4), "npatch": 100}
        cuts = {
            (name, 1): {"theta_min_arcmin": 20.0, "theta_max_arcmin": 150.0},
            (name, 2): {"theta_min_arcmin": None, "theta_max_arcmin": 150.0},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "covariance_list.dat"
            with path.open("w") as file:
                for source in (1, 2):
                    for i, t1 in enumerate(radii):
                        for j, t2 in enumerate(radii):
                            file.write(f"ggl {t1} {t2} 0 0 1 {source} 1 {source} {int(i == j)}\n")
            context = {
                "allowed_bgs_combinations": {name: [1, 2]},
                "allowed_lrg_combinations": {},
                "jk_samples": {"BGS": {"allowed": {name: [1, 2]}}},
                "ggl_results": {(name, s): (radii, np.ones(4), None, None, None, None)
                                for s in (1, 2)},
                "jk_results": {(name, s): jk for s in (1, 2)},
                "onecov_lens_bins": [("BGS", name, None)],
                "onecov_sigma": {(1, s): (radii, np.ones(4)) for s in (1, 2)},
                "kids_m_calibration": {1: 1.0, 2: 1.0},
                "theta_cuts": cuts,
                "JK_THETA_MAX": 100.0,
                "out_dir": directory,
                "os": __import__("os"),
            }
            figures = []
            try:
                with patch.object(plt, "show", side_effect=lambda: figures.append(plt.gcf())), \
                     contextlib.redirect_stdout(io.StringIO()):
                    for cell_id in ("d3e4f5a6onecovplt", "jk-compare-code"):
                        exec(compile(cells[cell_id], cell_id, "exec"), context)

                self.assertEqual(len(figures), 4)
                for fig in figures[:3]:
                    self.assertIn("Jackknife unzuverlässig für Winkel > 100 arcmin",
                                  fig._suptitle.get_text())
                    first, second = fig.axes
                    self.assertEqual(len(first.patches), 2)
                    self.assertEqual(len(second.patches), 1)
                    def bounds(patch):
                        points = patch.get_path().transformed(patch.get_patch_transform()).vertices
                        return np.min(points[:, 0]), np.max(points[:, 0])
                    low, high = map(bounds, first.patches)
                    self.assertAlmostEqual(low[1], 20.0)
                    self.assertAlmostEqual(high[0], 150.0)
                    self.assertLess(low[1], 120.0)
                    self.assertGreater(high[0], 120.0)
                    np.testing.assert_allclose(bounds(second.patches[0]), second.get_xlim())
            finally:
                plt.close("all")

    def test_notebook_plots_use_onecov_and_cross_jackknife_errors(self):
        notebook = json.loads(
            Path(__file__).with_name("G2LShearProfile.ipynb").read_text()
        )
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        name = "BGS 0.1-0.2"
        radii = np.array([2.0, 20.0, 200.0])
        onecov = np.array([1.0, 2.0, 5.0])
        lens_corr = SimpleNamespace(npairs=np.full(3, 10.0), weight=np.full(3, 10.0))
        random_corr = SimpleNamespace(npairs=np.full(3, 5.0), weight=np.full(3, 5.0))
        measured = (radii, np.array([5.0, 10.0, 15.0]), np.zeros(3),
                    np.full(3, 999.0), lens_corr, random_corr)
        jk = {
            "r": radii,
            "gamma_lens_x": np.array([0.1, 0.2, 0.3]),
            "cov_lens_x": np.diag([4.0, 9.0, 16.0]),
            "gamma_x": np.array([0.2, 0.1, 0.4]),
            "cov_x": np.diag([16.0, 25.0, 36.0]),
            "npatch": 100,
        }
        source = pd.DataFrame({"weight": [1.0, 1.0]})
        catalog = SimpleNamespace(sumw=1.0)
        context = {
            "allowed_bgs_combinations": {name: [1]},
            "allowed_lrg_combinations": {},
            "bgs_tomo_dfs": {name: catalog},
            "lrg_tomo_dfs": {},
            "bgs_random_tomo_dfs": {name: catalog},
            "lrg_random_tomo_dfs": {},
            "bgs_lens_cats": {name: catalog},
            "lrg_lens_cats": {},
            "bgs_random_cats": {name: catalog},
            "lrg_random_cats": {},
            "kids_source_cats": {1: source},
            "kids_tomo_dfs": {1: source},
            "kids_m_gold": {},
            "kids_m_calibration": {1: 2.0},
            "lens_index": {name: 1},
            "onecov_sigma": {(1, 1): (radii, onecov)},
            "config": {"max_sep": 1000.0},
            "JK_THETA_MAX": 100.0,
            "footprint_path": "unused-by-mock",
            "np": np,
            "pd": pd,
            "plt": plt,
            "jk_results": {(name, 1): jk},
            "preliminary_ggl_results": {
                (name, 1): (radii, np.ones(3), np.ones(3), np.full(3, 999.0), lens_corr)
            },
            "display": lambda _: None,
        }
        errorbars = []
        original_errorbar = matplotlib.axes.Axes.errorbar

        def capture_errorbar(ax, *args, **kwargs):
            errorbars.append(np.asarray(kwargs["yerr"]))
            return original_errorbar(ax, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            context["out_dir"] = directory
            try:
                with (
                    patch("importlib.reload", side_effect=lambda module: module),
                    patch.object(ggl_measurement, "run_ggl",
                                 side_effect=[{(name, 1): measured}, {}]),
                    patch.object(random_jackknife, "load_or_compute_random_correlations",
                                 return_value=random_corr),
                    patch.object(matplotlib.axes.Axes, "errorbar", capture_errorbar),
                    patch.object(matplotlib.axes.Axes, "legend"),
                    patch.object(theta_cuts, "make_cuts",
                                 return_value={(name, 1): {"theta_min_arcmin": 2.0,
                                                            "theta_max_arcmin": 20.0,
                                                            "status": "ok"}}),
                    patch.object(theta_cuts, "plot_cut_errorbar") as cut_plot,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    for cell_id in ("ggl-random-subtraction", "lens-onecov-cross-jk-code",
                                    "d0e1f2a3boostfc"):
                        exec(compile(cells[cell_id], cell_id, "exec"), context)

                np.testing.assert_allclose(errorbars[0], radii * 2 * onecov)
                np.testing.assert_allclose(errorbars[1], radii * onecov)
                np.testing.assert_allclose(errorbars[2], radii[:2] * [1.0, 1.5])
                np.testing.assert_allclose(errorbars[3], radii[:2] * [4.0, 5.0])
                self.assertEqual(len(context["cross_shear_tests"]), 2)
                result = context["boost_results"][(name, 1)]
                np.testing.assert_allclose(result["gammat_corr_err"], 4 * onecov)
                np.testing.assert_allclose(result["gammat_corr_err_treecorr"], 1998.0)
                np.testing.assert_allclose(cut_plot.call_args.kwargs["yerr"], radii * 4 * onecov)
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
