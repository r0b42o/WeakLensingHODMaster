import hashlib
import importlib
import json
import platform
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import corner
import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy


class ComparePlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "Compare" / "CompareG2L.ipynb"
        notebook = json.loads(path.read_text())
        cls.plot_cell = next("".join(cell["source"]) for cell in notebook["cells"]
                             if cell.get("id") == "c7")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(plt.close, "all")
        self.path = Path(self.directory.name) / "measurements.npz"
        self.theta = np.array([1.0, 10.0, 100.0])
        self.arrays = {}
        for source in (1, 2):
            self.arrays[f"theta_L_S{source}"] = self.theta
            self.arrays[f"gammat_L_S{source}"] = np.array([1.0, 2.0, 3.0]) * source
            self.arrays[f"sigma_onecov_L_S{source}"] = np.full(3, 0.1)
        np.savez(self.path, **self.arrays)
        self.cuts = {("L", 1): (2.0, 50.0), ("L", 2): (None, 50.0)}
        self.instances = []
        instances = self.instances

        class FakeTheory:
            def __init__(self, combos, thetas, zs, n_lenses, n_sources, emulator,
                         growth_scaling, corrections):
                self.combos, self.thetas, self.corrections = combos, thetas, corrections
                self.calls = 0
                instances.append(self)

            def model_vector(self, theta, space):
                self.calls += 1
                return np.concatenate([np.full(len(t), theta[0]) for t in self.thetas])

        self.corrections = object()
        self.original_theory = SimpleNamespace(zs=None, n_lenses=None, n_sources=None,
                                               emu=None, growth_scaling=True,
                                               corrections=self.corrections)
        self.context = {
            "np": np, "plt": plt, "LENSES": ["L"],
            "PLOT_MEAS_FILE": self.path, "PLOT_CUTS_FILE": None,
            "g": SimpleNamespace(MEAS_FILE=self.path, THETA_CUTS_FILE=None,
                                 load_theta_cuts=lambda _: self.cuts, G2LTheory=FakeTheory),
            "R": {"L": {"theory": self.original_theory, "space": None,
                         "flat": np.arange(300.0).reshape(-1, 1), "best": np.array([3.0]),
                         "data": SimpleNamespace(combos=[("L", 1)])}},
        }

    def run_cell(self):
        exec(compile(self.plot_cell, "compare-predictive", "exec"), self.context)

    def test_plots_all_angles_and_marks_excluded_combinations(self):
        self.run_cell()
        self.assertEqual(len(self.instances), 1)
        theory = self.instances[0]
        self.assertEqual(theory.combos, [("L", 1), ("L", 2)])
        self.assertIs(theory.corrections, self.corrections)
        self.assertEqual(theory.calls, 301)
        fig = plt.figure(plt.get_fignums()[0])
        self.assertEqual(len(fig.axes), 2)
        for i, ax in enumerate(fig.axes, 1):
            np.testing.assert_array_equal(ax.containers[0].lines[0].get_xdata(), self.theta)
            np.testing.assert_array_equal(ax.containers[0].lines[0].get_ydata(),
                                          self.theta * self.arrays[f"gammat_L_S{i}"])
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), self.theta)
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), 3 * self.theta)
        first, second = fig.axes
        self.assertEqual(len(first.patches), 2)
        self.assertEqual(len(second.patches), 1)
        bounds = []
        for patch in first.patches:
            vertices = first.transData.inverted().transform(
                patch.get_transform().transform(patch.get_path().vertices))
            bounds.append((vertices[:, 0].min(), vertices[:, 0].max()))
        self.assertAlmostEqual(bounds[0][1], 2.0)
        self.assertAlmostEqual(bounds[1][0], 50.0)
        labels = first.get_legend_handles_labels()[1]
        self.assertIn("MAP-Sample", labels)
        self.assertIn("68 % Modellband", labels)
        self.assertIn("95 % Modellband", labels)

    def test_missing_cut_is_an_explicit_error(self):
        del self.cuts[("L", 2)]
        with self.assertRaisesRegex(KeyError, "Keine Winkelgrenzen"):
            self.run_cell()

    def test_nonfinite_data_are_not_silently_discarded(self):
        self.arrays["gammat_L_S2"] = np.array([1.0, np.nan, 3.0])
        np.savez(self.path, **self.arrays)
        with self.assertRaisesRegex(ValueError, "Ungueltige Messwerte"):
            self.run_cell()


class CompareChainLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "Compare" / "CompareG2L.ipynb"
        notebook = json.loads(path.read_text())
        cls.setup_cell = next("".join(cell["source"]) for cell in notebook["cells"]
                              if cell.get("id") == "c1")

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.run_dir = self.root / "Modelling/mcmc_runs/20261227_current_legacy_nn"
        self.run_dir.mkdir(parents=True)
        paths = [
            "Modelling/g2l_nn.py", "Modelling/run_mcmc.py", "Modelling/NN_GM/gm_emulator.npz",
            "Modelling/Compare/ggl_measurements.npz", "G2L/onecov_run/output/covariance_list.dat",
            "G2L/theta_cuts.json", "Tomobins/KiDS/source_bin1_nz.ascii", "Tomobins/DESI/L_nz.ascii",
        ]
        for name in paths:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            target = self.run_dir / "inputs" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

        self.fake_g = ModuleType("g2l_nn")
        self.fake_g.__file__ = str(self.root / paths[0])
        self.fake_g.EMU_FILE = str(self.root / paths[2])
        self.fake_g.MEAS_FILE = str(self.root / paths[3])
        self.fake_g.COV_FILE = str(self.root / paths[4])
        self.fake_g.THETA_CUTS_FILE = str(self.root / paths[5])
        self.fake_g.ccl = SimpleNamespace(__version__="test")
        space = SimpleNamespace(names=["cosmo", "hod"])
        data = SimpleNamespace(n=2, combos=[("L", 1)], theta=[np.array([1., 2.])],
                               lens_names=["L"])
        self.fake_g.load_nz = lambda tomo_dir: (None, None, None)
        self.fake_g.GMEmulator = lambda path: object()
        self.fake_g.GGLData = lambda **kwargs: data
        self.fake_g.G2LTheory = lambda *args, **kwargs: object()
        self.fake_g.ParamSpace = lambda lens_names: space
        self.manifest = {
            "inputs_sha256": {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                              for name in paths},
            "lenses": {"L": {"n_data": 2, "combos": [["L", 1]],
                             "parameter_names": space.names}},
            "nwalkers": 2, "nsteps": 4,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "pyccl": "test", "emcee": emcee.__version__},
        }
        (self.run_dir / "manifest.json").write_text(json.dumps(self.manifest))

    def write_chain(self, steps):
        np.savez(self.run_dir / "chain_lens_L.npz",
                 chain=np.ones((steps, 2, 2)), lnprob=np.zeros((steps, 2)),
                 names=np.array(["cosmo", "hod"]), combos=np.array(["L|1"]), lens=np.array("L"))

    def run_cell(self):
        source = self.setup_cell.replace("/home/rhoffmann/MA", str(self.root))
        context = {}
        with patch.dict(sys.modules, {"g2l_nn": self.fake_g}), \
                patch.object(importlib, "reload", lambda module: module), \
                patch.object(sys, "path", sys.path.copy()):
            exec(compile(source, "compare-setup", "exec"), context)
        return context

    def test_complete_matching_chain_loads(self):
        self.write_chain(4)
        context = self.run_cell()
        self.assertEqual(context["R"]["L"]["chain"].shape, (4, 2, 2))
        self.assertEqual(context["R"]["L"]["data"].n, 2)

    def test_incomplete_chain_is_not_used(self):
        self.write_chain(2)
        with self.assertRaisesRegex(RuntimeError, "2/4 Schritte"):
            self.run_cell()

    def test_changed_snapshot_is_rejected(self):
        self.write_chain(4)
        (self.run_dir / "inputs/G2L/theta_cuts.json").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Gesicherte Fit-Eingabe verändert"):
            self.run_cell()

    def test_changed_live_input_does_not_replace_fit_snapshot(self):
        self.write_chain(4)
        (self.root / "G2L/theta_cuts.json").write_text("changed")
        context = self.run_cell()
        self.assertEqual(context["PLOT_CUTS_FILE"], self.run_dir / "inputs/G2L/theta_cuts.json")

    def test_changed_theory_code_is_rejected(self):
        self.write_chain(4)
        (self.root / "Modelling/g2l_nn.py").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "Aktueller Theoriecode"):
            self.run_cell()


if __name__ == "__main__":
    unittest.main()
