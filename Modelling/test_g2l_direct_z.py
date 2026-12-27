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
import matplotlib.pyplot as plt
import numpy as np

import g2l_nn as g


class DirectRedshiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.theory, cls.space, _ = g.build()
        cls.theta = cls.space.fiducial()
        cls.cosmo, cls.hod = cls.space.split(cls.theta)
        cls.bg = cls.theory.background(cls.cosmo)

    def test_nn_receives_exact_grid_and_hod_for_every_lens(self):
        theory = self.theory
        original = theory.emu.ln_pk
        seen = []

        def capture(features):
            seen.append(features.copy())
            return original(features)

        theory.emu.ln_pk = capture
        try:
            spectra = theory.nn_grid(self.cosmo, self.hod)
        finally:
            theory.emu.ln_pk = original

        expected = []
        for i, lens in enumerate(theory.lens_names):
            idx = np.flatnonzero(theory.nl_z[lens] != 0)
            self.assertEqual(len(spectra[lens]), len(idx))
            for z in theory.z_l[idx]:
                expected.append(np.r_[self.cosmo, self.hod[i], z])
        np.testing.assert_array_equal(seen[0], np.asarray(expected))

    def test_direct_matrix_matches_individual_nn_evaluations(self):
        theory = self.theory
        spectra = theory.nn_grid(self.cosmo, self.hod)
        for i, lens in enumerate(theory.lens_names):
            actual = theory.pk_matrix_z(lens, spectra[lens], self.bg)
            for index in theory.z_indices[lens]:
                features = np.r_[self.cosmo, self.hod[i], theory.z_l[index]]
                ln_pk = theory.emu.ln_pk(features)[0, 2]
                expected = np.exp(g._interp_extrap(
                    np.log(theory.ell_c / self.bg["chi_l"][index]), theory.emu.lnk, ln_pk))
                np.testing.assert_allclose(actual[index], expected, rtol=1e-12)
            np.testing.assert_array_equal(actual[theory.nl_z[lens] == 0], 0)
        prediction = theory.model_vector(self.theta, self.space)
        self.assertEqual(prediction.shape, (self.data.n,))
        self.assertTrue(np.all(np.isfinite(prediction)))

    def test_redshift_outside_training_range_is_rejected(self):
        class LimitedEmulator:
            has_z = True
            z_range = (0.0, 0.01)

        with self.assertRaisesRegex(ValueError, "ausserhalb des NN-Trainingsbereichs"):
            g.G2LTheory(self.data.combos, self.data.theta, self.theory.zs,
                        self.theory.n_lenses, self.theory.n_sources, emulator=LimitedEmulator())

    def test_legacy_emulator_still_predicts(self):
        emulator = g.GMEmulator(g.EMU_FILE_Z0)
        self.assertFalse(emulator.has_z)
        theory = g.G2LTheory(self.data.combos, self.data.theta, self.theory.zs,
                            self.theory.n_lenses, self.theory.n_sources, emulator=emulator)
        prediction = theory.model_vector(self.theta, self.space)
        self.assertEqual(prediction.shape, (self.data.n,))
        self.assertTrue(np.all(np.isfinite(prediction)))


class NotebookComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(Path(__file__).with_name("G2LTheory.ipynb").read_text())
        cls.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}

    def test_fixed_model_chi2_uses_full_and_per_combination_covariances(self):
        covariance = np.array([[4.0, 1.0, 1.5], [1.0, 9.0, 0.5], [1.5, 0.5, 16.0]])
        observed = np.array([3.0, -2.0, 5.0])
        predicted = np.array([1.0, -1.0, 1.0])
        residual = observed - predicted
        data = SimpleNamespace(
            d=observed, cov=covariance, n=3,
            combos=[("BGS", 1), ("LRG", 2)], slices=[slice(0, 2), slice(2, 3)],
            chi2=lambda model: float((observed - model) @ np.linalg.solve(covariance, observed - model)),
        )
        space = SimpleNamespace(
            names=["test"], lo=np.array([0]), hi=np.array([2]),
            fiducial=lambda: np.array([1]),
        )
        theory = SimpleNamespace(model_vector=lambda theta, parameter_space: predicted)
        context = {"np": np, "data": data, "space": space, "theory": theory}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cells["071c670c"], "theory-chi2", "exec"), context)

        self.assertAlmostEqual(context["chi2_total"], residual @ np.linalg.solve(covariance, residual))
        self.assertEqual(context["dof_total"], 3)
        value, dof, _ = context["chi2_per_combo"][("BGS", 1)]
        self.assertAlmostEqual(value, residual[:2] @ np.linalg.solve(covariance[:2, :2], residual[:2]))
        self.assertEqual(dof, 2)
        self.assertNotAlmostEqual(
            context["chi2_total"], sum(result[0] for result in context["chi2_per_combo"].values())
        )

    def test_plots_show_all_data_and_shade_excluded_angles(self):
        combos = [("BGS", 1), ("BGS", 2), ("LRG", 3)]

        class FakeTheory:
            def __init__(self, combinations, theta, zs, n_lenses, n_sources, emulator, corrections=None):
                self.combos = combinations
                self.theta = theta
                self.corrections = corrections
                self.lens_names = list(dict.fromkeys(lens for lens, _ in combinations))
                self.z_l = np.array([0.1, 0.2])
                self.ell_c = np.array([1.0, 2.0])
                self.z_indices = {lens: np.array([0, 1]) for lens in self.lens_names}

            def background(self, cosmo):
                return {"chi_l": np.array([1.0, 2.0])}

            def predict(self, cosmo, hod, pmats=None):
                if pmats is not None:
                    self.pmats = pmats
                return [np.ones_like(theta) for theta in self.theta], {}

        class FakeHalo:
            def set_hods(self, *args, **kwargs):
                pass

            def source_lens_ps(self, k, z, type):
                return None, None, np.ones_like(k)

        fake_ccl = SimpleNamespace(halos=SimpleNamespace(
            MassFuncSheth99=lambda: None, HaloBiasSheth01=lambda: None,
            ConcentrationDuffy08=lambda: None,
        ))
        fake_halo = SimpleNamespace(HOD_Zheng=lambda *args: (None, None),
                                    halomodel=lambda **kwargs: FakeHalo())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.npz"
            arrays = {}
            for lens, source in combos:
                arrays[f"gammat_{lens}_S{source}"] = np.ones(3)
                arrays[f"theta_{lens}_S{source}"] = np.array([1.0, 10.0, 100.0])
                arrays[f"sigma_onecov_{lens}_S{source}"] = np.full(3, 0.1)
            np.savez(path, **arrays)
            cuts = {("BGS", 1): (2.0, 50.0), ("BGS", 2): (2.0, 50.0),
                    ("LRG", 3): (None, 50.0)}
            fake_g = SimpleNamespace(
                MEAS_FILE=path, G2LTheory=FakeTheory, COSMO_NAMES=["omega"],
                FIDUCIAL_HOD=[1.0, 0.2, 12.0, 13.0, 1.0],
                load_theta_cuts=lambda: cuts,
            )
            context = {
                "np": np, "plt": plt, "g": fake_g, "space": SimpleNamespace(
                    lens_names=["BGS"], split=lambda theta: (np.array([0.3]),
                                                              np.array([[1.0, 0.2, 12.0, 13.0, 1.0]]))),
                "theta0": np.array([0.3]), "zs": None, "n_lenses": None,
                "n_sources": None, "theory": SimpleNamespace(emu=None, corrections=object()),
                "chi2_per_combo": {("BGS", 1): (1.0, 1, 0.3),
                                   ("BGS", 2): (2.0, 1, 0.2)},
            }
            try:
                with patch.dict("sys.modules", {"pyccl": fake_ccl, "g3lhalo": fake_halo}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(self.cells["c055106c"], "data-plot", "exec"), context)
                    figures = [plt.figure(number) for number in plt.get_fignums()]
                    self.assertEqual(len(figures), 2)
                    for ax in figures[0].axes:
                        np.testing.assert_array_equal(ax.containers[0].lines[0].get_xdata(),
                                                      [1.0, 10.0, 100.0])
                        np.testing.assert_array_equal(ax.lines[-1].get_xdata(), [1.0, 10.0, 100.0])
                        self.assertEqual(len(ax.patches), 2)
                        bounds = []
                        for patch_ in ax.patches:
                            vertices = ax.transData.inverted().transform(
                                patch_.get_transform().transform(patch_.get_path().vertices)
                            )
                            bounds.append((vertices[:, 0].min(), vertices[:, 0].max()))
                        self.assertAlmostEqual(bounds[0][1], 2.0)
                        self.assertAlmostEqual(bounds[1][0], 50.0)
                    self.assertEqual(len(figures[1].axes[0].patches), 1)
                    self.assertIn("kein gültiger", figures[1].axes[0].get_title())
                    exec(compile(self.cells["b3805503"], "theory-validation", "exec"), context)
                    validation_figures = [plt.figure(number) for number in plt.get_fignums()[2:]]
                    self.assertEqual([len(ax.patches) for ax in validation_figures[0].axes], [2, 2])
                    self.assertEqual(len(validation_figures[1].axes[0].patches), 1)
                self.assertEqual(context["validation_combos"], combos)
                self.assertIs(context["validation_theory"].corrections, context["theory"].corrections)
                self.assertEqual(set(context["pm_true"]), {"BGS", "LRG"})
                self.assertEqual(len(context["gt_true"]), len(combos))
                self.assertEqual(len(context["gt_nn"]), len(combos))
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
