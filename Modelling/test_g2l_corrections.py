import unittest
from types import SimpleNamespace

import numpy as np
import pyccl as ccl

import g2l_nn as g


class ModelCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.zs = np.linspace(0, 2, 401)
        lens = np.exp(-0.5 * ((self.zs - 0.35) / 0.07) ** 2)
        source = np.exp(-0.5 * ((self.zs - 0.65) / 0.22) ** 2)
        self.lenses = {"L": lens / g.TRAPZ(lens, self.zs)}
        self.sources = {1: source / g.TRAPZ(source, self.zs)}
        self.cosmo = np.asarray(g.FIDUCIAL_COSMO)
        self.hod = [g.FIDUCIAL_HOD]
        self.theta = np.array([3.0, 10.0, 30.0])

    def theory(self, corrections=None):
        return g.G2LTheory(
            [("L", 1)], [self.theta], self.zs, self.lenses, self.sources,
            emulator=SimpleNamespace(has_z=False), corrections=corrections,
            n_ell_coarse=50, n_ell_fine=1000, dz_lens=0.01,
        )

    def predict(self, theory):
        pmats = {"L": np.ones((len(theory.z_l), len(theory.ell_c)))}
        return theory.predict(self.cosmo, self.hod, pmats=pmats)[0][0]

    def test_neutral_and_residual_factors(self):
        baseline = self.predict(self.theory())
        neutral = self.predict(self.theory(g.ModelCorrections()))
        np.testing.assert_array_equal(neutral, baseline)
        corrections = g.ModelCorrections(
            residual_m={1: 0.1},
            dilution={("L", 1): 0.2},
            residual_boost={("L", 1): -0.05},
            blending={("L", 1): lambda theta: theta / 1000},
        )
        actual = self.predict(self.theory(corrections))
        np.testing.assert_allclose(actual, baseline * 1.1 * 0.8 * 0.95 * (1 + self.theta / 1000))

    def test_photoz_shift_changes_kernel_and_preserves_normalization(self):
        theory = self.theory(g.ModelCorrections(delta_z={1: 0.05}))
        shifted = theory.source_nz(1)
        self.assertAlmostEqual(g.TRAPZ(shifted, self.zs), 1.0)
        before = g.TRAPZ(self.zs * self.sources[1], self.zs)
        after = g.TRAPZ(self.zs * shifted, self.zs)
        self.assertAlmostEqual(after - before, 0.05, places=3)
        self.assertFalse(np.allclose(self.predict(theory), self.predict(self.theory()), rtol=1e-3, atol=0))
        with self.assertRaisesRegex(ValueError, "Gitterrand"):
            self.theory(g.ModelCorrections(delta_z={1: 1.5})).source_nz(1)

    def test_nla_projection_normalization_sign_and_amplitude(self):
        theory = self.theory(g.ModelCorrections(ia_amplitude=1.0))
        baseline = self.predict(self.theory())
        ia = self.predict(theory) - baseline
        bg = theory.background(self.cosmo)
        cosmo = ccl.Cosmology(Omega_c=self.cosmo[0], Omega_b=self.cosmo[1],
                              h=self.cosmo[2], sigma8=self.cosmo[3], n_s=self.cosmo[4])
        a = 1 / (1 + theory.z_l)
        source = np.interp(theory.z_l, self.zs, self.sources[1], left=0, right=0)
        projected = np.sum(
            theory.w_l * theory.nl_z["L"] * source
            * ccl.h_over_h0(cosmo, a) * self.cosmo[2] / g.C_OVER_H0_H
            / bg["chi_l"]**2 * 0.0134 * bg["Om"] / ccl.growth_factor(cosmo, a)
        )
        np.testing.assert_allclose(ia, -projected * theory.kernels[0].sum(axis=1),
                                   rtol=1e-10, atol=1e-20)
        opposite = self.predict(self.theory(g.ModelCorrections(ia_amplitude=-2.0))) - baseline
        np.testing.assert_allclose(opposite, -2 * ia, rtol=1e-10, atol=1e-20)

    def test_no_overlap_gives_zero_ia(self):
        self.sources[1] = np.where(self.zs > 1.5, 1.0, 0.0)
        self.sources[1] /= g.TRAPZ(self.sources[1], self.zs)
        np.testing.assert_array_equal(
            self.predict(self.theory(g.ModelCorrections(ia_amplitude=1))),
            self.predict(self.theory()),
        )

    def test_invalid_factors_and_unknown_bins_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unbekannte Source"):
            self.theory(g.ModelCorrections(delta_z={99: 0.1}))
        with self.assertRaisesRegex(ValueError, "unbekannte Lens"):
            self.theory(g.ModelCorrections(blending={("typo", 1): 0.1}))
        with self.assertRaisesRegex(ValueError, "multiplikativer Restfaktor"):
            self.predict(self.theory(g.ModelCorrections(dilution={("L", 1): 1.0})))
        with self.assertRaisesRegex(ValueError, "unpassende Winkelwerte"):
            self.predict(self.theory(g.ModelCorrections(blending={("L", 1): [0.1, 0.2]})))

    def test_posterior_does_not_hide_invalid_correction(self):
        theory = self.theory()
        theory.corrections.residual_m[1] = -1
        space = SimpleNamespace(lnprior=lambda theta: 0.0)
        posterior = g.G2LPosterior(None, theory, space)
        posterior.lnlike = lambda theta: theory._residual_factors(("L", 1), self.theta)
        with self.assertRaises(g.ModelCorrectionError):
            posterior(np.array([1.0]))


if __name__ == "__main__":
    unittest.main()
