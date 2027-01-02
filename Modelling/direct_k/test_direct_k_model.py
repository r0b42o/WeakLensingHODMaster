import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import direct_k_model as m


class DirectKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.verify_inputs()
        cls.data, cls.theory, cls.space, _ = m.build("correctedZ", "LRG_0.4-0.6")

    def test_training_domain_is_enforced(self):
        emu = self.theory.emu
        x = np.array([m.g.FIDUCIAL_COSMO + m.g.FIDUCIAL_HOD + [.5, .1]])
        self.assertEqual(emu.ln_pk(x).shape, (1, 3))
        for column, value in ((10, 1.2), (11, 1e-8), (11, 1e7)):
            y = x.copy()
            y[0, column] = value
            with self.assertRaises(ValueError):
                emu.ln_pk(y)

    def test_exact_k_and_lens_redshifts_reach_network(self):
        theory, space = self.theory, self.space
        theta = space.fiducial()
        cosmo, hod = space.split(theta)
        seen = []
        original = theory.emu.ln_pk

        def capture(x):
            seen.append(x.copy())
            return original(x)

        theory.emu.ln_pk = capture
        try:
            result = theory.model_vector(theta, space)
        finally:
            theory.emu.ln_pk = original
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertEqual(result.shape, (self.data.n,))
        self.assertEqual(len(seen), 1)
        idx = theory.z_indices[theory.lens_names[0]]
        bg = theory.background(cosmo)
        expected_k = theory.ell_c[None, :] / bg["chi_l"][idx, None]
        np.testing.assert_array_equal(seen[0][:, 11], expected_k.ravel())
        np.testing.assert_array_equal(seen[0][:, 10],
                                      np.broadcast_to(theory.z_l[idx, None], expected_k.shape).ravel())
        np.testing.assert_array_equal(seen[0][:, :10],
                                      np.broadcast_to(np.r_[cosmo, hod[0]], (expected_k.size, 10)))

    def test_measurement_covariance_and_selection_unchanged(self):
        import corrected_z_model
        original, _, space, _ = corrected_z_model.build(lens="LRG_0.4-0.6")
        self.assertEqual(original.combos, self.data.combos)
        np.testing.assert_array_equal(original.d, self.data.d)
        np.testing.assert_array_equal(original.cov, self.data.cov)
        self.assertEqual(space.names, self.space.names)


class MCMCCheckpointTests(unittest.TestCase):
    def test_interrupted_chain_matches_uninterrupted_chain(self):
        sample, lens = "correctedZ", "LRG_0.4-0.6"
        data, _, space, _ = m.build(sample, lens)
        manifest = {
            "file_hashes": {},
            "lenses": {sample: {lens: {
                "n_data": data.n,
                "combos": [list(combo) for combo in data.combos],
                "parameter_names": space.names,
            }}},
            "nwalkers": 24,
            "nsteps": 4,
            "seed": 1,
            "workers_per_fit": 2,
            "checkpoint_steps": 2,
        }
        env = os.environ.copy()
        env.update({name: "1" for name in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / "resumed", Path(tmp) / "whole"]
            for directory in dirs:
                (directory / sample).mkdir(parents=True)
                (directory / "manifest.json").write_text(json.dumps(manifest))

            def run(directory, *args):
                return subprocess.run(
                    [sys.executable, str(m.HERE / "run_fits.py"),
                     "--sample", sample, "--lens", lens,
                     "--results-dir", str(directory), *args],
                    check=True, capture_output=True, text=True, env=env,
                )

            run(dirs[0], "--steps-this-run", "2")
            resumed = run(dirs[0])
            self.assertIn("Fortsetzen: 2", resumed.stdout)
            run(dirs[1])
            with np.load(dirs[0] / sample / f"chain_lens_{lens}.npz") as a, \
                    np.load(dirs[1] / sample / f"chain_lens_{lens}.npz") as b:
                self.assertEqual(a["chain"].shape, (4, 24, space.ndim))
                np.testing.assert_array_equal(a["chain"], b["chain"])
                np.testing.assert_array_equal(a["lnprob"], b["lnprob"])


if __name__ == "__main__":
    unittest.main()
