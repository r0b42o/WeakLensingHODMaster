import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import emcee
import numpy as np

import run_mcmc_corrected_z as runner


def gaussian(x):
    return -0.5 * np.dot(x, x)


class CorrectedZCheckpointTests(unittest.TestCase):
    def test_checkpoint_retains_chain_metadata_and_random_state(self):
        rng = np.random.default_rng(42)
        initial = emcee.State(rng.normal(size=(8, 2)),
                              random_state=np.random.RandomState(9).get_state())
        first = emcee.EnsembleSampler(8, 2, gaussian)
        state = first.run_mcmc(initial, 3)
        space = SimpleNamespace(names=["a", "b"], labels=["a", "b"],
                                lo=np.array([-5, -5]), hi=np.array([5, 5]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chain.npz"
            runner.save_checkpoint(path, first.get_chain(), first.get_log_prob(), state,
                                   space, [("BGS", 2)], "BGS", "123")
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(str(data["manifest_hash"]), "123")
                self.assertEqual(data["combos"].tolist(), ["BGS|2"])
                random_state = (str(data["random_name"]), data["random_keys"],
                                int(data["random_pos"]), int(data["random_has_gauss"]),
                                float(data["random_cached_gaussian"]))
                restored = emcee.State(data["chain"][-1], log_prob=data["lnprob"][-1],
                                       random_state=random_state)
        uninterrupted = first.run_mcmc(state, 2)
        second = emcee.EnsembleSampler(8, 2, gaussian)
        resumed = second.run_mcmc(restored, 2)
        np.testing.assert_array_equal(uninterrupted.coords, resumed.coords)
        np.testing.assert_array_equal(uninterrupted.log_prob, resumed.log_prob)


if __name__ == "__main__":
    unittest.main()
