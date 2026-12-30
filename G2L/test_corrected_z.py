import configparser
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import corrected_z_setup as corrected


class CorrectedZSetupTests(unittest.TestCase):
    def test_histograms_preserve_calibrated_tail_and_normalize(self):
        redshifts = np.repeat([0.2, 2.5], 6)
        data = {
            "TOMOBIN": np.tile(np.arange(1, 7), 2),
            "z_spec": redshifts,
            "final_weight": np.tile([1.0] * 6 + [3.0] * 6, 1),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            corrected, "load_calibration", return_value=data
        ):
            corrected.write_kidz_distributions(tmp, zmax=3.0)
            for b in range(1, 7):
                z, nz = np.loadtxt(Path(tmp) / f"source_bin{b}_nz.ascii", unpack=True)
                self.assertAlmostEqual(np.trapezoid(nz, z), 1.0)
                self.assertAlmostEqual(np.trapezoid(nz[z > 2], z[z > 2]), 0.75)

    def test_onecov_config_retains_survey_inputs_and_limits_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ini = p / "config.ini"
            ini.write_text("[misc]\nnum_cores=64\n[output settings]\nsave_alms=True\n"
                           "[survey specs]\nn_eff_lensing=1,2\n[redshift]\n"
                           "value_loc_in_lensbin=mid\n")
            with patch.object(corrected, "write_kidz_distributions") as write:
                corrected.configure_onecovariance(ini, p, ncores=7)
            write.assert_called_once_with(p, left_edges=True)
            config = configparser.ConfigParser()
            config.read(ini)
            self.assertEqual(config["misc"]["num_cores"], "7")
            self.assertFalse(config["output settings"].getboolean("save_alms"))
            self.assertEqual(config["survey specs"]["n_eff_lensing"], "1,2")
            self.assertEqual(config["redshift"]["value_loc_in_lensbin"], "left")
            with self.assertRaises(ValueError):
                corrected.configure_onecovariance(ini, p, ncores=51)


if __name__ == "__main__":
    unittest.main()
