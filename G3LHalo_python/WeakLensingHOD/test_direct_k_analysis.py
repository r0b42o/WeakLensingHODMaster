import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import direct_k_analysis as analysis
import gm_direct_k_optimize as optimizer
from test_gm_direct_k_optimize import create_dataset


class AnalysisTests(unittest.TestCase):
    def test_training_split_checks_fingerprint_and_does_not_read_test_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            data, run = Path(directory) / "data", Path(directory) / "run"
            create_dataset(data)
            run.mkdir()
            _, _, _, scaling, fingerprint = optimizer.load_data(data)
            (run / "config.json").write_text(json.dumps({"dataset_fingerprint": fingerprint}))
            (run / "preprocessing.json").write_text(json.dumps(scaling))
            original = optimizer.load_split

            def only_train(data_dir, split, meta, complete):
                self.assertEqual(split, "train")
                return original(data_dir, split, meta, complete)

            with patch.object(optimizer, "load_split", side_effect=only_train):
                _, _, _, _, ids, validation = analysis.load_training_data(data, run)
            self.assertEqual(validation.sum(), 12)
            self.assertFalse(set(ids[validation]) & set(ids[~validation]))

            scaling["feature_mean"][0] += 0.1
            (run / "preprocessing.json").write_text(json.dumps(scaling))
            with self.assertRaisesRegex(ValueError, "preprocessing differs"):
                analysis.load_training_data(data, run)

    def test_predictions_reverse_saved_log_scaling(self):
        class Model:
            def predict(self, inputs, batch_size, verbose):
                np.testing.assert_allclose(inputs, [[1.0, 0.0]])
                return np.array([[1.0, -1.0, 0.0]], dtype=np.float32)

        scaling = {"feature_mean": [2.0, 1.0], "feature_std": [1.0, 2.0],
                   "target_mean": [0.0, 0.0, 0.0], "target_std": [1.0, 2.0, 1.0]}
        targets = np.ones((1, 3))
        _, _, physical, relative = analysis.predict_validation(
            Model(), scaling, np.array([[3.0, 10.0]]), targets
        )
        np.testing.assert_allclose(physical, [[np.e, np.exp(-2), 1.0]])
        np.testing.assert_allclose(relative, physical - targets)


if __name__ == "__main__":
    unittest.main()
