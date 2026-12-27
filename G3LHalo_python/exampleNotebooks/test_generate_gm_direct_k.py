import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import generate_gm_direct_k as generator


class DirectKGenerationTests(unittest.TestCase):
    def test_grouped_split_resume_and_model_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            command = [
                sys.executable, str(Path(generator.__file__)), "--output", str(output),
                "--train-rows", "9", "--test-rows", "5", "--rows-per-group", "4",
                "--groups-per-chunk", "2", "--workers", "2",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            metadata = json.loads((output / "metadata.json").read_text())
            complete = json.loads((output / "complete.json").read_text())
            self.assertEqual(complete["train"], {"rows": 9, "groups": 3})
            self.assertEqual(complete["test"], {"rows": 5, "groups": 2})
            self.assertEqual(metadata["feature_names"][-2:], ["z", "k"])

            splits = {}
            for name in ("train", "test"):
                chunks = sorted((output / name).glob("chunk_*.npz"))
                splits[name] = []
                for chunk in chunks:
                    with np.load(chunk, allow_pickle=False) as data:
                        splits[name].append(tuple(data[key].copy() for key in ("features", "targets", "group_id")))
                features = np.concatenate([data[0] for data in splits[name]])
                targets = np.concatenate([data[1] for data in splits[name]])
                ids = np.concatenate([data[2] for data in splits[name]])
                self.assertEqual(len(features), 9 if name == "train" else 5)
                self.assertTrue(np.all((features[:, -1] >= generator.K_BOUNDS[0]) &
                                       (features[:, -1] <= generator.K_BOUNDS[1])))
                np.testing.assert_allclose(targets[:, 0] + targets[:, 1], targets[:, 2])
                for group_id in np.unique(ids):
                    group = features[ids == group_id, :-1]
                    np.testing.assert_array_equal(group, np.broadcast_to(group[0], group.shape))

            train_features, train_targets, _ = splits["train"][0]
            test_features = splits["test"][0][0]
            self.assertFalse(np.array_equal(train_features[0, :-1], test_features[0, :-1]))
            generator.init_worker()
            group_id, features, targets = generator.compute_group(
                ("train", 0, train_features[0, :-1], 4, metadata["seed"], 0)
            )
            self.assertEqual(group_id, 0)
            np.testing.assert_array_equal(features, train_features[:4])
            np.testing.assert_allclose(targets, train_targets[:4], rtol=1e-12)

            paths = sorted(output.glob("*/chunk_*.npz"))
            times = {path: path.stat().st_mtime_ns for path in paths}
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            self.assertEqual(times, {path: path.stat().st_mtime_ns for path in paths})

            missing = paths[-1]
            missing.unlink()
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            self.assertTrue(missing.exists())
            self.assertEqual(times[paths[0]], paths[0].stat().st_mtime_ns)

            mismatch = subprocess.run(command + ["--seed", "42"], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("Existing metadata differs", mismatch.stderr)

            with np.load(missing, allow_pickle=False) as data:
                corrupted = {name: data[name].copy() for name in data.files}
            corrupted["features"][0, 0] += 0.001
            np.savez(missing, **corrupted)
            invalid = subprocess.run(command, capture_output=True, text=True, timeout=180)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("does not match the sampled inputs", invalid.stderr)
            self.assertFalse((output / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
