import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import optuna

import gm_direct_k_optimize as optimizer


def create_dataset(directory):
    directory.mkdir()
    metadata = {
        "feature_names": optimizer.FEATURES,
        "target_names": optimizer.TARGETS,
        "k_bounds_per_mpc": [5e-5, 2e4],
        "rows_per_group": 4,
        "groups_per_chunk": 100,
        "train_rows": 128,
        "test_rows": 32,
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    (directory / "complete.json").write_text(json.dumps({
        "train": {"rows": 128, "groups": 32}, "test": {"rows": 32, "groups": 8},
    }))
    for split, groups in (("train", 32), ("test", 8)):
        rng = np.random.default_rng(100 if split == "train" else 200)
        path = directory / split
        path.mkdir()
        group_features = rng.uniform(0.1, 0.9, (groups, 11))
        features = np.column_stack((np.repeat(group_features, 4, axis=0),
                                    np.exp(rng.uniform(np.log(5e-5), np.log(2e4), groups * 4))))
        one = np.exp(features[:, 0] + np.log(features[:, -1]) * 0.1)
        two = np.exp(features[:, 1] - np.log(features[:, -1]) * 0.2)
        targets = np.column_stack((one, two, one + two))
        np.savez(path / f"chunk_{0:06d}_{groups:06d}.npz", features=features,
                 targets=targets, group_id=np.repeat(np.arange(groups), 4))


class DirectKOptimizationTests(unittest.TestCase):
    def test_group_split_and_training_only_scaling(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "data"
            create_dataset(data)
            train, val, test, scaling, _ = optimizer.load_data(data)
            self.assertEqual((len(train[0]), len(val[0]), len(test[0])), (116, 12, 32))
            self.assertEqual(len(scaling["validation_group_ids"]), 3)
            np.testing.assert_allclose(train[0].mean(axis=0), 0, atol=1e-6)
            np.testing.assert_allclose(train[1].mean(axis=0), 0, atol=1e-6)
            with np.load(data / "train" / "chunk_000000_000032.npz") as original:
                ids = original["group_id"]
                val_mask = np.isin(ids, scaling["validation_group_ids"])
                self.assertFalse(set(ids[val_mask]) & set(ids[~val_mask]))

            (data / "complete.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "not complete"):
                optimizer.load_data(data)

    def test_interruption_resumes_epoch_and_total_trial_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            data, output = base / "data", base / "run"
            create_dataset(data)
            command = [
                sys.executable, str(Path(optimizer.__file__)), "--data", str(data),
                "--output", str(output), "--trials", "1", "--max-epochs", "5",
                "--patience", "5", "--threads", "1",
            ]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            with (base / "console.log").open("w") as console:
                process = subprocess.Popen(command, env=env, stdout=console, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 180
                    log = output / "training.log"
                    while time.monotonic() < deadline:
                        if log.exists() and "stage=1 epoch=1" in log.read_text():
                            break
                        if process.poll() is not None:
                            self.fail(f"Training exited early: {(base / 'console.log').read_text()}")
                        time.sleep(0.05)
                    else:
                        self.fail("Training did not checkpoint its first epoch in time")
                    os.kill(process.pid, signal.SIGTERM)
                    process.wait(timeout=60)
                finally:
                    if process.poll() is None:
                        os.kill(process.pid, signal.SIGTERM)
                        process.wait(timeout=60)
            state_path = output / "trials" / "trial_00000" / "state.json"
            state = json.loads(state_path.read_text())
            self.assertTrue(state["stage"] > 0 or state["epoch"] >= 1)
            self.assertTrue((state_path.parent / state["checkpoint"]).is_file())
            optimizer.tf.config.threading.set_intra_op_parallelism_threads(1)
            optimizer.tf.config.threading.set_inter_op_parallelism_threads(1)
            checkpoint_model = optimizer.keras.models.load_model(state_path.parent / state["checkpoint"])
            self.assertGreater(int(checkpoint_model.optimizer.iterations.numpy()), 0)

            resumed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertIn("Resuming trial=0", (output / "training.log").read_text())
            self.assertTrue((state_path.parent / "model.keras").is_file())
            study = optuna.load_study(study_name=optimizer.STUDY_NAME,
                                      storage=optimizer.study_storage(output / "study.journal"))
            self.assertEqual(sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials), 1)

            repeated = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            study = optuna.load_study(study_name=optimizer.STUDY_NAME,
                                      storage=optimizer.study_storage(output / "study.journal"))
            self.assertEqual(len(study.trials), 1)

            extended = subprocess.run(command + ["--trials", "2"], env=env,
                                      capture_output=True, text=True, timeout=180)
            self.assertEqual(extended.returncode, 0, extended.stderr)
            study = optuna.load_study(study_name=optimizer.STUDY_NAME,
                                      storage=optimizer.study_storage(output / "study.journal"))
            self.assertEqual(len(study.trials), 2)
            self.assertTrue(all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials))


if __name__ == "__main__":
    unittest.main()
