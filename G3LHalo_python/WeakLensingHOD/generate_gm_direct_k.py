#!/usr/bin/env python3
"""Generate independent grouped training and test samples for a direct-k emulator.

Each NPZ chunk contains ``features`` (columns in metadata.json), ``targets``
(1-halo, 2-halo, total P_gm), and ``group_id``. Rows in one group share the
cosmology, HOD and redshift. Keep entire groups together when splitting the
training data into training and validation sets.

Example:
    python -u generate_gm_direct_k.py --output ../Data/gm_direct_k_1m

The test split is generated first. Complete chunks are checked and reused on
restart with the same configuration, source files, and dependency versions.
Follow progress with ``tail -f <output>/generation.log``.
"""

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"

import argparse
import fcntl
import hashlib
import json
import logging
import multiprocessing
import signal
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pyccl as ccl
import scipy
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The existing halo model calls np.trapz, removed in NumPy 2.4.
if not hasattr(np, "trapz"):
    setattr(np, "trapz", np.trapezoid)

import g3lhalo

FEATURE_NAMES = (
    "Om_c", "Om_b", "h", "sigma_8", "n_s", "alpha", "sigma",
    "log10_Mth", "log10_Mprime", "beta", "z", "k",
)
TARGET_NAMES = ("Pk_sl_1h", "Pk_sl_2h", "Pk_sl")
PARAMETER_BOUNDS = (
    (0.1, 0.5), (0.03, 0.07), (0.55, 0.85), (0.4, 1.2), (0.8, 1.2),
    (0.0, 1.0), (0.01, 1.0), (10.0, 15.0), (10.0, 17.0), (0.1, 2.0),
    (0.0, 1.1),
)
K_BOUNDS = (5e-5, 2e4)
_HMF = _HBF = _CMFUNC = None


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_config(args):
    source_files = [Path(__file__).resolve(), *sorted((ROOT / "g3lhalo").glob("*.py"))]
    return {
        "format_version": 1,
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "parameter_bounds": dict(zip(FEATURE_NAMES[:-1], PARAMETER_BOUNDS)),
        "k_bounds_per_mpc": K_BOUNDS,
        "redshift_role": "lens",
        "feature_units": {"k": "1/Mpc", "log10_Mth": "log10(Msun)", "log10_Mprime": "log10(Msun)"},
        "target_units": "Mpc^3",
        "sampling": "independent Latin hypercube per split; stratified log-uniform k per group",
        "rows_per_group": args.rows_per_group,
        "groups_per_chunk": args.groups_per_chunk,
        "train_rows": args.train_rows,
        "test_rows": args.test_rows,
        "seed": args.seed,
        "model": {"mass_function": "Sheth99", "halo_bias": "Sheth01",
                  "concentration": "Duffy08", "A": 0, "epsilon": 0, "flens": 1},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "pyccl": ccl.__version__},
        "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in source_files},
    }


def atomic_write(path, writer):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as handle:
            temp_path = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def write_json(path, value):
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    atomic_write(path, lambda handle: handle.write(payload))


def sample_parameters(n_groups, seed, split_id):
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, 0]))
    samples = qmc.LatinHypercube(d=len(PARAMETER_BOUNDS), seed=rng).random(n_groups)
    bounds = np.asarray(PARAMETER_BOUNDS)
    return qmc.scale(samples, bounds[:, 0], bounds[:, 1])


def sample_k(n, seed, split_id, group_id):
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, 1, group_id]))
    log_k = np.log(K_BOUNDS[0]) + (np.arange(n) + rng.random(n)) / n * np.log(K_BOUNDS[1] / K_BOUNDS[0])
    return np.exp(log_k)


def init_worker():
    global _HMF, _HBF, _CMFUNC
    _HMF = ccl.halos.MassFuncSheth99()
    _HBF = ccl.halos.HaloBiasSheth01()
    _CMFUNC = ccl.halos.ConcentrationDuffy08()


def compute_group(task):
    split, group_id, params, n_rows, seed, split_id = task
    try:
        cosmo = dict(zip(FEATURE_NAMES[:5], params[:5]))
        alpha, sigma, log_mth, log_mprime, beta, z = params[5:]
        cen, sat = g3lhalo.HOD_Zheng(alpha, 10.0**log_mth, sigma, 10.0**log_mprime, beta)
        model = g3lhalo.halomodel(
            verbose=False, cosmo=cosmo, hmfunc=_HMF, hbfunc=_HBF, cmfunc=_CMFUNC
        )
        model.set_hods(cen, sat, A=0, epsilon=0, flens1=1, flens2=1)
        k = sample_k(n_rows, seed, split_id, group_id)
        targets = np.column_stack(model.source_lens_ps(k, z, type=1))
        features = np.column_stack((np.broadcast_to(params, (n_rows, len(params))), k))
        if not np.all(np.isfinite(targets)) or np.any(targets[:, 2] <= 0):
            raise ValueError("non-finite target or non-positive total P_gm")
        return group_id, features, targets
    except Exception as exc:
        raise RuntimeError(f"{split} group {group_id}, parameters {params.tolist()}: {exc}") from exc


def group_rows(group_id, n_rows, rows_per_group):
    return min(rows_per_group, n_rows - group_id * rows_per_group)


def verify_chunk(path, first_group, end_group, n_rows, rows_per_group, params, seed, split_id):
    expected_ids = np.repeat(
        np.arange(first_group, end_group, dtype=np.int64),
        [group_rows(i, n_rows, rows_per_group) for i in range(first_group, end_group)],
    )
    with np.load(path, allow_pickle=False) as data:
        features, targets, ids = data["features"], data["targets"], data["group_id"]
        if features.shape != (len(expected_ids), len(FEATURE_NAMES)) or targets.shape != (len(expected_ids), 3):
            raise ValueError(f"{path}: unexpected array shapes")
        if not np.array_equal(ids, expected_ids):
            raise ValueError(f"{path}: incorrect group IDs")
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets)) or np.any(targets[:, 2] <= 0):
            raise ValueError(f"{path}: invalid feature or target values")
        if np.any((features[:, -1] < K_BOUNDS[0]) | (features[:, -1] > K_BOUNDS[1])):
            raise ValueError(f"{path}: k outside the requested range")
        for group_id in range(first_group, end_group):
            group = features[ids == group_id]
            expected_params = np.broadcast_to(params[group_id], group[:, :-1].shape)
            expected_k = sample_k(len(group), seed, split_id, group_id)
            if not np.array_equal(group[:, :-1], expected_params) or not np.array_equal(group[:, -1], expected_k):
                raise ValueError(f"{path}: group {group_id} does not match the sampled inputs")
        if not np.allclose(targets[:, 0] + targets[:, 1], targets[:, 2], rtol=1e-12, atol=0):
            raise ValueError(f"{path}: target components do not sum to total P_gm")
    return len(expected_ids)


def generate_split(pool, output, split, n_rows, split_id, args):
    n_groups = (n_rows + args.rows_per_group - 1) // args.rows_per_group
    params = sample_parameters(n_groups, args.seed, split_id)
    directory = output / split
    directory.mkdir(exist_ok=True)
    completed_groups = completed_rows = 0
    pending = []
    for first in range(0, n_groups, args.groups_per_chunk):
        end = min(first + args.groups_per_chunk, n_groups)
        path = directory / f"chunk_{first:06d}_{end:06d}.npz"
        if path.exists():
            completed_rows += verify_chunk(
                path, first, end, n_rows, args.rows_per_group, params, args.seed, split_id
            )
            completed_groups += end - first
        else:
            pending.append((first, end, path))

    logging.info("%s: %d/%d rows and %d/%d groups already complete",
                 split, completed_rows, n_rows, completed_groups, n_groups)
    start = time.monotonic()
    new_groups = 0
    last_report = start
    for first, end, path in pending:
        tasks = ((split, i, params[i], group_rows(i, n_rows, args.rows_per_group), args.seed, split_id)
                 for i in range(first, end))
        results = []
        for result in pool.imap_unordered(compute_group, tasks, chunksize=1):
            results.append(result)
            new_groups += 1
            now = time.monotonic()
            if now - last_report >= 15:
                finished = completed_groups + len(results)
                eta_seconds = (n_groups - finished) * (now - start) / new_groups
                finish = datetime.now().astimezone() + timedelta(seconds=eta_seconds)
                logging.info("%s: %d/%d groups (%.1f%%), estimated remaining %s, finish %s; current chunk not yet saved",
                             split, finished, n_groups, 100 * finished / n_groups,
                             str(timedelta(seconds=round(eta_seconds))), finish.strftime("%Y-%m-%d %H:%M:%S %Z"))
                last_report = now
        results.sort(key=lambda result: result[0])
        features = np.concatenate([result[1] for result in results])
        targets = np.concatenate([result[2] for result in results])
        ids = np.concatenate([np.full(len(result[1]), result[0], dtype=np.int64) for result in results])
        atomic_write(path, lambda handle: np.savez(handle, features=features, targets=targets, group_id=ids))
        completed_rows += verify_chunk(
            path, first, end, n_rows, args.rows_per_group, params, args.seed, split_id
        )
        completed_groups += end - first
        elapsed = time.monotonic() - start
        eta = (n_groups - completed_groups) * elapsed / new_groups
        logging.info("%s: saved %d/%d rows (%.1f%%), %d/%d groups; estimated remaining %s",
                     split, completed_rows, n_rows, 100 * completed_rows / n_rows,
                     completed_groups, n_groups, str(timedelta(seconds=round(eta))))
    if completed_rows != n_rows or completed_groups != n_groups:
        raise RuntimeError(f"{split}: incomplete dataset")
    return {"rows": completed_rows, "groups": completed_groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "Data" / "gm_direct_k_1m")
    parser.add_argument("--train-rows", type=positive_int, default=1_000_000)
    parser.add_argument("--test-rows", type=positive_int, default=10_000)
    parser.add_argument("--rows-per-group", type=positive_int, default=32)
    parser.add_argument("--groups-per-chunk", type=positive_int, default=50)
    parser.add_argument("--workers", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=9721)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    signal.signal(signal.SIGTERM, interrupt)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another generator is already running in {output}") from None
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(output / "generation.log"), logging.StreamHandler()],
        )
        try:
            config = json.loads(json.dumps(make_config(args)))
            metadata = output / "metadata.json"
            if metadata.exists():
                if json.loads(metadata.read_text()) != config:
                    raise ValueError("Existing metadata differs from this configuration, source, or environment")
            else:
                if any(output.glob("*/chunk_*.npz")):
                    raise ValueError("Existing chunks found without metadata")
                write_json(metadata, config)
            (output / "complete.json").unlink(missing_ok=True)
            logging.info("Starting/resuming in %s with %d workers, one numerical thread per worker", output, args.workers)
            with multiprocessing.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
                test = generate_split(pool, output, "test", args.test_rows, 1, args)
                train = generate_split(pool, output, "train", args.train_rows, 0, args)
            write_json(output / "complete.json", {"test": test, "train": train})
            logging.info("COMPLETE: test=%s train=%s", test, train)
        except KeyboardInterrupt:
            logging.error("Generation interrupted; verified completed chunks can be reused on restart")
            raise
        except Exception:
            logging.exception("Generation failed; verified completed chunks can be reused after resolving the error")
            raise


if __name__ == "__main__":
    main()
