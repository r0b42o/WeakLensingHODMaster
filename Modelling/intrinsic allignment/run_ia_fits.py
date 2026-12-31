"""Reproducible, resumable per-lens exploratory IA chains."""

import argparse
import hashlib
import json
import os
import tempfile
from multiprocessing import Pool
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import emcee
import numpy as np

import ia_workflow as ia

POSTERIOR = None


def lnprob(theta):
    if POSTERIOR is None:
        raise RuntimeError("Posterior ist nicht initialisiert.")
    return POSTERIOR(theta)


def save(path, chain, logp, state, job, manifest_hash):
    random_state = state.random_state
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".npz",
                                     delete=False) as handle:
        tmp = Path(handle.name)
        try:
            np.savez(handle, chain=chain, lnprob=logp, job=json.dumps(job, sort_keys=True),
                     manifest_hash=manifest_hash, random_name=random_state[0],
                     random_keys=random_state[1], random_pos=random_state[2],
                     random_has_gauss=random_state[3], random_cached_gaussian=random_state[4])
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run(name):
    global POSTERIOR
    manifest_path = ia.RESULTS / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = ia.sha256(manifest_path)
    for path, digest in manifest["file_hashes"].items():
        if ia.sha256(path) != digest:
            raise RuntimeError(f"Fit-Eingabe verändert: {path}")
    found = [job for job in manifest["jobs"] if ia.job_name(job) == name]
    if len(found) != 1:
        raise ValueError(f"Unbekannter Fit: {name}")
    job = found[0]
    data, theory, space = ia.build(job["lens"], job["sample"], job["scale_cut"])
    POSTERIOR = ia.IAPosterior(data, theory, space, job["free_ia"])
    ndim = space.ndim + int(job["free_ia"])
    nwalkers, nsteps = manifest["nwalkers"], manifest["nsteps"]
    path = ia.RESULTS / "chains" / f"{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            chain, logp = previous["chain"], previous["lnprob"]
            if (str(previous["manifest_hash"]) != manifest_hash
                    or json.loads(str(previous["job"])) != job
                    or chain.shape[1:] != (nwalkers, ndim) or logp.shape != chain.shape[:2]):
                raise ValueError(f"Checkpoint passt nicht: {path}")
            random_state = (str(previous["random_name"]), previous["random_keys"],
                            int(previous["random_pos"]), int(previous["random_has_gauss"]),
                            float(previous["random_cached_gaussian"]))
            state = emcee.State(chain[-1], log_prob=logp[-1], random_state=random_state)
        print(f"{name}: Fortsetzen bei {len(chain)}", flush=True)
    else:
        flat, logp_base = ia.baseline_samples(job["lens"])
        start = flat[np.argmax(logp_base)]
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
        rng = np.random.default_rng(seed)
        positions = start + 1e-3 * (space.hi - space.lo) * rng.standard_normal((nwalkers, space.ndim))
        positions = np.clip(positions, space.lo + 1e-9, space.hi - 1e-9)
        if job["free_ia"]:
            positions = np.column_stack((positions, rng.normal(0.0, 0.1, nwalkers)))
        state = emcee.State(positions, random_state=np.random.RandomState(seed).get_state())
        chain = np.empty((0, nwalkers, ndim))
        logp = np.empty((0, nwalkers))
    if len(chain) > nsteps:
        raise ValueError("Checkpoint enthält zu viele Schritte.")
    print(f"{name}: {data.n} Datenpunkte, {data.combos}", flush=True)
    with Pool(manifest["workers_per_fit"]) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, lnprob, pool=pool,
            moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
        while len(chain) < nsteps:
            state = sampler.run_mcmc(state, min(100, nsteps - len(chain)), progress=False)
            chain = np.concatenate((chain, sampler.get_chain()))
            logp = np.concatenate((logp, sampler.get_log_prob()))
            sampler.reset()
            save(path, chain, logp, state, job, manifest_hash)
            print(f"{name}: {len(chain)}/{nsteps}, max lnP={np.max(logp):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run(parser.parse_args().job)
