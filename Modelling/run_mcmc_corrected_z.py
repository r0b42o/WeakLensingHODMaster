"""MCMC for one lens bin using immutable correctedZ inputs and checkpoints."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import emcee
import numpy as np
from scipy.optimize import minimize

import corrected_z_model as corrected

_POSTERIOR = None


def lnprob(parameters):
    if _POSTERIOR is None:
        raise RuntimeError("Posterior ist nicht initialisiert.")
    return _POSTERIOR(parameters)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_snapshot():
    manifest_path = corrected.RUN / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path, digest in manifest["inputs_sha256"].items():
        if sha256(corrected.SNAPSHOT / path) != digest:
            raise RuntimeError(f"Fit-Eingabe verändert: {path}")
    for name in ("g2l_nn.py", "corrected_z_model.py", "run_mcmc_corrected_z.py"):
        if sha256(Path(__file__).with_name(name)) != manifest["inputs_sha256"][f"Modelling/{name}"]:
            raise RuntimeError(f"Aktueller Code weicht vom Fit-Snapshot ab: {name}")
    return manifest, sha256(manifest_path)


def save_checkpoint(path, chain, log_prob, state, space, combos, lens, manifest_hash):
    random_state = state.random_state
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".npz",
                                     delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez(file, chain=chain, lnprob=log_prob, names=np.array(space.names),
                     labels=np.array(space.labels), lo=space.lo, hi=space.hi,
                     combos=np.array([f"{a}|{b}" for a, b in combos]), lens=np.array(lens),
                     manifest_hash=np.array(manifest_hash), random_name=np.array(random_state[0]),
                     random_keys=random_state[1], random_pos=np.array(random_state[2]),
                     random_has_gauss=np.array(random_state[3]),
                     random_cached_gaussian=np.array(random_state[4]))
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    global _POSTERIOR
    parser = argparse.ArgumentParser()
    parser.add_argument("--lens", required=True)
    args = parser.parse_args()
    manifest, manifest_hash = check_snapshot()
    if args.lens not in manifest["lenses"]:
        raise ValueError(f"Unbekannter Linsen-Bin: {args.lens}")
    nwalkers, nsteps = manifest["nwalkers"], manifest["nsteps"]
    workers, seed = manifest["workers_per_lens"], manifest["seed"]
    data, theory, space, posterior = corrected.build(lens=args.lens)
    _POSTERIOR = posterior
    expected = manifest["lenses"][args.lens]
    if (data.n != expected["n_data"] or [list(c) for c in data.combos] != expected["combos"]
            or space.names != expected["parameter_names"]):
        raise ValueError(f"Fitdaten stimmen nicht mit Manifest überein: {args.lens}")
    path = corrected.RUN / f"chain_lens_{args.lens}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            chain = previous["chain"]
            log_prob = previous["lnprob"]
            if (str(previous["manifest_hash"]) != manifest_hash or str(previous["lens"]) != args.lens
                    or previous["names"].tolist() != space.names
                    or previous["combos"].tolist() != [f"{a}|{b}" for a, b in data.combos]
                    or chain.shape[1:] != (nwalkers, space.ndim)
                    or log_prob.shape != chain.shape[:2]):
                raise ValueError(f"Checkpoint passt nicht zum Fit: {path}")
            random_state = (str(previous["random_name"]), previous["random_keys"],
                            int(previous["random_pos"]), int(previous["random_has_gauss"]),
                            float(previous["random_cached_gaussian"]))
            state = emcee.State(chain[-1], log_prob=log_prob[-1], random_state=random_state)
        print(f"Fortsetzen bei Schritt {len(chain)}", flush=True)
    else:
        def neg(x):
            value = posterior(x)
            return -value if np.isfinite(value) else 1e30
        start = time.monotonic()
        fit = minimize(neg, space.fiducial(), method="Powell",
                       options=dict(maxiter=20000, xtol=1e-3, ftol=1e-6))
        if not fit.success or not np.isfinite(posterior(fit.x)):
            raise RuntimeError(f"Initiale Powell-Optimierung fehlgeschlagen: {fit.message}")
        rng = np.random.default_rng(seed)
        positions = fit.x + 1e-3 * (space.hi - space.lo) * rng.standard_normal((nwalkers, space.ndim))
        positions = np.clip(positions, space.lo + 1e-9, space.hi - 1e-9)
        state = emcee.State(positions, random_state=np.random.RandomState(seed).get_state())
        chain = np.empty((0, nwalkers, space.ndim))
        log_prob = np.empty((0, nwalkers))
        print(f"Initialisierung: {time.monotonic() - start:.1f}s", flush=True)
    if len(chain) > nsteps:
        raise ValueError("Checkpoint enthält mehr Schritte als vorgesehen.")
    with Pool(workers) as pool:
        sampler = emcee.EnsembleSampler(
            nwalkers, space.ndim, lnprob, pool=pool,
            moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)],
        )
        while len(chain) < nsteps:
            state = sampler.run_mcmc(state, min(50, nsteps - len(chain)), progress=False)
            chain = np.concatenate((chain, sampler.get_chain()))
            log_prob = np.concatenate((log_prob, sampler.get_log_prob()))
            sampler.reset()
            save_checkpoint(path, chain, log_prob, state, space, data.combos, args.lens, manifest_hash)
            print(f"{args.lens}: {len(chain)}/{nsteps}, max lnP={log_prob.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
