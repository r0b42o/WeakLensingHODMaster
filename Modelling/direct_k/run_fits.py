"""MCMC for a frozen direct-k model; checkpoints are isolated and resumable."""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import emcee
import numpy as np

import direct_k_model as m

import run_mcmc_corrected_z as checkpoint

POST = None


def lnprob(x):
    if POST is None:
        raise RuntimeError("Posterior nicht initialisiert.")
    data, theory, space = POST
    prior = space.lnprior(x)
    if not np.isfinite(prior):
        return -np.inf
    model = theory.model_vector(x, space)
    if not np.all(np.isfinite(model)):
        raise ValueError("Nicht-endliche Modellvorhersage.")
    chi2 = data.chi2(model)
    if not np.isfinite(chi2):
        raise ValueError("Nicht-endliches Chi-Quadrat.")
    return prior - 0.5 * chi2


def main(sample, lens, results_dir, steps_this_run=None):
    global POST
    path = results_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    for file, digest in manifest["file_hashes"].items():
        if m.sha256(file) != digest:
            raise RuntimeError(f"Fit-Eingabe verändert: {file}")
    manifest_hash = m.sha256(path)
    data, theory, space, _ = m.build(sample, lens)
    expected = manifest["lenses"][sample][lens]
    if (data.n != expected["n_data"] or [list(c) for c in data.combos] != expected["combos"]
            or space.names != expected["parameter_names"]):
        raise ValueError("Messung oder Parameterauswahl passt nicht zum Manifest.")
    POST = (data, theory, space)
    nwalkers, nsteps = manifest["nwalkers"], manifest["nsteps"]
    out = results_dir / sample / f"chain_lens_{lens}.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as old:
            chain, logp = old["chain"], old["lnprob"]
            if (str(old["manifest_hash"]) != manifest_hash or str(old["lens"]) != lens
                    or old["names"].tolist() != space.names
                    or old["combos"].tolist() != [f"{a}|{b}" for a, b in data.combos]
                    or chain.shape[1:] != (nwalkers, space.ndim)
                    or logp.shape != chain.shape[:2]):
                raise ValueError(f"Checkpoint passt nicht: {out}")
            random = (str(old["random_name"]), old["random_keys"], int(old["random_pos"]),
                      int(old["random_has_gauss"]), float(old["random_cached_gaussian"]))
            state = emcee.State(chain[-1], log_prob=logp[-1], random_state=random)
        print(f"Fortsetzen: {len(chain)}", flush=True)
    else:
        old_path = m.BASE[sample] / f"chain_lens_{lens}.npz"
        with np.load(old_path, allow_pickle=False) as old:
            burn = len(old["chain"]) // 2
            flat = old["chain"][burn:].reshape(-1, space.ndim)
            prob = old["lnprob"][burn:].reshape(-1)
            x0 = flat[np.argmax(prob)]
        rng = np.random.default_rng(manifest["seed"])
        pos = x0 + 1e-3 * (space.hi - space.lo) * rng.standard_normal((nwalkers, space.ndim))
        pos = np.clip(pos, space.lo + 1e-9, space.hi - 1e-9)
        state = emcee.State(pos, random_state=np.random.RandomState(manifest["seed"]).get_state())
        chain = np.empty((0, nwalkers, space.ndim))
        logp = np.empty((0, nwalkers))
    if len(chain) > nsteps:
        raise ValueError("Zu viele Schritte im Checkpoint.")
    if steps_this_run is not None and steps_this_run < 1:
        raise ValueError("steps_this_run muss positiv sein.")
    target = nsteps if steps_this_run is None else min(nsteps, len(chain) + steps_this_run)
    checkpoint_steps = manifest["checkpoint_steps"]
    if checkpoint_steps < 1:
        raise ValueError("checkpoint_steps muss positiv sein.")
    with Pool(manifest["workers_per_fit"]) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, space.ndim, lnprob, pool=pool,
                                        moves=[(emcee.moves.DEMove(), .8),
                                               (emcee.moves.DESnookerMove(), .2)])
        while len(chain) < target:
            chunk = min(checkpoint_steps, target - len(chain))
            if not len(chain):
                chunk = min(chunk, 5)
            state = sampler.run_mcmc(state, chunk, progress=False)
            chain = np.concatenate((chain, sampler.get_chain()))
            logp = np.concatenate((logp, sampler.get_log_prob()))
            sampler.reset()
            checkpoint.save_checkpoint(out, chain, logp, state, space, data.combos, lens, manifest_hash)
            print(f"{sample} {lens}: {len(chain)}/{nsteps}, max lnP={logp.max():.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", choices=m.BASE, required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--results-dir", type=Path, default=m.HERE / "results")
    parser.add_argument("--steps-this-run", type=int)
    args = parser.parse_args()
    main(args.sample, args.lens, args.results_dir, args.steps_this_run)
