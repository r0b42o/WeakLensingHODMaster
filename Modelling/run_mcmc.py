"""MCMC fuer einen Lens-Bin (5 Kosmologie- + 5 HOD-Parameter) mit Winkelgrenzen aus G2L/theta_cuts.json.

Aufruf (Env MA):
    python run_mcmc.py --lens LRG_0.6-0.8 --nsteps 15000 --nproc 20
Ohne --lens werden alle Lens-Bins gemeinsam gefittet (30 Parameter).
Fortsetzen: gleicher Befehl, vorhandene --out wird weitergefuehrt.
"""
import argparse, os, sys, tempfile, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2l_nn as g
import emcee

ap = argparse.ArgumentParser()
ap.add_argument("--lens", default=None, help="Lens-Bin, z. B. LRG_0.6-0.8")
ap.add_argument("--out", default=None, help="Standard: chain_lens_<lens>.npz")
ap.add_argument("--nwalkers", type=int, default=40)
ap.add_argument("--nsteps", type=int, default=15000)
ap.add_argument("--nproc", type=int, default=16)
ap.add_argument("--checkpoint", type=int, default=50)
ap.add_argument("--theta-min", type=float, default=None)
ap.add_argument("--theta-max", type=float, default=None)
ap.add_argument("--no-opt", action="store_true")
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
if args.out is None:
    args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"chain_lens_{args.lens}.npz" if args.lens else "chain_all.npz")

data, theory, space, post = g.build(args.theta_min, args.theta_max, lens=args.lens)


def lnprob(x):
    return post(x)

nd = space.ndim
rng = np.random.default_rng(args.seed)
print(f"{len(data.combos)} Kombinationen, {data.n} Datenpunkte, {nd} Parameter", flush=True)


def neg(x):
    lp = post(x)
    return 1e30 if not np.isfinite(lp) else -lp


def init_walkers():
    x0 = space.fiducial()
    if not args.no_opt:
        t = time.time()
        res = minimize(neg, x0, method="Powell", options=dict(maxiter=20000, xtol=1e-3, ftol=1e-6))
        x0 = res.x
        print(f"Optimierung: chi2={2*res.fun:.1f}, {time.time()-t:.0f}s", flush=True)
    scale = 1e-3 * (space.hi - space.lo)
    p0 = x0 + scale * rng.standard_normal((args.nwalkers, nd))
    return np.clip(p0, space.lo + 1e-9, space.hi - 1e-9)


def save_checkpoint(path, chain, lnp):
    directory = os.path.dirname(os.path.abspath(path))
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".mcmc-", suffix=".npz",
                                     delete=False) as tmp:
        temp_path = tmp.name
        try:
            np.savez(tmp, chain=chain, lnprob=lnp, names=np.array(space.names),
                     labels=np.array(space.labels), lo=space.lo, hi=space.hi,
                     combos=np.array([f"{a}|{b}" for a, b in data.combos]),
                     lens=np.array(args.lens or ""))
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(temp_path)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    done = 0
    chain = np.zeros((0, args.nwalkers, nd))
    lnp = np.zeros((0, args.nwalkers))
    if os.path.exists(args.out):
        old = np.load(args.out, allow_pickle=True)
        chain, lnp = old["chain"], old["lnprob"]
        done = chain.shape[0]
        p0 = chain[-1]
        print(f"Fortsetzen ab Schritt {done}", flush=True)
    else:
        p0 = init_walkers()

    with Pool(args.nproc) as pool:
        sampler = emcee.EnsembleSampler(args.nwalkers, nd, lnprob, pool=pool,
                                        moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
        state = p0
        t0 = time.time()
        while done < args.nsteps:
            n = min(args.checkpoint, args.nsteps - done)
            state = sampler.run_mcmc(state, n, progress=False)
            chain = np.concatenate([chain, sampler.get_chain()])
            lnp = np.concatenate([lnp, sampler.get_log_prob()])
            sampler.reset()
            done += n
            save_checkpoint(args.out, chain, lnp)
            best = lnp.max()
            print(f"Schritt {done}/{args.nsteps}  max lnP={best:.1f}  "
                  f"{(time.time()-t0)/(n and 1):.0f}s seit Start", flush=True)


if __name__ == "__main__":
    main()
