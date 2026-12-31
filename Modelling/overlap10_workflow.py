"""Compare correctedZ constraints with P(z_source <= z_lens) <= 0.10.

Run with the reference MA environment: prepare, fit, then report.
The original correctedZ selection and existing chains are never modified.
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import emcee
import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "intrinsic allignment"))
import ia_workflow as ia
import run_ia_fits as ia_runner

OUTPUT = ia.ROOT / "correctedZ/overlap10"
LIMIT = 0.10
NEW_LENS = "LRG_0.6-0.8"


def selection(base):
    z, lenses, sources = ia.g.load_nz(ia.SNAPSHOT / "Tomobins", zmax=5.0, nz=5001)
    cdfs = {source: cumulative_trapezoid(density, z, initial=0)
            for source, density in sources.items()}
    result = {}
    for lens, info in base["lenses"].items():
        rows = []
        for _, source in info["combos"]:
            probability = float(np.trapezoid(lenses[lens] * cdfs[source], z))
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Ungültige Vordergrundwahrscheinlichkeit: {lens}, S{source}")
            rows.append({"source": source, "foreground_probability": probability,
                         "keep": probability <= LIMIT})
        if not any(row["keep"] for row in rows):
            raise ValueError(f"Keine Kombination nach dem 10%-Cut: {lens}")
        result[lens] = rows
    return result


def build(lens, rows):
    original, old_theory, space, _ = ia.corrected.build(lens=lens)
    keep = {(lens, row["source"]) for row in rows if row["keep"]}
    if not keep or not keep.issubset(set(original.combos)):
        raise ValueError(f"Ungültige Auswahl für {lens}: {keep}")
    z, lenses, _ = ia.g.load_nz(ia.SNAPSHOT / "Tomobins", zmax=5.0, nz=5001)
    data = ia.SubsetData(original, keep, ia.weighted_median(z, lenses[lens]))
    theory = ia.g.G2LTheory(data.combos, data.theta, old_theory.zs, old_theory.n_lenses,
                            old_theory.n_sources, emulator=old_theory.emu)
    return data, theory, space


def prepare():
    base = ia.verify_baseline()
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "pyccl": ia.g.ccl.__version__,
                "emcee": emcee.__version__}
    if versions != base["versions"]:
        raise RuntimeError(f"Bibliotheksversionen weichen vom Referenzlauf ab: {versions}")
    ia_manifest_path = ia.RESULTS / "manifest.json"
    ia_manifest = json.loads(ia_manifest_path.read_text())
    if (ia_manifest["nsteps"] != base["nsteps"] or
            ia_manifest["nwalkers"] != base["nwalkers"] or ia_manifest["versions"] != versions):
        raise RuntimeError("Die Einstellungen der vorhandenen IA-freien Fits stimmen nicht überein.")
    for path, digest in ia_manifest["file_hashes"].items():
        if ia.sha256(path) != digest:
            raise RuntimeError(f"Eingabe des vorhandenen Fits verändert: {path}")
    selected = selection(base)
    median_rows = ia.selections(base)
    sources = {}
    input_files = [Path(__file__), ia.BASE_RUN / "manifest.json", ia_manifest_path]
    for lens, rows in selected.items():
        keep = {row["source"] for row in rows if row["keep"]}
        all_sources = {row["source"] for row in rows}
        if keep == all_sources:
            sources[lens] = {"kind": "baseline", "path": str(ia.BASE_RUN / f"chain_lens_{lens}.npz")}
        elif lens != NEW_LENS:
            median_keep = {r["source"] for r in median_rows if r["lens"] == lens and r["keep"]}
            if keep != median_keep:
                raise RuntimeError(f"Vorhandener Fit hat nicht die 10%-Auswahl: {lens}")
            job = {"lens": lens, "sample": "cut", "free_ia": False, "scale_cut": False}
            chain = ia.RESULTS / "chains" / f"{ia.job_name(job)}.npz"
            with np.load(chain, allow_pickle=False) as saved:
                if (str(saved["manifest_hash"]) != ia.sha256(ia_manifest_path)
                        or json.loads(str(saved["job"])) != job
                        or saved["chain"].shape != (base["nsteps"], base["nwalkers"], 10)
                        or saved["lnprob"].shape != (base["nsteps"], base["nwalkers"])):
                    raise RuntimeError(f"Vorhandene Kette passt nicht: {chain}")
            sources[lens] = {"kind": "existing_noIA", "path": str(chain)}
        else:
            sources[lens] = {"kind": "new", "path": str(OUTPUT / f"chain_lens_{lens}.npz")}
        if sources[lens]["kind"] != "new":
            input_files.append(Path(sources[lens]["path"]))
    input_files += [ia.BASE_RUN / f"chain_lens_{lens}.npz" for lens in base["lenses"]]
    input_files += [ia.SNAPSHOT / path for path in base["inputs_sha256"]]
    input_files += [Path(ia.__file__), Path(ia_runner.__file__)]
    manifest = {
        "description": "Foreground probability cut using independent global KiDZ/DESI n(z); A_IA=0",
        "threshold": LIMIT, "selection": selected, "sources": sources,
        "nsteps": base["nsteps"], "nwalkers": base["nwalkers"],
        "workers": base["workers_per_lens"], "versions": versions,
        "file_hashes": {str(path): ia.sha256(path) for path in sorted(set(input_files))},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError("Manifest oder Eingaben verändert; vorhandene Ergebnisse bleiben erhalten.")
    else:
        with path.open("x") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return manifest


def fit(manifest):
    global POSTERIOR
    lens = NEW_LENS
    data, theory, space = build(lens, manifest["selection"][lens])
    POSTERIOR = ia.IAPosterior(data, theory, space, free_ia=False)
    nwalkers, nsteps = manifest["nwalkers"], manifest["nsteps"]
    path = Path(manifest["sources"][lens]["path"])
    job = {"lens": lens, "selection": "foreground_probability <= 0.10", "free_ia": False}
    manifest_hash = ia.sha256(OUTPUT / "manifest.json")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            chain, logp = saved["chain"], saved["lnprob"]
            if (str(saved["manifest_hash"]) != manifest_hash or json.loads(str(saved["job"])) != job
                    or chain.shape[1:] != (nwalkers, space.ndim) or logp.shape != chain.shape[:2]
                    or len(chain) == 0):
                raise ValueError(f"Checkpoint passt nicht: {path}")
            random_state = (str(saved["random_name"]), saved["random_keys"],
                            int(saved["random_pos"]), int(saved["random_has_gauss"]),
                            float(saved["random_cached_gaussian"]))
            state = emcee.State(chain[-1], log_prob=logp[-1], random_state=random_state)
    else:
        flat, logp_base = ia.baseline_samples(lens)
        start = flat[np.argmax(logp_base)]
        rng = np.random.default_rng(1)
        positions = start + 1e-3 * (space.hi - space.lo) * rng.standard_normal((nwalkers, space.ndim))
        positions = np.clip(positions, space.lo + 1e-9, space.hi - 1e-9)
        state = emcee.State(positions, random_state=np.random.RandomState(1).get_state())
        chain = np.empty((0, nwalkers, space.ndim))
        logp = np.empty((0, nwalkers))
    if len(chain) > nsteps:
        raise ValueError("Checkpoint enthält zu viele Schritte.")
    print(f"{lens}: {data.n} Datenpunkte, {data.combos}, Schritt {len(chain)}/{nsteps}", flush=True)
    from multiprocessing import Pool
    with Pool(manifest["workers"]) as pool:
        sampler = emcee.EnsembleSampler(nwalkers, space.ndim, lnprob, pool=pool,
                                        moves=[(emcee.moves.DEMove(), 0.8),
                                               (emcee.moves.DESnookerMove(), 0.2)])
        while len(chain) < nsteps:
            state = sampler.run_mcmc(state, min(100, nsteps - len(chain)), progress=False)
            chain = np.concatenate((chain, sampler.get_chain()))
            logp = np.concatenate((logp, sampler.get_log_prob()))
            sampler.reset()
            ia_runner.save(path, chain, logp, state, job, manifest_hash)
            print(f"{lens}: {len(chain)}/{nsteps}, max lnP={np.max(logp):.3f}", flush=True)


POSTERIOR = None


def lnprob(theta):
    if POSTERIOR is None:
        raise RuntimeError("Posterior ist nicht initialisiert.")
    return POSTERIOR(theta)


def summarize(chain):
    post = chain[len(chain) // 2:]
    flat = post.reshape(-1, post.shape[-1])
    tau = emcee.autocorr.integrated_time(post, quiet=True, tol=0)
    n_over_tau = float(len(post) / np.max(tau))
    omega_m = flat[:, 0] + flat[:, 1]
    quantities = {"sigma8": flat[:, 3], "Omega_m": omega_m,
                  "S8": flat[:, 3] * np.sqrt(omega_m / 0.3)}
    return {"quantiles_16_50_84": {name: np.percentile(value, [16, 50, 84]).tolist()
                                  for name, value in quantities.items()},
            "n_over_max_tau": n_over_tau,
            "warning": "N/tau < 50; Konvergenz nicht gesichert" if n_over_tau < 50 else
                       "N/tau >= 50 ist kein Konvergenzbeweis"}


def report(manifest):
    result = {"threshold": LIMIT, "selection": manifest["selection"], "lenses": {}}
    manifest_hash = ia.sha256(OUTPUT / "manifest.json")
    for lens, source in manifest["sources"].items():
        base_path = ia.BASE_RUN / f"chain_lens_{lens}.npz"
        cut_path = Path(source["path"])
        with np.load(base_path, allow_pickle=False) as base, np.load(cut_path, allow_pickle=False) as cut:
            if (cut["chain"].shape != (manifest["nsteps"], manifest["nwalkers"], 10)
                    or cut["lnprob"].shape != (manifest["nsteps"], manifest["nwalkers"])):
                raise RuntimeError(f"Kette unvollständig: {cut_path}")
            if source["kind"] == "new" and str(cut["manifest_hash"]) != manifest_hash:
                raise RuntimeError(f"Manifest der neuen Kette stimmt nicht: {cut_path}")
            result["lenses"][lens] = {"source": source["kind"],
                                       "baseline": summarize(base["chain"]),
                                       "cut": summarize(cut["chain"])}
        print(f"{lens}: {source['kind']}")
        for name in ("sigma8", "Omega_m", "S8"):
            before = result["lenses"][lens]["baseline"]["quantiles_16_50_84"][name]
            after = result["lenses"][lens]["cut"]["quantiles_16_50_84"][name]
            print(f"  {name}: Referenz {before}, 10%-Cut {after}")
        print(f"  N/tau Referenz/Cut: {result['lenses'][lens]['baseline']['n_over_max_tau']:.1f}"
              f"/{result['lenses'][lens]['cut']['n_over_max_tau']:.1f}")
    path = OUTPUT / "comparison.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Vergleich gespeichert: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "report"))
    args = parser.parse_args()
    manifest = prepare()
    if args.command == "fit":
        fit(manifest)
    elif args.command == "report":
        report(manifest)
    else:
        for lens, rows in manifest["selection"].items():
            print(f"{lens}: " + ", ".join(
                f"S{row['source']}={row['foreground_probability']:.4f}"
                f"{'' if row['keep'] else ' (ausgeschlossen)'}" for row in rows))
            print(f"  Fitquelle: {manifest['sources'][lens]['kind']}")
