"""Reproduce the figures and numerical tables for the lensing report."""

import base64
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/rhoffmann/MA")
HERE = Path(__file__).resolve().parent
FIG = HERE / "abbildungen"
ORIGINAL = ROOT / "Modelling/mcmc_runs/20261227_current_legacy_nn"
CORRECTED = ROOT / "correctedZ/mcmc"
IA = ROOT / "Modelling/intrinsic allignment"
OVERLAP = ROOT / "correctedZ/overlap10"
LENSES = ["BGS_0.1-0.2", "BGS_0.2-0.3", "BGS_0.3-0.4",
          "LRG_0.4-0.6", "LRG_0.6-0.8"]
NAMES = ["BGS 0.1--0.2", "BGS 0.2--0.3", "BGS 0.3--0.4",
         "LRG 0.4--0.6", "LRG 0.6--0.8"]


def extract(notebook, cell, indices, names):
    data = json.loads((ROOT / notebook).read_text())
    images = [out["data"]["image/png"] for out in data["cells"][cell].get("outputs", [])
              if "image/png" in out.get("data", {})]
    if len(indices) != len(names):
        raise ValueError(f"Unpassende Abbildungsnamen: {notebook}")
    for index, name in zip(indices, names):
        image = images[index]
        (FIG / f"{name}.png").write_bytes(
            base64.b64decode("".join(image) if isinstance(image, list) else image))


def stats(path):
    with np.load(path, allow_pickle=False) as data:
        chain = data["chain"]
        if chain.shape[0] != 15000 or chain.shape[1] != 40:
            raise ValueError(f"Unvollständige Kette: {path}, {chain.shape}")
        post = chain[7500:]
        flat = post.reshape(-1, post.shape[-1])
        omega = flat[:, 0] + flat[:, 1]
        result = {
            "sigma8": np.percentile(flat[:, 3], [16, 50, 84]),
            "S8": np.percentile(flat[:, 3] * np.sqrt(omega / 0.3), [16, 50, 84]),
            "tau": float(len(post) / np.max(emcee.autocorr.integrated_time(post, quiet=True, tol=0))),
            "hod": [np.percentile(flat[:, i], [16, 50, 84]) for i in range(5, 10)],
        }
        if flat.shape[1] == 11:
            result["AIA"] = np.percentile(flat[:, -1], [16, 50, 84])
        return result


def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def verify_inputs(run):
        manifest = json.loads((run / "manifest.json").read_text())
        for path, digest in manifest["inputs_sha256"].items():
            if sha256(run / "inputs" / path) != digest:
                raise RuntimeError(f"Referenzeingabe verändert: {run / 'inputs' / path}")
        for lens in LENSES:
            info = manifest["lenses"][lens]
            with np.load(run / f"chain_lens_{lens}.npz", allow_pickle=False) as saved:
                combos = [f"{a}|{b}" for a, b in info["combos"]]
                if (saved["chain"].shape != (manifest["nsteps"], manifest["nwalkers"], 10)
                        or saved["lnprob"].shape != (manifest["nsteps"], manifest["nwalkers"])
                        or saved["combos"].tolist() != combos or str(saved["lens"]) != lens
                        or saved["names"].tolist() != info["parameter_names"]):
                    raise RuntimeError(f"Kettenmetadaten stimmen nicht: {run}, {lens}")
                if "manifest_hash" in saved and str(saved["manifest_hash"]) != sha256(run / "manifest.json"):
                    raise RuntimeError(f"Manifest stimmt nicht: {run}, {lens}")
        return manifest


def verify_ia_chain(path, lens, ia_hash, free_ia):
        with np.load(path, allow_pickle=False) as saved:
            job = json.loads(str(saved["job"]))
            expected = {"lens": lens, "sample": "full" if free_ia else "cut",
                        "free_ia": free_ia, "scale_cut": False}
            if (job != expected or str(saved["manifest_hash"]) != ia_hash
                    or saved["chain"].shape != (15000, 40, 11 if free_ia else 10)
                    or saved["lnprob"].shape != (15000, 40)):
                raise RuntimeError(f"IA-Fit stimmt nicht mit seinem Manifest überein: {path}")


def fmt(interval):
    lo, mid, hi = interval
    return rf"${mid:.3f}^{{+{hi-mid:.3f}}}_{{-{mid-lo:.3f}}}$"


def plot_parameters(original, corrected, cut):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    colors = ("#4c78a8", "#e45756", "#3a956a")
    for ax, quantity, label in zip(axes, ("sigma8", "S8"), (r"$\sigma_8$", r"$S_8$")):
        for i, lens in enumerate(LENSES):
            for offset, values, color, name in zip(
                    (0.18, 0, -0.18), (original, corrected, cut), colors,
                    (r"$Z_B$-Referenz", "correctedZ", "correctedZ + 10%")):
                if lens not in values:
                    continue
                low, median, high = values[lens][quantity]
                ax.errorbar(median, i + offset, xerr=[[median-low], [high-median]],
                            marker="o", markersize=4, color=color, capsize=2, lw=1.1,
                            label=name if i == 0 else None)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(LENSES)), [name.replace("--", "–") for name in NAMES])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8)
    fig.savefig(FIG / "posterior_vergleich.pdf")
    plt.close(fig)


def make_tables(original, corrected, ia_full, cut, overlap):
    text = [
        r"\begin{tabular}{lcc}",
        r"\toprule Lens-Bin & $Z_B$-Referenz & correctedZ \\",
        r"\midrule",
    ]
    for lens, name in zip(LENSES, NAMES):
        text.append(f"{name} & {fmt(original[lens]['sigma8'])} & {fmt(corrected[lens]['sigma8'])} " + r"\\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_sigma.tex").write_text("\n".join(text) + "\n")

    text = [r"\begin{tabular}{lccc}", r"\toprule Lens-Bin & $A_{\rm IA}$ & $\sigma_8$ & $N/\tau_{\max}$ \\",
            r"\midrule"]
    for lens, name in zip(LENSES, NAMES):
        fit = ia_full[lens]
        text.append(f"{name} & {fmt(fit['AIA'])} & {fmt(fit['sigma8'])} & {fit['tau']:.1f} " + r"\\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_ia.tex").write_text("\n".join(text) + "\n")

    text = [r"\begin{tabular}{lccc}", r"\toprule Lens-Bin & correctedZ & 10\%-Auswahl & $N/\tau_{\max}$ (Cut) \\",
            r"\midrule"]
    for lens, name in zip(LENSES, NAMES):
        if lens in cut:
            value, tau = fmt(cut[lens]["sigma8"]), f"{cut[lens]['tau']:.1f}"
        else:
            value, tau = r"\emph{läuft}", "--"
        text.append(f"{name} & {fmt(corrected[lens]['sigma8'])} & {value} & {tau} " + r"\\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_overlap_fit.tex").write_text("\n".join(text) + "\n")

    text = [r"\begin{tabular}{lrrrrr}", r"\toprule Lens-Bin & S2 & S3 & S4 & S5 & S6 \\",
            r"\midrule"]
    for lens, name in zip(LENSES, NAMES):
        rows = {r["source"]: r for r in overlap["selection"][lens]}
        vals = []
        for source in range(2, 7):
            if source not in rows:
                vals.append("--")
            else:
                row = rows[source]
                value = f"{100 * row['foreground_probability']:.1f}"
                vals.append(value if row["keep"] else r"\textbf{" + value + "}")
        text.append(name + " & " + " & ".join(vals) + r" \\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_overlap.tex").write_text("\n".join(text) + "\n")

    text = [r"\begin{tabular}{lrrr}", r"\toprule Lens-Bin & $Z_B$ & correctedZ & IA frei \\",
            r"\midrule"]
    for lens, name in zip(LENSES, NAMES):
        text.append(f"{name} & {original[lens]['tau']:.1f} & {corrected[lens]['tau']:.1f}"
                    f" & {ia_full[lens]['tau']:.1f} " + r"\\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_konvergenz.tex").write_text("\n".join(text) + "\n")

    text = [r"\begin{tabular}{lccccc}",
            r"\toprule Lens-Bin & $\alpha$ & $\sigma$ & $\log_{10}M_{\rm th}$"
            r" & $\log_{10}M'$ & $\beta$ \\",
            r"\midrule"]
    for lens, name in zip(LENSES, NAMES):
        text.append(name + " & " + " & ".join(fmt(v) for v in corrected[lens]["hod"]) + r" \\")
    text += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tabelle_hod.tex").write_text("\n".join(text) + "\n")

    text = ("Bei BGS 0.3--0.4 verändert sich der $\\sigma_8$-Median von "
            f"{corrected[LENSES[2]]['sigma8'][1]:.3f} auf {cut[LENSES[2]]['sigma8'][1]:.3f}; "
            "bei LRG 0.4--0.6 von "
            f"{corrected[LENSES[3]]['sigma8'][1]:.3f} auf {cut[LENSES[3]]['sigma8'][1]:.3f}. "
            "Beim letzteren Cut-Fit ist die Konvergenzdiagnostik schwach. ")
    if LENSES[-1] in cut:
        before, after = corrected[LENSES[-1]], cut[LENSES[-1]]
        text += ("Für LRG 0.6--0.8 ergibt die neue S6-Kette "
                 f"$\\sigma_8={fmt(after['sigma8']).strip('$')}$ statt "
                 f"${fmt(before['sigma8']).strip('$')}$ für die Referenz; "
                 f"$N/\\tau_{{\\max}}={after['tau']:.1f}$. "
                 "Der Schnitt verändert die Auswahl und nicht nur einen Modellparameter. "
                 "Die beiden Posterioren stammen aus denselben Daten und sind nicht unabhängig.")
    else:
        text += ("Der neue LRG-0.6--0.8-Fit läuft noch; seine Ergebnisse werden erst nach "
                 "vollständigem Abschluss und erfolgreicher Vergleichsauswertung ergänzt.")
    (HERE / "interpretation_overlap.tex").write_text(text + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    verify_inputs(ORIGINAL)
    verify_inputs(CORRECTED)
    ia_manifest_path = IA / "results/manifest.json"
    ia_manifest = json.loads(ia_manifest_path.read_text())
    for path, digest in ia_manifest["file_hashes"].items():
        if sha256(path) != digest:
            raise RuntimeError(f"Eingabe des IA-Laufs verändert: {path}")
    ia_hash = sha256(ia_manifest_path)
    extract("G2L/G2LShearProfile_correctedZ.ipynb", 29, [0], ["footprint"])
    extract("G2L/G2LShearProfile_correctedZ.ipynb", 77, [0, 1], ["random_bgs", "random_lrg"])
    extract("G2L/G2LShearProfile_correctedZ.ipynb", 82, [5], ["kreuz_bgs"])
    extract("G2L/G2LShearProfile_correctedZ.ipynb", 88, [0], ["boost"])
    extract("G2L/G2LShearProfile_correctedZ.ipynb", 93, [2, 5], ["cov_bgs", "cov_lrg"])
    extract("Modelling/KiDZ_RedshiftComparison.ipynb", 7, [0], ["kidz_nz"])
    extract("Modelling/intrinsic allignment/01_IA_Diagnostik.ipynb", 5, [0], ["lens_source_nz"])
    extract("Modelling/G2LTheory_correctedZ.ipynb", 12, [0, 2, 3], ["nn_bgs_low", "nn_bgs_high", "nn_lrg_low"])
    extract("Modelling/Compare/CompareG2L.ipynb", 11, list(range(5)),
            [f"fit_alt_{i}" for i in range(5)])
    extract("Modelling/Compare/CompareG2L_correctedZ.ipynb", 11, list(range(5)),
            [f"fit_kidz_{i}" for i in range(5)])
    extract("Modelling/intrinsic allignment/01_IA_Diagnostik.ipynb", 7, [2, 3, 4],
            ["ia_profil_bgs", "ia_profil_lrg_low", "ia_profil_lrg_high"])
    extract("Modelling/intrinsic allignment/02_IA_Fitvergleich.ipynb", 9, [1, 3, 5, 7, 9],
            [f"ia_corner_{i}" for i in range(5)])

    overlap = json.loads((OVERLAP / "manifest.json").read_text())
    original, corrected, ia_full, cut = {}, {}, {}, {}
    for lens in LENSES:
        original[lens] = stats(ORIGINAL / f"chain_lens_{lens}.npz")
        corrected[lens] = stats(CORRECTED / f"chain_lens_{lens}.npz")
        ia_path = IA / "results/chains" / f"{lens}__full__freeIA__originalscale.npz"
        verify_ia_chain(ia_path, lens, ia_hash, free_ia=True)
        ia_full[lens] = stats(ia_path)
        source = overlap["sources"][lens]
        if source["kind"] == "baseline":
            cut[lens] = corrected[lens]
        elif source["kind"] == "existing_noIA":
            verify_ia_chain(Path(source["path"]), lens, ia_hash, free_ia=False)
            cut[lens] = stats(Path(source["path"]))
        elif (OVERLAP / "comparison.json").exists():
            comparison = json.loads((OVERLAP / "comparison.json").read_text())
            if comparison["threshold"] != 0.10 or comparison["selection"] != overlap["selection"]:
                raise RuntimeError("10%-Vergleich stimmt nicht mit seinem Manifest überein.")
            with np.load(source["path"], allow_pickle=False) as saved:
                if (saved["chain"].shape != (15000, 40, 10)
                        or str(saved["manifest_hash"]) != sha256(OVERLAP / "manifest.json")):
                    raise RuntimeError("Neue 10%-Kette ist unvollständig oder hat falsches Manifest.")
            entry = comparison["lenses"][lens]["cut"]
            cut[lens] = {"sigma8": np.array(entry["quantiles_16_50_84"]["sigma8"]),
                         "S8": np.array(entry["quantiles_16_50_84"]["S8"]),
                         "tau": entry["n_over_max_tau"]}

    make_tables(original, corrected, ia_full, cut, overlap)
    plot_parameters(original, corrected, cut)
    done = len(cut) == len(LENSES)
    (HERE / "status.tex").write_text(
        r"\newcommand{\fitstatus}{abgeschlossen}" + "\n" if done else
        r"\newcommand{\fitstatus}{noch laufend, letzter 10\%-Fit ausstehend}" + "\n")
    (HERE / "status.json").write_text(json.dumps({"complete": done}, indent=2) + "\n")
    print("10%-Vergleich vollständig:", done)


if __name__ == "__main__":
    main()
