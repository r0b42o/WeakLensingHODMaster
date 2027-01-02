"""Create a reproducible posterior-point comparison with the direct halo model."""

import argparse
from pathlib import Path

import nbformat as nb


HERE = Path(__file__).resolve().parent


def main(new_chains=False):
    output = HERE / ("ValidateNewPosterior_directK.ipynb" if new_chains
                     else "ValidatePosterior_directK.ipynb")
    if output.exists():
        raise FileExistsError(f"Notebook bereits vorhanden: {output}")
    notebook = nb.v4.new_notebook(
        cells=[
            nb.v4.new_markdown_cell(r"""# Direct-k: Validierung an Posteriorpunkten

Für jeden der fünf Linsen-Bins und beide Redshift-Varianten werden zehn
zufällig ausgewählte gespeicherte Punkte aus der zweiten Hälfte der
**alten** MCMC-Kette verglichen. Die Ziehung ist reproduzierbar (Seed 20270101)
und ohne Zurücklegen innerhalb der jeweiligen Kette. Die Ketten können
autokorreliert sein; zehn Punkte beschreiben insbesondere die Randbereiche
nicht zuverlässig. Der unabhängige NN-Testsatz wird nicht verwendet.

An jedem Punkt wird das Direct-k-Signal mit dem direkt berechneten
Halomodell verglichen. Beide verwenden dieselben Parameter, n(z), Messungen,
Kovarianzen und Schnitte. $\Delta\chi^2_\mathrm{Modell} =
(\gamma_\mathrm{NN}-\gamma_\mathrm{Halo})^T C^{-1}
(\gamma_\mathrm{NN}-\gamma_\mathrm{Halo})$ misst den Modellabstand in
Einheiten der Datenkovarianz. Es ist weder die Differenz der Daten-$\chi^2$
noch ein formaler Nachweis eines Parameterbias. Zusätzlich wird die
vorzeichenbehaftete Differenz $\chi^2_\mathrm{NN}-\chi^2_\mathrm{Halo}$
angegeben. Emulatorfehler und KiDZ-Kalibrationsunsicherheit sind nicht in
der Kovarianz enthalten; IA bleibt wie im Referenzfit neutral.

Diese Prüfung betrifft die alten Posteriorverteilungen, nicht den noch
unbekannten Posterior des neuen NN. Sie ist eine begrenzte Sensitivitätsprüfung,
keine unabhängige Abschlussvalidierung und keine Garantie für unverzerrte Fits."""),
            nb.v4.new_code_cell("""\
import sys, json
from pathlib import Path
HERE = Path('/home/rhoffmann/MA/Modelling/direct_k')
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/home/rhoffmann/MA/G3LHalo_python')
import numpy as np
import matplotlib.pyplot as plt
import pyccl as ccl, g3lhalo
from scipy.linalg import cho_solve
import direct_k_model as dm
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

base = dm.verify_inputs()
rng = np.random.default_rng(20270101)
N = 10
print('NN-SHA256:', dm.sha256(HERE / 'trial11.npz'))
for sample in dm.BASE:
    print(sample, 'Manifest-SHA256:', dm.sha256(dm.BASE[sample] / 'manifest.json'))
"""),
            nb.v4.new_markdown_cell("""## Einzelne Posteriorpunkte

Die Punkte werden gleichgewichtet aus gespeicherten Schritten und Walkern
gezogen, nicht nach Einzelparametern unabhängig kombiniert. Die
Kettenpositionen und Eingabe-Hashes erlauben die Reproduktion."""),
            nb.v4.new_code_cell("""\
records = []
for sample in dm.BASE:
    for lens in base[sample]['lenses']:
        data, theory, space, _ = dm.build(sample, lens)
        path = dm.BASE[sample] / f'chain_lens_{lens}.npz'
        with np.load(path, allow_pickle=False) as f:
            chain = f['chain']
        burn = len(chain) // 2
        indices = rng.choice((len(chain)-burn)*chain.shape[1], size=N, replace=False)
        print(f'\\\\n{sample} {lens}: Ketten-SHA256 {dm.sha256(path)}', flush=True)
        for index in indices:
            step, walker = divmod(int(index), chain.shape[1])
            step += burn
            x = chain[step, walker]
            cosmo, hod = space.split(x)
            bg = theory.background(cosmo)
            hp = hod[0]
            cen, sat = g3lhalo.HOD_Zheng(hp[0], 10**hp[2], hp[1], 10**hp[3], hp[4])
            halo = g3lhalo.halomodel(
                verbose=False, cosmo=dict(zip(dm.g.COSMO_NAMES, cosmo)),
                hmfunc=ccl.halos.MassFuncSheth99(), hbfunc=ccl.halos.HaloBiasSheth01(),
                cmfunc=ccl.halos.ConcentrationDuffy08())
            halo.set_hods(cen, sat, A=0, epsilon=0, flens1=1, flens2=1)
            pm = np.zeros((len(theory.z_l), len(theory.ell_c)))
            for i in theory.z_indices[lens]:
                pm[i] = halo.source_lens_ps(
                    theory.ell_c / bg['chi_l'][i], theory.z_l[i], type=1)[2]
            truth = np.concatenate(theory.predict(cosmo, hod, pmats={lens: pm})[0])
            predicted = theory.model_vector(x, space)
            if not np.all(np.isfinite(truth)) or np.any(truth == 0):
                raise ValueError(f'Ungültiges Halomodell: {sample}, {lens}, {step}, {walker}')
            delta = predicted - truth
            distance = float(delta @ cho_solve(data._cho, delta))
            dchi = float(data.chi2(predicted) - data.chi2(truth))
            max_rel = float(np.max(np.abs(delta / truth)))
            records.append(dict(sample=sample, lens=lens, step=step, walker=walker,
                                distance=distance, dchi=dchi, max_rel=max_rel))
            print(f'  Schritt={step:5d} Walker={walker:2d}: '
                  f'Modellabstand={distance:8.3f}, Δχ² Daten={dchi:+8.3f}, '
                  f'max |rel.|={max_rel:.2%}', flush=True)
"""),
            nb.v4.new_markdown_cell("""## Zusammenfassung

Median und Maximum beziehen sich auf jeweils nur zehn gezogene Punkte.
Ein Maximum aus dieser kleinen Stichprobe ist keine obere Fehlerschranke.
Die vorzeichenbehaftete Daten-$\\chi^2$-Differenz kann positiv oder negativ
sein; sie hängt zusätzlich vom beobachteten Datenresiduum ab."""),
            nb.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, sample in zip(axes, dm.BASE):
    lenses = list(base[sample]['lenses'])
    print(f'\\\\n{sample}:')
    for j, lens in enumerate(lenses):
        subset = [r for r in records if r['sample'] == sample and r['lens'] == lens]
        dist = np.array([r['distance'] for r in subset])
        rel = np.array([r['max_rel'] for r in subset])
        dchi = np.array([r['dchi'] for r in subset])
        print(f'{lens:15s} Modellabstand Median/max {np.median(dist):.3f}/{dist.max():.3f}; '
              f'max |rel.| Median/max {np.median(rel):.2%}/{rel.max():.2%}; '
              f'Δχ² Daten min/max {dchi.min():+.3f}/{dchi.max():+.3f}')
        ax.scatter(np.full(N, j), dist, alpha=.65)
    ax.axhline(1, ls='--', color='black', alpha=.5)
    ax.set_xticks(range(len(lenses)), lenses, rotation=35, ha='right')
    ax.set(title=sample, ylabel='Kovarianzgewichteter Modellabstand')
fig.tight_layout()
plt.show()
"""),
        ]
    )
    if new_chains:
        notebook.cells[0].source = notebook.cells[0].source.replace(
            "**alten** MCMC-Kette", "**neuen Direct-k-** MCMC-Kette"
        ).replace(
            "Diese Prüfung betrifft die alten Posteriorverteilungen, nicht den noch\n"
            "unbekannten Posterior des neuen NN.",
            "Diese Prüfung betrifft die neuen Direct-k-Posteriorverteilungen."
        )
        cell = notebook.cells[1]
        cell.source = cell.source.replace(
            "base = dm.verify_inputs()",
            """base = dm.verify_inputs()
run_path = HERE / 'results/manifest.json'
run = json.loads(run_path.read_text())
for name, digest in run['file_hashes'].items():
    if dm.sha256(name) != digest:
        raise RuntimeError(f'Eingabe verändert: {name}')
run_hash = dm.sha256(run_path)
print('Neues Laufmanifest-SHA256:', run_hash)"""
        )
        cell = notebook.cells[3]
        cell.source = cell.source.replace(
            "path = dm.BASE[sample] / f'chain_lens_{lens}.npz'",
            "path = HERE / 'results' / sample / f'chain_lens_{lens}.npz'"
        ).replace(
            "chain = f['chain']",
            """chain = f['chain']
            if (str(f['manifest_hash']) != run_hash or
                    chain.shape != (run['nsteps'], run['nwalkers'], space.ndim)):
                raise RuntimeError(f'Kette unvollständig oder falsch: {path}')"""
        )
    notebook.metadata["kernelspec"] = {
        "name": "python3", "display_name": "Python 3", "language": "python"
    }
    nb.write(notebook, output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-chains", action="store_true")
    main(parser.parse_args().new_chains)
