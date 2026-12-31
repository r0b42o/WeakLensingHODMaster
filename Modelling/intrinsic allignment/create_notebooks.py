"""Generate the two IA notebooks; execution is handled by run_all.py."""

import nbformat as nbf

import ia_workflow as ia


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def write(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                       "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nbf.write(notebook, ia.HERE / name)


def main():
    common = """\
import sys, json
from pathlib import Path
HERE = Path.cwd()
sys.path.insert(0, str(HERE))
import ia_workflow as ia
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
manifest = ia.verify_baseline()
plt.rcParams['figure.figsize'] = (10, 5)
"""
    write("01_IA_Diagnostik.ipynb", [
        md(r"""# Intrinsic Alignment: Auswahl und Vorhersagen

Wir vergleichen die bestehenden correctedZ-Profile mit demselben vereinfachten,
optionalen NLA-Ansatz bei $A_{\rm IA}=0,0.5,1$. Die übrigen Modellparameter
stammen jeweils aus dem gespeicherten Post-Burn-in-Sample mit dem höchsten
Posterior der IA-freien Referenz. Das ist keine neue Anpassung und die
IA-Amplituden sind keine Messungen.

Der Vergleich ist **explorativ**: unser NLA-Term ist nicht als vollständiges
dichtegewichtetes Mock-Modell von Lange et al. validiert; insbesondere auf
kleinen Skalen können weitere Beiträge und Blending wichtig sein. Das KiDZ-n(z)
ist fest und seine Kalibrationsunsicherheit fehlt. Die Modellvorhersagen
berücksichtigen keine zusätzlich zur vorhandenen Messung anzubringende
Boost- oder Magnifikationskorrektur.

Quelle: [Lange et al. (2024), arXiv:2404.09397](https://arxiv.org/abs/2404.09397),
§§2.5, 3.3, 4.4 und 5. KiDS-1000 und KiDS-Legacy sind nicht identisch."""),
        code(common),
        md(r"""## Auswahl ganzer TOMOBIN-Kombinationen

Der konservative Test behält eine Kombination, wenn
$\operatorname{median}(n_{\rm KiDZ}) >
\operatorname{median}(n_{\rm DESI})+0.2$. Beide Mediane werden aus den
gespeicherten normierten Histogrammen berechnet (also nicht aus Einzelpaaren).
Diese konkrete Median-Definition ist unsere Wahl; das Paper spezifiziert sie
für unsere Legacy-Daten nicht. Der Cut allein beweist kein IA-freies Sample.
Für die ungeänderten TOMOBINs bleiben Messung, n(z), Winkel-Cuts und die
entsprechende Teilmatrix der ursprünglichen Kovarianz erhalten."""),
        code("""\
rows = ia.selections(manifest)
print(f'{"Linsen-Bin":15s} {"TOMO":>4s} {"z_l":>8s} {"z_s":>8s} {"Differenz":>10s} {"Δz>0.2":>8s}')
for r in rows:
    print(f'{r["lens"]:15s} {r["source"]:4d} {r["lens_median"]:8.3f} '
          f'{r["source_median"]:8.3f} {r["delta"]:10.3f} {str(r["keep"]):>8s}')
"""),
        md(r"""## Verteilungen und Vordergrundanteil

Gezeigt werden die globalen, gewichteten KiDZ-Quell-n(z) und die DESI-Linsen-n(z).
Die Tabelle nennt $P(z_s\leq z_l)$ unter unabhängiger Ziehung aus diesen
globalen Verteilungen. Das ist **nicht** der IA-Anteil und kein Maß der lokalen
Quellüberdichte um Linsen; IA hängt unter anderem von räumlichen Korrelationen
und Galaxieneigenschaften ab."""),
        code("""\
z, lenses, sources = ia.g.load_nz(ia.SNAPSHOT / 'Tomobins', zmax=5, nz=5001)
fig, ax = plt.subplots(figsize=(11, 5))
for source, n in sources.items():
    ax.plot(z, n, label=f'S{source}')
for lens, n in lenses.items():
    ax.plot(z, n, ls='--', alpha=.7, label=lens)
ax.set(xlim=(0, 2), xlabel='Wahre Rotverschiebung z', ylabel='Normiertes n(z)',
       title='KiDZ-Quellen (durchgezogen) und DESI-Linsen (gestrichelt)')
ax.legend(ncol=3, fontsize=8); plt.show()
print(f'{"Lens":15s} {"TOMO":>4s} {"P(z_s≤z_l)":>13s}')
for r in rows:
    cdf = cumulative_trapezoid(sources[r['source']], z, initial=0)
    f = np.trapezoid(lenses[r['lens']] * cdf, z)
    print(f'{r["lens"]:15s} {r["source"]:4d} {f:13.4f}')
"""),
        md(r"""## Modellprofile und IA-Beitrag

Für jedes Linsen-Bin: links $\theta\gamma_t$ mit diagonalen Messfehlern,
rechts der relative Unterschied $(\gamma_t^{A}-\gamma_t^{0})/\gamma_t^{0}$.
Die gestrichelten vertikalen Linien markieren näherungsweise
$r_p=1\,h^{-1}\mathrm{Mpc}$ bei der **Median-Linsenrotverschiebung** und
fiduzialer Kosmologie. Der Maßstab variiert tatsächlich innerhalb eines
Linsen-Bins. Die roten Markierungen im Titel kennzeichnen durch den
$\Delta z$-Cut ausgeschlossene Source-Bins."""),
        code("""\
for lens in manifest['lenses']:
    data, theory, space = ia.build(lens, 'full')
    flat, logp = ia.baseline_samples(lens)
    theta_par = flat[np.argmax(logp)]
    pred = {}
    for amp in (0., .5, 1.):
        theory.corrections.ia_amplitude = amp
        pred[amp] = theory.model_vector(theta_par, space)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for (ln, src), theta, signal, sl in zip(data.combos, data.theta, data.gt, data.slices):
        color = f'C{src-1}'
        axes[0].errorbar(theta, theta*signal, yerr=theta*np.sqrt(np.diag(data.cov)[sl]),
                         fmt='.', color=color, alpha=.5)
        for amp, ls in ((0., '-'), (.5, '--'), (1., ':')):
            axes[0].plot(theta, theta*pred[amp][sl], color=color, ls=ls)
        base = pred[0.][sl]
        for amp, ls in ((.5, '--'), (1., ':')):
            ratio = np.divide(pred[amp][sl]-base, base,
                              out=np.full_like(base, np.nan), where=np.abs(base)>1e-12)
            axes[1].plot(theta, 100*ratio, color=color, ls=ls)
    lm = next(r['lens_median'] for r in rows if r['lens'] == lens)
    cos = ia.g.ccl.Cosmology(Omega_c=ia.g.FIDUCIAL_COSMO[0], Omega_b=ia.g.FIDUCIAL_COSMO[1],
                             h=ia.g.FIDUCIAL_COSMO[2], sigma8=ia.g.FIDUCIAL_COSMO[3],
                             n_s=ia.g.FIDUCIAL_COSMO[4])
    dc = ia.g.ccl.comoving_radial_distance(cos, 1/(1+lm)) * ia.g.FIDUCIAL_COSMO[2]
    theta_cut = np.rad2deg(1/dc)*60
    for ax in axes:
        ax.axvline(theta_cut, color='grey', ls=':', label=r'$r_p=1$ bei Median-$z_l$')
        ax.set_xscale('log'); ax.set_xlabel(r'$\\theta$ [arcmin]')
    axes[0].set_ylabel(r'$\\theta\\,\\gamma_t$ [arcmin]')
    axes[1].set_ylabel('Modelländerung gegenüber IA = 0 [%]')
    axes[1].axhline(0, color='black', lw=.6)
    excluded = [r['source'] for r in rows if r['lens']==lens and not r['keep']]
    handles = [plt.Line2D([], [], color=f'C{s-1}', label=f'S{s}') for _, s in data.combos]
    handles += [plt.Line2D([], [], color='k', ls=ls, label=f'A_IA={a}')
                for a, ls in ((0., '-'), (.5, '--'), (1., ':'))]
    axes[0].legend(handles=handles, ncol=3, fontsize=8)
    fig.suptitle(f'{lens}: beim Δz-Cut ausgeschlossen: {excluded or "keine"}')
    plt.tight_layout(); plt.show()
"""),
    ])
    write("02_IA_Fitvergleich.ipynb", [
        md(r"""# Explorative IA-Fits: Ergebnisse und Stabilität

Verglichen werden die vorhandenen correctedZ-Ketten ($A_{\rm IA}=0$), neue
Fits mit freiem $A_{\rm IA}\sim U[-2,2]$, sowie – sofern sich die
Kombinationen ändern – Fits mit dem $\Delta z>0.2$-Bin-Cut. Zusätzlich wird
für den freien IA-Fit ein Skalentest mit $r_p\geq1\,h^{-1}{\rm Mpc}$ bei
Median-Linsenrotverschiebung gezeigt. Der Skalentest ist eine Näherung,
kein paarweiser Schnitt.

Die gleiche Messung wird mehrfach analysiert; Posteriorverschiebungen sind
kein Signifikanztest unabhängiger Daten. Die Kovarianz ist die ursprüngliche
OneCovariance-Teilmatrix; IA-Beiträge zur Kovarianz und KiDZ-Kalibrations-
unsicherheiten sind nicht enthalten. Die NLA-Implementierung ist physikalisch
nicht gegen die dichtegewichteten Mocks des Papers validiert. Schlechte
Fitgüte, Priorgrenzen und Kettenkonvergenz sind vor Interpretation zu prüfen."""),
        code(common + """\
import emcee, corner
run = json.loads((ia.RESULTS / 'manifest.json').read_text())
for name, digest in run['file_hashes'].items():
    if ia.sha256(name) != digest:
        raise RuntimeError(f'Fit-Eingabe verändert: {name}')
run_hash = ia.sha256(ia.RESULTS / 'manifest.json')
fits = {}
for job in run['jobs']:
    name = ia.job_name(job)
    with np.load(ia.RESULTS / 'chains' / f'{name}.npz', allow_pickle=False) as f:
        chain, lnp = f['chain'], f['lnprob']
        if str(f['manifest_hash']) != run_hash or len(chain) != run['nsteps']:
            raise RuntimeError(f'Unvollständige oder falsche Kette: {name}')
    fits[name] = (job, chain, lnp)
print(f'{len(fits)} vollständige Ketten geladen.')
"""),
        md(r"""## Konvergenzdiagnostik

Es wird die längste integrierte Autokorrelationszeit über alle Parameter
geschätzt. $N/\tau$ verwendet nur die zweite Hälfte nach 50 % Burn-in;
Werte unter 50 sind ein Warnsignal, kein automatischer Konvergenzbeweis.
Zusätzlich: Akzeptanz-Näherung und Vergleich der beiden Hälften nach Burn-in.
Die Autokorrelationsschätzung selbst kann bei kurzen Ketten unzuverlässig sein."""),
        code("""\
print(f'{"Fit":52s} {"N/tau":>8s} {"Akzept.":>8s} {"sigma8 Halb1/2":>20s} {"A_IA Halb1/2":>20s}')
for name, (job, chain, lnp) in fits.items():
    post = chain[len(chain)//2:]
    tau = emcee.autocorr.integrated_time(post, quiet=True, tol=0)
    ratio = len(post)/np.max(tau)
    acc = np.mean(np.any(np.diff(chain, axis=0) != 0, axis=2))
    first, second = np.array_split(post, 2)
    halves = f'{np.median(first[:,:,3]):.3f}/{np.median(second[:,:,3]):.3f}'
    ah = f'{np.median(first[:,:,-1]):.3f}/{np.median(second[:,:,-1]):.3f}' if job['free_ia'] else '-'
    print(f'{name:52s} {ratio:8.1f} {acc:8.3f} {halves:>20s} {ah:>20s}')
"""),
        md(r"""## Posterior-Vergleich

Angegeben sind Median und gleichrandiges 68-%-Intervall. $\Omega_m$ und
$S_8$ werden pro Sample berechnet. Die starken Planck-Priors auf
$\Omega_c$ und $\Omega_b$ bleiben gegenüber der Referenz unverändert.
Der freie IA-Prior ist explizit $[-2,2]$; Randhäufungen weisen auf
Priorabhängigkeit hin."""),
        code("""\
def summarize(v):
    q = np.percentile(v, [16, 50, 84])
    return f'{q[1]:.3f} +{q[2]-q[1]:.3f}/-{q[1]-q[0]:.3f}'
for lens in manifest['lenses']:
    print('\\n===', lens, '===')
    ref, _ = ia.baseline_samples(lens)
    entries = [('Referenz noIA', ref, False)]
    for name, (job, chain, lnp) in fits.items():
        if job['lens'] == lens:
            entries.append((name.split('__', 1)[1],
                            chain[len(chain)//2:].reshape(-1, chain.shape[-1]), job['free_ia']))
    for label, x, free in entries:
        om = x[:,0]+x[:,1]
        print(f'{label:30s} σ8={summarize(x[:,3])}  Ωm={summarize(om)}  '
              f'S8={summarize(x[:,3]*np.sqrt(om/.3))}  '
              f'A_IA={summarize(x[:,-1]) if free else "0 (fest)"}')
"""),
        md("## HOD-Parameter\n\nGleiche Perzentile und Einschränkungen wie oben; die Linsen-Bins werden unabhängig gefittet."),
        code("""\
for lens in manifest['lenses']:
    print('\\n===', lens, '===')
    ref, _ = ia.baseline_samples(lens)
    entries = [('Referenz noIA', ref)]
    for name, (job, chain, lnp) in fits.items():
        if job['lens'] == lens:
            entries.append((name.split('__', 1)[1],
                            chain[len(chain)//2:].reshape(-1, chain.shape[-1])))
    for label, x in entries:
        print(label)
        for i, parameter in enumerate(ia.g.HOD_NAMES, 5):
            print(f'  {parameter:12s} {summarize(x[:,i])}')
"""),
        md(r"""## Cornerplots und Fitgüte

Die Kurven verwenden den Referenzfit und den freien IA-Fit mit ursprünglicher
Kombinations- und Skalen-Auswahl. Die Fitgüte ist $\chi^2$ des besten
gespeicherten Post-Burn-in-Posterior-Samples, nicht das Likelihood-Maximum;
die Anzahl der Freiheitsgrade ist wegen informativer Priors nicht einfach
$N-N_{\rm Parameter}$. Weitere Fits sind in der obigen Tabelle aufgeführt."""),
        code("""\
for lens in manifest['lenses']:
    ref, _ = ia.baseline_samples(lens)
    name = next(n for n, (j, c, p) in fits.items()
                if j['lens']==lens and j['sample']=='full' and j['free_ia'] and not j['scale_cut'])
    job, chain, lnp = fits[name]
    x = chain[len(chain)//2:].reshape(-1, chain.shape[-1])
    fig = corner.corner(np.column_stack((ref[:,0]+ref[:,1], ref[:,3])),
                        labels=[r'$\\Omega_m$', r'$\\sigma_8$'], color='C0',
                        levels=(.68,.95), plot_datapoints=False, smooth=1)
    corner.corner(np.column_stack((x[:,0]+x[:,1], x[:,3])), fig=fig, color='C1',
                  levels=(.68,.95), plot_datapoints=False, smooth=1)
    fig.legend(handles=[plt.Line2D([],[],color='C0',label='IA=0 Referenz'),
                        plt.Line2D([],[],color='C1',label='IA frei')], loc='upper right')
    fig.suptitle(lens); plt.show()
    corner.corner(x[:,[3,-1]], labels=[r'$\\sigma_8$', r'$A_{IA}$'],
                  color='C1', levels=(.68,.95), show_titles=True, plot_datapoints=False, smooth=1)
    plt.suptitle(lens); plt.show()
    data, theory, space = ia.build(lens, 'full')
    flatp = lnp[len(lnp)//2:].reshape(-1)
    best = x[np.argmax(flatp)]
    theory.corrections.ia_amplitude = best[-1]
    print(f'{lens}: χ² am besten gespeicherten Posterior-Sample = '
          f'{data.chi2(theory.model_vector(best[:-1], space)):.1f}, N={data.n}; '
          f'A_IA={best[-1]:.3f}')
"""),
        md(r"""## Modellprofile und Traces

Die Linien zeigen jeweils das beste gespeicherte Posterior-Sample, keine
Unsicherheitsbänder. Grau markierte Source-Bins würden im konservativen
$\Delta z$-Fit entfallen. Die Traceplots zeigen acht Walker der IA-Fits;
Burn-in ist gestrichelt markiert."""),
        code("""\
for lens in manifest['lenses']:
    name = next(n for n, (j, c, p) in fits.items()
                if j['lens']==lens and j['sample']=='full' and j['free_ia'] and not j['scale_cut'])
    job, chain, lnp = fits[name]
    data, theory, space = ia.build(lens, 'full')
    ref, refp = ia.baseline_samples(lens)
    reference = ref[np.argmax(refp)]
    x = chain[len(chain)//2:].reshape(-1, chain.shape[-1])
    best = x[np.argmax(lnp[len(lnp)//2:].reshape(-1))]
    theory.corrections.ia_amplitude = 0
    no_ia = theory.model_vector(reference, space)
    theory.corrections.ia_amplitude = best[-1]
    with_ia = theory.model_vector(best[:-1], space)
    fig, axes = plt.subplots(1, len(data.combos), figsize=(4*len(data.combos), 3.5), squeeze=False)
    for ax, combo, theta, signal, sl in zip(axes[0], data.combos, data.theta, data.gt, data.slices):
        ax.errorbar(theta, theta*signal, yerr=theta*np.sqrt(np.diag(data.cov)[sl]),
                    fmt='.', color='black', alpha=.6)
        ax.plot(theta, theta*no_ia[sl], label='Referenz IA=0')
        ax.plot(theta, theta*with_ia[sl], label='IA frei')
        keep = next(r['keep'] for r in ia.selections(manifest)
                    if (r['lens'], r['source']) == combo)
        if not keep:
            ax.set_facecolor('0.9')
        ax.set_xscale('log'); ax.set_title(f'S{combo[1]}' + ('' if keep else ' (Δz-Cut)'))
        ax.set_xlabel(r'$\\theta$ [arcmin]')
    axes[0,0].set_ylabel(r'$\\theta\\gamma_t$ [arcmin]'); axes[0,0].legend(fontsize=8)
    fig.suptitle(lens); plt.tight_layout(); plt.show()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    for ax, index, label in ((axes[0], 3, r'$\\sigma_8$'), (axes[1], -1, r'$A_{IA}$')):
        ax.plot(chain[:,:8,index], alpha=.45, lw=.5)
        ax.axvline(len(chain)//2, color='black', ls='--')
        ax.set(xlabel='Schritt', ylabel=label)
    fig.suptitle(lens); plt.tight_layout(); plt.show()
"""),
    ])


if __name__ == "__main__":
    main()
