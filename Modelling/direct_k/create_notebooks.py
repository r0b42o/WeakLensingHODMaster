"""Create separate theory and comparison notebooks for both redshift treatments."""

import nbformat as nb

import direct_k_model as m


def md(text):
    return nb.v4.new_markdown_cell(text)


def code(text):
    return nb.v4.new_code_cell(text)


def save(path, cells):
    notebook = nb.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.write(notebook, path)


def main():
    for sample in m.BASE:
        common = f"""\
import sys, json
from pathlib import Path
HERE = Path('/home/rhoffmann/MA/Modelling/direct_k')
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/home/rhoffmann/MA/G3LHalo_python')
import numpy as np
import matplotlib.pyplot as plt
import direct_k_model as dm
import emcee, corner
sample = {sample!r}
base = dm.verify_inputs()
"""
        save(m.HERE / f"G2LTheory_{sample}_directK.ipynb", [
            md(rf"""# G2L-Theorie: Direct-k – {sample}

Fixiertes Optuna-Trial 11, 12 Eingaben einschließlich $\log_{{10}}(k)$ und z,
3 Ausgaben; hier wird das Gesamt-$P_{{gm}}$ verwendet. Die Normierung und der
Keras-Gewichtsexport sind in `trial11.npz` eingefroren. Für jedes
Integrationspaar $(z_l,\ell)$ wird $k=\ell/\chi(z_l)$ direkt ausgewertet;
außerhalb des Trainingsbereichs bricht der Code ab.

Die Messung, OneCovariance, Schnitte und das n(z) stammen aus dem unveränderten
{sample}-Referenz-Snapshot. Vergleich mit dem ursprünglichen 50-k-NN sowie dem
Halomodell am Referenz-MAP-Sample; letzteres ist ein begrenzter Test, keine
vollständige Emulatorvalidierung. Der unabhängige Testsatz bleibt unangetastet.
IA und die weiteren residualen Modellbeiträge sind wie im Referenzfit neutral."""),
            code(common + """\
import pyccl as ccl, g3lhalo
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid
"""),
            md(r"""## Redshiftverteilungen

Verteilungen wie im jeweiligen alten Fit: bei photo $z_{\max}=2$, bei
correctedZ $z_{\max}=5$. Die KiDZ-Kalibrationsunsicherheit ist nicht enthalten."""),
            code("""\
zmax, nz = (5,5001) if sample=='correctedZ' else (2,2001)
zs, lenses, sources = dm.g.load_nz(dm.BASE[sample]/'inputs/Tomobins',zmax=zmax,nz=nz)
fig, ax = plt.subplots(1,2,figsize=(12,4))
for name,n in lenses.items(): ax[0].plot(zs,n,label=name)
for name,n in sources.items(): ax[1].plot(zs,n,label=f'S{name}')
for a in ax: a.set(xlim=(0,2),xlabel='z',ylabel='n(z)'); a.legend(fontsize=8)
plt.show()
"""),
            md(r"""## Modell gegen Messung, altes NN und Halomodell

Pro Linse wird das beste gespeicherte Posterior-Sample des alten Fits
ausgewertet – **kein Fit mit dem neuen NN**. Messfehler sind die Diagonale
der vollen Kovarianz. Der Unterschied zum Halomodell wird zusätzlich als
kovarianzgewichtetes $\Delta\chi^2$ angegeben: Dies ist ein Modellabstandsmaß,
kein Nachweis und keine Korrektur des Emulatorfehlers."""),
            code("""\
for lens in base[sample]['lenses']:
    data,theory,space,_ = dm.build(sample,lens)
    with np.load(dm.BASE[sample]/f'chain_lens_{lens}.npz',allow_pickle=False) as f:
        chain=f['chain']; logp=f['lnprob']; burn=len(chain)//2
        x=chain[burn:].reshape(-1,chain.shape[-1])[np.argmax(logp[burn:].reshape(-1))]
    cosmo,hod=space.split(x); bg=theory.background(cosmo); hp=hod[0]
    original=dm.g.G2LTheory(data.combos,data.theta,theory.zs,theory.n_lenses,theory.n_sources,
        emulator=dm.g.GMEmulator(dm.BASE[sample]/'inputs/Modelling/NN_GM/gm_emulator.npz'))
    old=original.model_vector(x,space); new=theory.model_vector(x,space)
    cen,sat=g3lhalo.HOD_Zheng(hp[0],10**hp[2],hp[1],10**hp[3],hp[4])
    halo=g3lhalo.halomodel(verbose=False,cosmo=dict(zip(dm.g.COSMO_NAMES,cosmo)),
        hmfunc=ccl.halos.MassFuncSheth99(),hbfunc=ccl.halos.HaloBiasSheth01(),
        cmfunc=ccl.halos.ConcentrationDuffy08())
    halo.set_hods(cen,sat,A=0,epsilon=0,flens1=1,flens2=1)
    pm=np.zeros((len(theory.z_l),len(theory.ell_c)))
    for i in theory.z_indices[lens]:
        pm[i]=halo.source_lens_ps(theory.ell_c/bg['chi_l'][i],theory.z_l[i],type=1)[2]
    true=np.concatenate(theory.predict(cosmo,hod,pmats={lens:pm})[0])
    delta=new-true
    from scipy.linalg import cho_solve
    dist=delta @ cho_solve(data._cho,delta)
    print(f'{lens}: N={data.n}, χ² altes NN={data.chi2(old):.2f}, direct-k={data.chi2(new):.2f}, '
          f'Halomodell={data.chi2(true):.2f}, Modellabstand Δχ²={dist:.4f}, '
          f'max |direct-k/Halo−1|={np.max(np.abs(new/true-1)):.2%}')
    fig,axes=plt.subplots(1,len(data.combos),figsize=(4*len(data.combos),3.5),squeeze=False)
    for ax,combo,t,y,sl in zip(axes[0],data.combos,data.theta,data.gt,data.slices):
        ax.errorbar(t,t*y,yerr=t*np.sqrt(np.diag(data.cov)[sl]),fmt='.',color='black',alpha=.6)
        ax.plot(t,t*old[sl],label='altes NN')
        ax.plot(t,t*new[sl],label='direct-k')
        ax.plot(t,t*true[sl],label='Halomodell',ls='--')
        ax.set_xscale('log');ax.set(title=f'S{combo[1]}',xlabel=r'$\\theta$ [arcmin]')
    axes[0,0].set_ylabel(r'$\\theta\\gamma_t$ [arcmin]');axes[0,0].legend(fontsize=8)
    fig.suptitle(lens);plt.tight_layout();plt.show()
"""),
        ])
        save(m.HERE / f"CompareG2L_{sample}_directK.ipynb", [
            md(rf"""# G2L-Fitvergleich: Direct-k – {sample}

Vergleich der bestehenden Ketten mit neuen, unabhängigen 40-Walker-Ketten
für dasselbe Messsignal, dieselbe Kovarianz, dieselben Schnitte und Priors.
Nur der Emulator wechselt. Burn-in: 50 %. Die Ketten nutzen dieselben Daten
und sind **nicht** unabhängige Messungen. KiDZ-n(z) ist beim correctedZ-Fit
fest; seine Unsicherheit wird nicht modelliert. Ergebnisse sind vor
Interpretation auf Konvergenz und Emulatorfehler zu prüfen."""),
            code(common + """\
manifest=json.loads((HERE/'results/manifest.json').read_text())
for name,digest in manifest['file_hashes'].items():
    if dm.sha256(name)!=digest: raise RuntimeError(f'Eingabe verändert: {name}')
run_hash=dm.sha256(HERE/'results/manifest.json')
fits={}
for lens in base[sample]['lenses']:
    data,theory,space,_=dm.build(sample,lens)
    with np.load(HERE/'results'/sample/f'chain_lens_{lens}.npz',allow_pickle=False) as f:
        chain=f['chain'];logp=f['lnprob']
        if str(f['manifest_hash'])!=run_hash or chain.shape!=(manifest['nsteps'],manifest['nwalkers'],space.ndim):
            raise RuntimeError(f'Kette unvollständig oder falsch: {lens}')
    with np.load(dm.BASE[sample]/f'chain_lens_{lens}.npz',allow_pickle=False) as f:
        old=f['chain'];oldp=f['lnprob']
    fits[lens]=(data,theory,space,chain,logp,old,oldp)
"""),
            md(r"""## Ketten und Parameter

$N/\tau$ verwendet nur die zweite Hälfte der Kette; Werte unter 50 sind ein
Warnsignal, ein größerer Wert beweist keine Konvergenz. Die
68-%-Intervalle sind die 16./84. Perzentile. Der σ8-Prior hat harte Grenzen;
$\Omega_m$ ist stark durch die Planck-Priors beeinflusst."""),
            code("""\
def fmt(v):
    a,b,c=np.percentile(v,[16,50,84]);return f'{b:.3f} +{c-b:.3f}/-{b-a:.3f}'
for lens,(data,theory,space,ch,lp,old,oldp) in fits.items():
    post=ch[len(ch)//2:]; flat=post.reshape(-1,space.ndim)
    oldflat=old[len(old)//2:].reshape(-1,space.ndim)
    tau=emcee.autocorr.integrated_time(post,quiet=True,tol=0)
    print(f'\\n{lens}: N/tau={len(post)/np.max(tau):.1f}, N={data.n}')
    for i,name in enumerate(space.names):
        print(f'{name:30s} alt {fmt(oldflat[:,i]):24s} direct-k {fmt(flat[:,i])}')
    for name,arr in [('alt',oldflat),('direct-k',flat)]:
        om=arr[:,0]+arr[:,1];s8=arr[:,3]*np.sqrt(om/.3)
        print(f'{name}: Ωm {fmt(om)}, S8 {fmt(s8)}')
    best=flat[np.argmax(lp[len(lp)//2:].reshape(-1))]
    print(f'χ² am besten gespeicherten Posterior-Sample: {data.chi2(theory.model_vector(best,space)):.1f}')
"""),
            md("## Cornerplots, Modellprofile und Traces\n\nLinien zeigen das beste gespeicherte Posterior-Sample des jeweiligen Laufs, keine Unsicherheitsbänder."),
            code("""\
for lens,(data,theory,space,ch,lp,old,oldp) in fits.items():
    flat=ch[len(ch)//2::10].reshape(-1,space.ndim)
    oldflat=old[len(old)//2::10].reshape(-1,space.ndim)
    fig=corner.corner(oldflat,labels=space.labels,color='C0',plot_datapoints=False,
                      levels=(.68,.95),smooth=1)
    corner.corner(flat,fig=fig,color='C1',plot_datapoints=False,levels=(.68,.95),smooth=1)
    fig.legend(handles=[plt.Line2D([],[],color='C0',label='altes NN'),
                        plt.Line2D([],[],color='C1',label='direct-k')],loc='upper right')
    fig.suptitle(lens);plt.show()
    full=ch[len(ch)//2:].reshape(-1,space.ndim)
    best=full[np.argmax(lp[len(lp)//2:].reshape(-1))]
    prior=old[len(old)//2:].reshape(-1,space.ndim)
    best_old=prior[np.argmax(oldp[len(oldp)//2:].reshape(-1))]
    legacy=dm.g.G2LTheory(data.combos,data.theta,theory.zs,theory.n_lenses,theory.n_sources,
        emulator=dm.g.GMEmulator(dm.BASE[sample]/'inputs/Modelling/NN_GM/gm_emulator.npz'))
    new=theory.model_vector(best,space);prev=legacy.model_vector(best_old,space)
    fig,axes=plt.subplots(1,len(data.combos),figsize=(4*len(data.combos),3.5),squeeze=False)
    for ax,combo,t,y,sl in zip(axes[0],data.combos,data.theta,data.gt,data.slices):
        ax.errorbar(t,t*y,yerr=t*np.sqrt(np.diag(data.cov)[sl]),fmt='.',color='k')
        ax.plot(t,t*prev[sl],label='altes NN');ax.plot(t,t*new[sl],label='direct-k')
        ax.set_xscale('log');ax.set(title=f'S{combo[1]}',xlabel=r'$\\theta$ [arcmin]')
    axes[0,0].legend();axes[0,0].set_ylabel(r'$\\theta\\gamma_t$ [arcmin]')
    fig.suptitle(lens);plt.tight_layout();plt.show()
    fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    for ax,index in zip(axes,[3,7]):
        ax.plot(ch[:,:8,index],alpha=.4,lw=.4);ax.axvline(len(ch)//2,color='k',ls='--')
        ax.set_ylabel(space.names[index])
    axes[-1].set_xlabel('Schritt');fig.suptitle(lens);plt.tight_layout();plt.show()
"""),
        ])


if __name__ == "__main__":
    main()
