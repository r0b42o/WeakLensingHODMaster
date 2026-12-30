"""Create isolated correctedZ notebooks from the existing analysis notebooks."""

from pathlib import Path

import nbformat

ROOT = Path("/home/rhoffmann/MA")
OUT = ROOT / "correctedZ"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def cell(notebook, cell_id):
    matches = [c for c in notebook.cells if c.get("id") == cell_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one cell {cell_id}, found {len(matches)}")
    return matches[0]


def write_new(notebook, path):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite notebook: {path}")
    for c in notebook.cells:
        if c.cell_type == "code":
            c.outputs = []
            c.execution_count = None
    nbformat.write(notebook, path)
    print(path)


def update_measurement_descriptions(notebook):
    cell(notebook, "describe-example-and-nz").source = (
        "### Beispielobjekte und n(z)-Export\n\n"
        "KiDS-Z_B-Histogramme dienen zunächst der Kontrolle und werden im getrennten "
        "Ausgabeverzeichnis durch das normierte globale KiDZ-z_spec-n(z) ersetzt. "
        "DESI-Linsen-n(z) bleiben unverändert."
    )
    cell(notebook, "onecov-before-randoms").source = (
        "## OneCovariance vorbereiten und ausführen\n\n"
        "OneCovariance modelliert das unkorrigierte Lens–Source-Signal; die "
        "Randomsubtraktion bleibt eine Näherung. Effektive Quelldichte und "
        "Elliptizitätsstreuung werden in der DESI-Random-Union bestimmt. Das "
        "Quell-n(z) stammt dagegen aus dem globalen KiDZ-Sample; seine "
        "Übertragbarkeit auf diese Auswahl wird angenommen. Die gemeinsame "
        "binäre HEALPix-Fläche bildet tracer-spezifische Masken nur näherungsweise ab."
    )


def measurement_notebook():
    nb = nbformat.read(ROOT / "G2L/G2LShearProfile.ipynb", as_version=4)
    intro = nbformat.v4.new_markdown_cell(
        "# CorrectedZ: separater Mess- und Kovarianzlauf\n\n"
        "Die Messung verwendet dieselben Z_B-/TOMOBIN-Auswahlen, Shapes und Gewichte wie "
        "bisher; das KiDZ-n(z) verändert keine individuellen Quellrotverschiebungen. "
        "Für Theorie und OneCovariance wird das globale KiDZ-n(z) mit final_weight "
        "verwendet. Seine Übertragbarkeit auf den Footprint wird angenommen; "
        "Kalibrationsunsicherheit ist nicht in diesem Lauf enthalten. "
        "Alle Ausgaben gehen getrennt nach `/home/rhoffmann/MA/correctedZ/`."
    )
    nb.cells.insert(0, intro)
    update_measurement_descriptions(nb)
    c = cell(nb, "d7e94255")
    c.source += (
        "\nCORRECTED_DIR = Path('/home/rhoffmann/MA/correctedZ')\n"
        "CORRECTED_DIR.mkdir(parents=True, exist_ok=True)\n"
        "import treecorr\n"
        "treecorr.set_omp_threads(50)\n"
        "print('CorrectedZ output:', CORRECTED_DIR)\n"
    )
    c = cell(nb, "5e7d1c3a")
    c.source = replace_once(c.source, "tomobin_dir = '/home/rhoffmann/MA/Tomobins'",
                            "tomobin_dir = str(CORRECTED_DIR / 'Tomobins')")
    marker = "# ------------------------------------------------------------\n# DESI Lens-Verteilungen"
    c.source = replace_once(c.source, marker,
        "from corrected_z_setup import write_kidz_distributions\n"
        "write_kidz_distributions(kids_dir)\n\n" + marker)
    c = cell(nb, "b1c2d3e4onecovin")
    c.source = replace_once(c.source, 'onecov_dir = "/home/rhoffmann/MA/G2L/onecov_run"',
                            "onecov_dir = str(CORRECTED_DIR / 'onecov_run')")
    c.source += (
        "\nfrom corrected_z_setup import configure_onecovariance\n"
        "configure_onecovariance(onecov_ini, nz_src_dir, ncores=50)\n"
        "print('OneCovariance verwendet globale KiDZ-Verteilungen; "
        "Kalibrationsunsicherheit ist nicht enthalten.')\n"
    )
    c = cell(nb, "c2d3e4f5onecovrun")
    c.source = replace_once(c.source, "    cwd=onecov_repo,\n",
        "    cwd=onecov_repo,\n"
        "    env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', "
        "'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'},\n")
    for name in ("ggl-random-subtraction", "random-jk-null-code"):
        c = cell(nb, name)
        c.source = replace_once(
            c.source, 'Path("/home/rhoffmann/MA/G2L/random_jackknife_cache.npz")',
            "CORRECTED_DIR / 'random_jackknife_cache.npz'")
    c = cell(nb, "lens-jk-setup-code")
    c.source += (
        "\n# Persist each per-combination block; it is not a joint cross-bin covariance.\n"
        "jk_export = {}\n"
        "for (lens_name, sb), result in jk_results.items():\n"
        "    key = f'{lens_name.replace(\" \", \"_\")}_S{sb}'\n"
        "    for name, value in result.items():\n"
        "        jk_export[f'{key}_{name}'] = np.asarray(value)\n"
        "np.savez(CORRECTED_DIR / 'lens_jackknife_blocks.npz', **jk_export)\n"
        "print('Jackknife-Blöcke gespeichert:', CORRECTED_DIR / 'lens_jackknife_blocks.npz')\n"
    )
    c = cell(nb, "d0e1f2a3boostfc")
    c.source = replace_once(c.source, "theta_cut_file = f'{g2l_dir}/theta_cuts.json'",
                            "theta_cut_file = str(CORRECTED_DIR / 'theta_cuts.json')")
    c = cell(nb, "c0a1b2d3")
    c.source = replace_once(c.source,
        "out_file = '/home/rhoffmann/MA/Modelling/Compare/ggl_measurements.npz'",
        "out_file = str(CORRECTED_DIR / 'ggl_measurements.npz')")
    write_new(nb, ROOT / "G2L/G2LShearProfile_correctedZ.ipynb")


def theory_notebook():
    nb = nbformat.read(ROOT / "Modelling/G2LTheory.ipynb", as_version=4)
    nb.cells.insert(0, nbformat.v4.new_markdown_cell(
        "# CorrectedZ: Theorie\n\n"
        "Nutzt den unveränderten Emulator und den isolierten correctedZ-Fit-Snapshot. "
        "Das globale KiDZ-n(z) wird als fest angenommen; keine Kalibrationsunsicherheit."
    ))
    c = cell(nb, "860b61a9")
    c.source = replace_once(c.source, "data, theory, space, post = g.build(corrections=corrections)",
        "import corrected_z_model as corrected\n"
        "data, theory, space, post = corrected.build(corrections=corrections)")
    c = cell(nb, "c055106c")
    c.source = replace_once(c.source, "with np.load(g.MEAS_FILE) as measurements:",
        "with np.load(corrected.SNAPSHOT / 'Modelling/Compare/ggl_measurements.npz') as measurements:")
    c.source = replace_once(c.source, "theta_cuts = g.load_theta_cuts()",
        "theta_cuts = g.load_theta_cuts(corrected.SNAPSHOT / 'G2L/theta_cuts.json')")
    write_new(nb, ROOT / "Modelling/G2LTheory_correctedZ.ipynb")


def comparison_notebook():
    nb = nbformat.read(ROOT / "Modelling/Compare/CompareG2L.ipynb", as_version=4)
    c = cell(nb, "c0")
    c.source = (
        "# CorrectedZ: Theorie und neue MCMC-Ketten\n\n"
        "Getrennte Fits mit festem globalem KiDZ-n(z), neuer OneCovariance und "
        "unverändertem Emulator. Die Übertragung der KiDZ-Gewichte auf den Footprint "
        "ist angenommen; die Kalibrationsunsicherheit ist nicht enthalten. "
        "Ketten werden vor der Darstellung auf Vollständigkeit geprüft, "
        "Konvergenz muss separat beurteilt werden."
    )
    c = cell(nb, "c1")
    c.source = replace_once(c.source,
        "ROOT / 'Modelling/mcmc_runs/20261227_current_legacy_nn'",
        "ROOT / 'correctedZ/mcmc'")
    c.source = replace_once(c.source,
        "g.load_nz(tomo_dir=SNAPSHOT / 'Tomobins')",
        "g.load_nz(tomo_dir=SNAPSHOT / 'Tomobins', zmax=5.0, nz=5001)")
    c.source = replace_once(c.source,
        "if file_sha256(Path(g.__file__)) != manifest['inputs_sha256']['Modelling/g2l_nn.py']:",
        "if file_sha256(Path(g.__file__)) != manifest['inputs_sha256']['Modelling/g2l_nn.py']:")
    write_new(nb, ROOT / "Modelling/Compare/CompareG2L_correctedZ.ipynb")


if __name__ == "__main__":
    measurement_notebook()
    theory_notebook()
    comparison_notebook()
