"""Run IA diagnostics and bounded, resumable per-lens MCMC jobs."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import emcee
import nbformat
import numpy as np
import scipy
from nbclient import NotebookClient

import ia_workflow as ia


def prepare():
    base = ia.verify_baseline()
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "pyccl": ia.g.ccl.__version__,
                "emcee": emcee.__version__}
    if versions != base["versions"]:
        raise RuntimeError(f"Bibliotheksversionen weichen vom Referenzlauf ab: {versions}")
    files = [ia.BASE_RUN / "manifest.json"]
    files += [ia.SNAPSHOT / path for path in base["inputs_sha256"]]
    files += [ia.BASE_RUN / f"chain_lens_{lens}.npz" for lens in base["lenses"]]
    files += [ia.HERE / name for name in ("ia_workflow.py", "run_ia_fits.py",
                                          "run_all.py", "create_notebooks.py",
                                          "test_ia_workflow.py")]
    manifest = {
        "description": "Exploratory IA sensitivity; physical model not validated against mocks",
        "prior_ia": list(ia.IA_BOUNDS),
        "selection": "KiDZ and DESI n(z) medians, delta > 0.2; whole source bins",
        "scale_cut": "rp >= 1 Mpc/h at median lens z, fiducial cosmology",
        "covariance": "correctedZ submatrix; no IA or n(z) calibration uncertainty",
        "nsteps": 15000, "nwalkers": 40, "workers_per_fit": 2, "max_concurrent": 8,
        "versions": versions,
        "jobs": ia.jobs(base),
        "file_hashes": {str(path): ia.sha256(path) for path in sorted(files)},
    }
    ia.RESULTS.mkdir(parents=True, exist_ok=True)
    (ia.RESULTS / "chains").mkdir(exist_ok=True)
    (ia.RESULTS / "logs").mkdir(exist_ok=True)
    path = ia.RESULTS / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError("Manifest oder Fit-Eingaben verändert; vorhandene Ergebnisse bleiben erhalten.")
    else:
        with path.open("x") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return manifest


def execute_notebook(path):
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(ia.HERE)}})
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            print(f"{path.name}: Zelle {index}", flush=True)
            try:
                client.execute_cell(cell, index)
            finally:
                nbformat.write(notebook, path)
    for cell in notebook.cells:
        if cell.cell_type == "code" and (cell.execution_count is None or
                any(output.output_type == "error" for output in cell.outputs)):
            raise RuntimeError(f"Unvollständiges Notebook: {path}")
    print(f"Notebook fertig: {path.name}", flush=True)


def run_jobs(manifest):
    pending = list(manifest["jobs"])
    active = []
    failures = []
    while pending or active:
        while pending and len(active) < manifest["max_concurrent"] and not failures:
            job = pending.pop(0)
            name = ia.job_name(job)
            log = (ia.RESULTS / "logs" / f"{name}.log").open("a", buffering=1)
            process = subprocess.Popen([sys.executable, "-u", str(ia.HERE / "run_ia_fits.py"),
                                        "--job", name], cwd=ia.HERE, stdout=log,
                                       stderr=subprocess.STDOUT, env=os.environ.copy())
            active.append((name, process, log))
            print(f"Gestartet: {name}, PID={process.pid}", flush=True)
        if not active:
            break
        time.sleep(10)
        for item in active[:]:
            name, process, log = item
            status = process.poll()
            if status is not None:
                log.close()
                active.remove(item)
                print(f"Beendet: {name}, Status={status}", flush=True)
                if status:
                    failures.append((name, status))
    if failures:
        raise RuntimeError(f"Fit-Jobs fehlgeschlagen: {failures}")
    if pending:
        raise RuntimeError(f"Fit-Jobs nicht gestartet: {len(pending)}")


def main():
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    subprocess.run([sys.executable, "-m", "unittest", "-v", "test_ia_workflow"],
                   cwd=ia.HERE, check=True)
    subprocess.run([sys.executable, "-m", "unittest", "-v", "test_g2l_corrections"],
                   cwd=ia.SNAPSHOT / "Modelling", env={
                       **os.environ, "PYTHONPATH": str(ia.ROOT / "Modelling")}, check=True)
    manifest = prepare()
    subprocess.run([sys.executable, str(ia.HERE / "create_notebooks.py")],
                   cwd=ia.HERE, check=True)
    execute_notebook(ia.HERE / "01_IA_Diagnostik.ipynb")
    run_jobs(manifest)
    execute_notebook(ia.HERE / "02_IA_Fitvergleich.ipynb")
    print("IA-Workflow abgeschlossen.", flush=True)


if __name__ == "__main__":
    main()
