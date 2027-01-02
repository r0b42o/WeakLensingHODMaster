"""Run and resume the isolated direct-k fits and execute their comparison notebooks."""

import fcntl
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import nbformat
from nbclient import NotebookClient

import direct_k_model as m


RESULTS = m.HERE / "results"


def notebook_source_hash(path):
    notebook = nbformat.read(path, as_version=4)
    cells = [(cell.cell_type, cell.source) for cell in notebook.cells]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()


def manifest_for_run():
    baseline = m.verify_inputs()
    files = [
        m.HERE / "trial11.npz", m.HERE / "direct_k_model.py", m.HERE / "run_fits.py",
        m.HERE / "run_all.py", m.HERE / "create_notebooks.py",
        m.HERE / "create_posterior_validation.py",
        Path(m.g.__file__), m.ROOT / "Modelling/run_mcmc_corrected_z.py",
        m.ROOT / "Modelling/corrected_z_model.py",
    ]
    lenses = {}
    notebooks = {}
    for sample, run in m.BASE.items():
        files.append(run / "manifest.json")
        files.extend(run / "inputs" / name for name in baseline[sample]["inputs_sha256"])
        lenses[sample] = {}
        for lens in baseline[sample]["lenses"]:
            files.append(run / f"chain_lens_{lens}.npz")
            data, _, space, _ = m.build(sample, lens)
            lenses[sample][lens] = {
                "n_data": data.n,
                "combos": [list(combo) for combo in data.combos],
                "parameter_names": space.names,
            }
        name = f"CompareG2L_{sample}_directK.ipynb"
        notebooks[name] = notebook_source_hash(m.HERE / name)
    name = "ValidateNewPosterior_directK.ipynb"
    notebooks[name] = notebook_source_hash(m.HERE / name)
    versions = {name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "emcee", "pyccl", "corner", "nbclient", "nbformat")}
    versions["python"] = sys.version
    return {
        "schema_version": 1,
        "description": "Explorativer Direct-k-Vergleich; Trial 11; keine Emulatorfehler-Kovarianz",
        "nwalkers": 40,
        "nsteps": 50000,
        "checkpoint_steps": 500,
        "workers_per_fit": 5,
        "seed": 1,
        "lenses": lenses,
        "file_hashes": {str(path): m.sha256(path) for path in sorted(set(files))},
        "notebook_source_hashes": notebooks,
        "versions": versions,
    }


def prepare():
    RESULTS.mkdir(exist_ok=True)
    for sample in m.BASE:
        (RESULTS / sample).mkdir(exist_ok=True)
    (RESULTS / "logs").mkdir(exist_ok=True)
    manifest = manifest_for_run()
    path = RESULTS / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError("Manifest/Eingaben geändert; bestehende Ergebnisse bleiben unangetastet.")
    else:
        if any(RESULTS.glob("*/chain_lens_*.npz")):
            raise RuntimeError("Ketten ohne Manifest vorhanden; keine neuen Läufe gestartet.")
        with path.open("x") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
    return manifest


def execute_notebook(path):
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(m.HERE)}}).execute()
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".ipynb",
                                     encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            nbformat.write(notebook, handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run():
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare()
        processes = {}
        logs = []
        try:
            for sample, lenses in manifest["lenses"].items():
                for lens in lenses:
                    log_path = RESULTS / "logs" / f"{sample}_{lens}.log"
                    log = log_path.open("a", buffering=1)
                    logs.append(log)
                    cmd = [sys.executable, "-u", str(m.HERE / "run_fits.py"),
                           "--sample", sample, "--lens", lens]
                    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                    processes[(sample, lens)] = process
                    print(f"Gestartet: {sample} {lens}, PID {process.pid}, Log {log_path}", flush=True)
            while processes:
                for key, process in list(processes.items()):
                    status = process.poll()
                    if status is None:
                        continue
                    if status:
                        raise RuntimeError(f"Fit {key} fehlgeschlagen (Exit {status}); siehe Log.")
                    print(f"Abgeschlossen: {key}", flush=True)
                    del processes[key]
                if processes:
                    time.sleep(10)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                process.wait()
            for log in logs:
                log.close()
        if manifest_for_run() != manifest:
            raise RuntimeError("Eingaben nach den Fits verändert; keine Notebookausführung.")
        for name, digest in manifest["notebook_source_hashes"].items():
            path = m.HERE / name
            if notebook_source_hash(path) != digest:
                raise RuntimeError(f"Notebook-Quelltext verändert: {path}")
            print(f"Notebook wird ausgeführt: {path}", flush=True)
            execute_notebook(path)
        print("Alle Fits und Vergleichsnotebooks abgeschlossen.", flush=True)


if __name__ == "__main__":
    run()
