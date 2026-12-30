"""Wait for the isolated measurement, then freeze inputs and run the five fits."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path("/home/rhoffmann/MA")
MEASUREMENT = ROOT / "G2L/G2LShearProfile_correctedZ.ipynb"
RUN = ROOT / "correctedZ/mcmc"


def process_start_ticks(pid):
    stat = Path(f"/proc/{pid}/stat")
    try:
        contents = stat.read_text()
    except FileNotFoundError:
        return None
    fields = contents.rsplit(")", 1)[1].split()
    if fields[0] == "Z":
        return None
    return int(fields[19])


def verify_completed_notebook(path):
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if cell.execution_count is None:
            raise RuntimeError(f"Notebook unvollständig: {path}, Zelle {cell.get('id')}")
        for output in cell.outputs:
            if output.output_type == "error":
                raise RuntimeError(f"Notebookfehler: {path}, Zelle {cell.get('id')}: "
                                   f"{output.ename}: {output.evalue}")
    print(f"Notebook vollständig: {path}", flush=True)


def update_measurement_descriptions():
    sys.path.insert(0, str(ROOT / "G2L"))
    from create_corrected_z_notebooks import update_measurement_descriptions as update

    notebook = nbformat.read(MEASUREMENT, as_version=4)
    update(notebook)
    nbformat.write(notebook, MEASUREMENT)


def run_notebook(path):
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    with client.setup_kernel():
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            print(f"{path.name}: Zelle {index} ({cell.get('id')})", flush=True)
            try:
                client.execute_cell(cell, index)
            finally:
                nbformat.write(notebook, path)
    verify_completed_notebook(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-pid", type=int, required=True)
    parser.add_argument("--measurement-start-ticks", type=int, required=True)
    args = parser.parse_args()
    print(f"Warte auf Messprozess {args.measurement_pid}", flush=True)
    while process_start_ticks(args.measurement_pid) == args.measurement_start_ticks:
        time.sleep(20)
    verify_completed_notebook(MEASUREMENT)
    update_measurement_descriptions()
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    subprocess.run([sys.executable, str(ROOT / "Modelling/prepare_corrected_z_fit.py")],
                   check=True, env=env)
    manifest = json.loads((RUN / "manifest.json").read_text())
    jobs = []
    for lens in manifest["lenses"]:
        log = (RUN / f"{lens}.log").open("w", buffering=1)
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "Modelling/run_mcmc_corrected_z.py"),
             "--lens", lens], stdout=log, stderr=subprocess.STDOUT, env=env,
        )
        jobs.append((lens, process, log))
        print(f"MCMC {lens}: PID {process.pid}", flush=True)
    failures = []
    for lens, process, log in jobs:
        code = process.wait()
        log.close()
        print(f"MCMC {lens}: Returncode {code}", flush=True)
        if code:
            failures.append((lens, code))
    if failures:
        raise RuntimeError(f"MCMC-Läufe fehlgeschlagen: {failures}")
    os.environ.update({key: env[key] for key in
                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    run_notebook(ROOT / "Modelling/Compare/CompareG2L_correctedZ.ipynb")
    run_notebook(ROOT / "Modelling/G2LTheory_correctedZ.ipynb")
    print("CorrectedZ-Pipeline abgeschlossen.", flush=True)


if __name__ == "__main__":
    main()
