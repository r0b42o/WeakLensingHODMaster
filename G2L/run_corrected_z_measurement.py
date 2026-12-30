"""Execute the correctedZ measurement notebook, persisting every completed cell."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PATH = Path("/home/rhoffmann/MA/G2L/G2LShearProfile_correctedZ.ipynb")
os.environ.update({
    "OMP_NUM_THREADS": "50",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
})
notebook = nbformat.read(PATH, as_version=4)
client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                        resources={"metadata": {"path": str(PATH.parent)}})
with client.setup_kernel():
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        print(f"Starting cell {index}: {cell.get('id', '')}", flush=True)
        try:
            client.execute_cell(cell, index)
        finally:
            nbformat.write(notebook, PATH)
        print(f"Completed cell {index}: {cell.get('id', '')}", flush=True)
