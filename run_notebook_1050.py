"""Run NRE_home_build.ipynb from top to bottom without Jupyter open (used by run_notebook_1050.sbatch).

The input notebook is only read. The executed copy, with all outputs and figures, goes to a second file that is
rewritten after every code cell, so you can look at it while the job runs. If a cell fails, the run stops there and the error
is in the executed copy. Trained networks are saved as they finish, so a rerun loads them instead of retraining.

    python run_notebook_1050.py INPUT.ipynb OUTPUT.ipynb
"""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

src, dst = sys.argv[1:3]
assert os.path.abspath(src) != os.path.abspath(dst), "the executed copy must be a different file"
nb = nbformat.read(src, as_version=4)
for c in nb.cells:                                  # start clean, so old outputs can't be mistaken for new ones
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
t0 = time.time()


def save():
    nbformat.write(nb, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def report(cell, cell_index, **kwargs):
    save()
    print(f"[{(time.time() - t0) / 60:6.1f} min] cell {cell_index} done: {cell.source.splitlines()[0][:90]}", flush=True)


client = NotebookClient(nb, timeout=None, kernel_name="python3", on_cell_executed=report,
                        resources={"metadata": {"path": os.path.dirname(os.path.abspath(src))}})
try:
    client.execute()
    print(f"finished in {(time.time() - t0) / 60:.0f} min: {dst}", flush=True)
finally:
    save()
