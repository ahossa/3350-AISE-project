"""Load the evaluated notebook definitions without writing notebook-run outputs to the project."""
import contextlib
import io
import json
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'AISE3350_RPS1_Project.ipynb'
CELL_IDS = ('cell-004', 'cell-007', 'cell-014', 'cell-015', 'cell-016', 'cell-017',
            'cell-018', 'cell-019', 'cell-021', 'cell-028')


def load_notebook_definitions():
    cells = {cell['id']: cell for cell in json.loads(NOTEBOOK.read_text())['cells']}
    namespace = {'__name__': __name__}
    # The notebook's setup cell writes environment.json. Isolate that output.
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()):
        for cell_id in CELL_IDS:
            source = ''.join(cells[cell_id]['source'])
            exec(compile(source, f'{NOTEBOOK.name}/{cell_id}', 'exec'), namespace)
    return namespace
