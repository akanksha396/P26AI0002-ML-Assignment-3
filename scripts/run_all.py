"""Run the submitted notebook in order without overwriting the reported results."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from IPython.display import display

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='reproduced')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
out = (root / args.output).resolve()
if out == root:
    raise ValueError('Use a separate output directory to preserve submitted results.')
out.mkdir(parents=True, exist_ok=True)
(out / 'splits').mkdir(exist_ok=True)
shutil.copy2(root / 'splits/cifar10_split.npz', out / 'splits/cifar10_split.npz')
notebook = json.loads((root / 'P26AI0002_ML_ASSIGNMENT_3.ipynb').read_text(encoding='utf-8'))
os.chdir(out)
scope = {'__name__': '__main__', 'display': display, 'dataset_path': root / 'data'}
for number, cell in enumerate(notebook['cells']):
    if cell['cell_type'] != 'code':
        continue
    code = ''.join(cell['source'])
    if not code.strip():
        continue
    code = re.sub(r'data_dir\s*=\s*Path\([\"\']data[\"\']\)',
                  'data_dir = dataset_path', code)
    print(f'\nRunning notebook cell {number}', flush=True)
    exec(compile(code, f'notebook_cell_{number}', 'exec'), scope)
print(f'\nNew results are in {out}')
