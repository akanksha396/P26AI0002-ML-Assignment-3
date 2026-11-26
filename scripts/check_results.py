"""Check saved evidence without retraining or loading the dataset."""
import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

root = Path(__file__).resolve().parents[1]
r = root / 'results'

def check(value, expected):
    assert np.isclose(value, expected, atol=1e-5), (value, expected)

split = np.load(root / 'splits/cifar10_split.npz')
train, val = split['train_idx'], split['val_idx']
assert int(split['seed']) == 260002
assert len(train) == 45000 and len(val) == 5000
assert np.array_equal(np.sort(np.r_[train, val]), np.arange(50000))
mem = np.load(r / 'q1/memorisation_split.npz')
assert np.isin(mem['indices'], train).all()
assert len(np.unique(mem['indices'])) == 4000
assert mem['noisy'].sum() == 1200
assert np.all(mem['training_labels'][mem['noisy']] != mem['true_labels'][mem['noisy']])
assert np.array_equal(mem['training_labels'][~mem['noisy']], mem['true_labels'][~mem['noisy']])
subset = np.load(r / 'q4/training_indices.npy')
assert len(np.unique(subset)) == 3000 and np.isin(subset, train).all()
features = np.load(r / 'q4/features.npz')
assert np.array_equal(np.bincount(features['train_labels']), np.full(10, 300))
assert features['train'].shape == (3000, 160)
for path in [r / 'q1/pixel_order.npy', r / 'q2/block_pixel_order.npy']:
    assert np.array_equal(np.sort(np.load(path)), np.arange(1024))

q2 = pd.read_csv(r / 'q2/test_results.csv')
for row in q2.itertuples():
    p = np.load(r / 'q2' / f'{row.model}_{row.condition}_predictions.npz')
    correct = p['predictions'] == p['labels']
    assert len(correct) == 10000
    check(100 * correct.mean(), row.test_acc)
    check((~correct).sum(), row.errors)
    check(100 * p['confidence'][correct].mean(), row.confidence_correct)
    check(100 * p['confidence'][~correct].mean(), row.confidence_wrong)
    check(100 * ((~correct) & (p['confidence'] >= 0.9)).mean(), row.confident_error_pct)
q1 = pd.read_csv(r / 'q1/test_results.csv')
for row in q1.itertuples():
    model = 'cnn' if row.model == 'cnn_shuffled' else row.model
    condition = 'pixels' if row.model == 'cnn_shuffled' else 'clean'
    reused = q2[(q2.model == model) & (q2.condition == condition)].iloc[0]
    check(row.test_acc, reused.test_acc)
    check(row.test_loss, reused.test_loss)

for row in pd.read_csv(r / 'q3/representation_results.csv').itertuples():
    p = np.load(r / 'q3' / f'{row.model}_probe_predictions.npz')
    check(100 * (p['predictions'] == p['labels']).mean(), row.probe_test_acc)
for row in pd.read_csv(r / 'q3/denoising_results.csv').itertuples():
    p = np.load(r / 'q3' / f'{row.input}_classification.npz')
    check(100 * (p['predictions'] == p['labels']).mean(), row.test_acc)

p = np.load(r / 'q4/svm_test_predictions.npz')
svm = json.loads((r / 'q4/svm_result.json').read_text())
check(100 * (p['predictions'] == p['labels']).mean(), svm['test_acc'])
sweep = pd.read_csv(r / 'q4/svm_sweep.csv')
assert len(sweep) == 15 and sweep.groupby('kernel').size().eq(5).all()
best = sweep.loc[sweep.val_acc.idxmax()]
assert best.kernel == svm['kernel'] and best.C == svm['C']
c = np.load(r / 'q4/cluster_predictions.npz')
clustering = json.loads((r / 'q4/clustering_result.json').read_text())
check(adjusted_rand_score(c['labels'], c['clusters']), clustering['test_ARI'])
check(normalized_mutual_info_score(c['labels'], c['clusters']), clustering['test_NMI'])
check(100 * (c['mapped_predictions'] == c['labels']).mean(), clustering['mapped_test_acc'])
contingency = pd.read_csv(r / 'q4/cluster_contingency.csv', index_col=0)
assert contingency.to_numpy().sum() == 10000
assert np.array_equal(contingency.sum(axis=1).to_numpy(), np.full(10, 1000))
examples = pd.read_csv(r / 'q4/boundary_examples.csv')
images = np.load(r / 'q4/boundary_images.npz')['images']
assert len(examples) == len(images) == 12
assert len(examples.groupby(['class_a', 'class_b'])) == 3

notebook = json.loads((root / 'P26AI0002_ML_ASSIGNMENT_3.ipynb').read_text(encoding='utf-8'))
for i, cell in enumerate(notebook['cells']):
    if cell['cell_type'] == 'code':
        ast.parse(''.join(cell['source']))
        assert not any(o.get('output_type') == 'error' for o in cell.get('outputs', [])), i
print('PASS: splits, subsets, permutations, prediction scores, model selection, ARI/NMI, panels and notebook syntax.')
