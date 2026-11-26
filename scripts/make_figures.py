"""Recreate the report figures from saved logs and the selected image panels."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--output', default='figures')
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
out = root / args.output
out.mkdir(parents=True, exist_ok=True)
r = root / 'results'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8,
                     'legend.fontsize': 6.5, 'pdf.fonttype': 42})

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
for name, label in [('mlp', 'MLP'), ('cnn', 'CNN'), ('cnn_shuffled', 'CNN shuffled')]:
    log = pd.read_csv(r / 'q1' / f'{name}_log.csv')
    for ax, metric in zip(axes, ['acc', 'loss']):
        line, = ax.plot(log.epoch, log[f'train_{metric}'], label=f'{label} train')
        ax.plot(log.epoch, log[f'val_{metric}'], '--', color=line.get_color(),
                label=f'{label} val')
axes[0].set_ylabel('Accuracy (%)')
axes[1].set_ylabel('Cross-entropy loss')
for ax in axes:
    ax.set_xlabel('Epoch')
    ax.legend(ncol=2, loc='best')
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out / 'q1a_curves.pdf')
plt.close(fig)

log = pd.read_csv(r / 'q1/memorisation_log.csv')
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
curves = {'clean_acc': 'Clean training labels', 'wrong_label_fit': 'Incorrect labels',
          'original_label_acc': 'Original labels (corrupted subset)', 'val_acc': 'Validation'}
for key, label in curves.items():
    for ax in axes:
        ax.plot(log.epoch, log[key], label=label)
axes[0].set_xlim(0, 30)
axes[0].set_title('Early training')
axes[1].set_title('Full training')
axes[1].legend(loc='center right')
for ax in axes:
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out / 'q1b_memorisation.pdf')
plt.close(fig)

table = pd.read_csv(r / 'q3/representation_results.csv')
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for row in table.itertuples():
    ax.scatter(row.test_clean_mse, row.probe_test_acc, s=20)
    offset = {'ae_2': (-43, 5), 'ae_8': (7, -10), 'ae_32': (7, -8),
              'denoising': (7, 4)}[row.model]
    ax.annotate(row.model, (row.test_clean_mse, row.probe_test_acc),
                xytext=offset, textcoords='offset points')
ax.set_xlabel('Clean test reconstruction MSE')
ax.set_ylabel('Linear-probe test accuracy (%)')
ax.margins(x=0.12, y=0.18)
fig.tight_layout()
fig.savefig(out / 'q3_reconstruction_vs_classification.pdf')
plt.close(fig)

table = pd.read_csv(r / 'q4/svm_sweep.csv')
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
for kernel, part in table.groupby('kernel', sort=False):
    axes[0].semilogx(part.C, part.val_acc, 'o-', label=kernel, markersize=3)
    axes[1].semilogx(part.C, part.support_fraction, 'o-', label=kernel, markersize=3)
for ax in axes:
    ax.set_xlabel('C')
    ax.legend()
    ax.grid(alpha=0.2)
axes[0].set_ylabel('Validation accuracy (%)')
axes[1].set_ylabel('Training support-vector fraction')
fig.tight_layout()
fig.savefig(out / 'q4_svm_sweep.pdf')
plt.close(fig)

examples = pd.read_csv(r / 'q4/boundary_examples.csv')
images = np.load(r / 'q4/boundary_images.npz')['images']
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
fig, axes = plt.subplots(3, 4, figsize=(6.8, 5.0))
for i, row in enumerate(examples.itertuples()):
    ax = axes.flat[i]
    ax.imshow(images[i])
    title = f'{row.source}: {classes[int(row.true_label)]}\nscore {row.pairwise_score:.4f}'
    if pd.notna(row.predicted_label):
        title += f'\nprediction: {classes[int(row.predicted_label)]}'
    ax.set_title(title, fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    if i % 4 == 0:
        ax.set_ylabel(f'{row.class_a} / {row.class_b}', fontsize=7)
fig.tight_layout()
fig.savefig(out / 'q4_boundary_examples.pdf')
plt.close(fig)
print(f'Wrote five figures to {out}')
