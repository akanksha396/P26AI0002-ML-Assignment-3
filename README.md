# Machine Learning Assignment 3

Akanksha Tiwari · P26AI0002 · School of AI and DS, IIT Jodhpur

CIFAR-10 experiments for Q1–Q4. The notebook includes the executed results. Model checkpoints, logs, predictions and fixed splits are included; CIFAR-10 itself is downloaded separately.

## Contents

- `P26AI0002_ML_ASSIGNMENT_3.ipynb`: complete experiment code and outputs, in execution order.
- `splits/cifar10_split.npz`: fixed 45,000/5,000 training/validation split, seed 260002.
- `results/q1` through `results/q4`: settings, final logs, selected checkpoints, predictions and tables.
- `figures`: report figures regenerated from the saved evidence.
- `scripts/run_all.py`: execute the notebook code from a fresh process.
- `scripts/make_figures.py`: recreate all report plots without retraining or downloading CIFAR-10.
- `scripts/check_results.py`: verify split integrity and recompute reported scores from predictions.
- `environment.yml`: versions read from the experiment's `mirnet` environment.
- `DELIVERABLES.md`: question-by-question evidence map and limitations.

## Environment

The experiments ran on Windows with Python 3.10.18, an NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.11.0+cu128 and CUDA runtime 12.8. The environment file lists the packages used, rather than unrelated packages from `mirnet`.

From the repository root:

```powershell
conda env create -f environment.yml
conda activate ml-assignment3
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

An existing matching `mirnet` environment can be used with `conda activate mirnet`.

## Reproduce the experiments

```powershell
python scripts/run_all.py --output reproduced
```

Run from the repository folder. CIFAR-10 will be downloaded into `data/` if missing. To avoid downloading it again, copy the existing `cifar-10-batches-py` folder into `data/`, or place `cifar-10-python.tar.gz` there. The saved split is copied into the new run. All questions execute sequentially, including Q1 models reused by Q2–Q4. New outputs go into `reproduced/`; the submitted evidence is not overwritten.

Alternatively, open the notebook in the matching environment and run its cells in order from the repository root. This writes to the original `results/` and `figures/` paths, so use the script above when preserving the submitted run.

The experiments use fixed seeds, but did not enable PyTorch's deterministic-algorithm mode. Fresh GPU runs can differ slightly from the submitted values. Saved predictions reproduce the reported accuracy and clustering statistics; saved checkpoints and logs identify the submitted run. No multi-seed uncertainty is claimed.

## Verify saved results and rebuild figures

```powershell
python scripts/check_results.py
python scripts/make_figures.py --output figures_rebuilt
```

These commands do not retrain models. The 12 selected Q4 image panels are included in `results/q4/boundary_images.npz`, in the row order of `boundary_examples.csv`, so the boundary figure does not require the dataset download.

## Experiment choices

Q1/Q2 classifiers use the same split, normalization, Adam settings, batch size and 30-epoch budget. Their parameter counts are 411,146 (MLP) and 422,698 (CNN). Checkpoints use highest validation accuracy, earliest tie. Q1(b) uses a separate larger MLP and 4,000 training examples, with 1,200 labels changed to guaranteed wrong classes.

Q2 reuses Q1's clean models and pixel-shuffled CNN. One fixed spatial permutation moves RGB pixels together; the block permutation moves 8×8 blocks. The same transformations are used for training, validation and testing.

Q3 uses full training data, bottlenecks of 128/512/2,048 values, 8 epochs per autoencoder and 15 epochs per linear probe. Denoising uses clipped Gaussian noise with standard deviation 0.2 in [0,1] pixel units. Validation and test corruption generators have seeds 260012 and 260032 respectively; training corruption uses seed 260022. Encoder weights stay frozen during linear-probe training.

Q4 fixes the Q1 clean CNN's 160-dimensional hidden features. A stratified 3,000-image training subset is used for every SVM and clustering fit. Feature scaling is fitted only on this subset. The subset and features are saved. This is clustering without labels during its fit, but the fixed representation itself was learned with labels. Cluster-to-class mapping uses training labels only after clustering.

## Main test results

| Experiment | Result |
|---|---:|
| Clean MLP / CNN accuracy | 52.82% / 75.90% |
| Pixel-shuffled MLP / CNN accuracy | 52.33% / 51.39% |
| Block-shuffled MLP / CNN accuracy | 52.34% / 66.32% |
| Corrupted / clean-AE-restored / denoising-AE-restored accuracy | 23.50% / 44.58% / 41.73% |
| Selected SVM (linear, C=0.01) accuracy | 75.89% |
| Clustering ARI / NMI | 0.3017 / 0.4547 |

See the CSV files for unrounded values. The final PDF is supplied separately after adding the repository URL and code commit hash to page 1.
