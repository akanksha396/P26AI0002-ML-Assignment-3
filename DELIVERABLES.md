# Deliverable check

All four questions have experimental evidence. The accompanying report supplies the interpretation; this file locates the evidence and records limits on the conclusions.

| Requirement | Evidence |
|---|---|
| Common stratified split and numeric-roll-number seed | `splits/cifar10_split.npz`, notebook setup |
| Q1(a): reason, comparison, parameters and training budget | Q1 model definitions, `results/q1/settings_a.json`, `summary_a.csv`, `test_results.csv` |
| Q1(a): train/validation curves | `results/q1/*_log.csv`, `figures/q1a_curves.pdf` |
| Q1(b): examples that should not generalise, sufficient capacity and training trajectory | `memorisation_split.npz`, `settings_b.json`, `memorisation_log.csv`, `figures/q1b_memorisation.pdf` |
| Q2(a): fairness and model comparison | Same criterion established for Q1, reused clean checkpoints; `results/q2/test_results.csv` |
| Q2(b): pixel-preserving spatial disturbance and retraining both models | Q1 shuffled CNN plus Q2 shuffled MLP; saved pixel order and logs |
| Q2(c): local structure versus global arrangement | Fixed 8×8 block permutation, both retrained models and prediction files |
| Q2: errors and confidence | Six-condition `test_results.csv`, including mean confidence on errors and high-confidence error rate |
| Q3(a): three bottlenecks, counts and validation reconstruction | `results/q3/autoencoders.csv`, settings and per-model logs |
| Q3(a): selected model test reconstruction | `representation_results.csv`, selected clean model `ae_32` |
| Q3(b): corruption, label-free denoising fit, frozen CNN comparison | `settings.json`, `denoising_log.csv`, `denoising_results.csv`, checkpoints and predictions |
| Q3(c): frozen representations and test comparison | Probe checkpoints/logs/predictions, `representation_results.csv`, scatter figure |
| Q4(a): at least 5 C values and 3 kernels including RBF | Full 15-row `svm_sweep.csv`, `figures/q4_svm_sweep.pdf`, `svm_result.json` |
| Q4(b): 3 difficult pairs, training support vectors and near-boundary test examples with scores | `boundary_examples.csv`, `boundary_images.npz`, `figures/q4_boundary_examples.pdf`, confusion matrix |
| Q4(c): validation-selected clustering, test ARI/NMI and contingency | `clustering_validation.csv`, `clustering_result.json`, `cluster_contingency.csv` |
| Q4(c): quantitative classification/clustering disagreement | `classification_vs_clustering.csv`, cluster prediction/mapping file |
| Reproducibility | Executed notebook, checkpoints, configs, logs, environment, scripts and README commands |

## Interpretation limits to retain in the report

- Parameter counts and update budgets are similar for Q1/Q2; FLOPs and architecture are not identical. The CNN permutation control holds architecture fixed. One run per condition does not establish statistical significance.
- Q2's expected MLP stability was stated before its shuffled run. The shuffled CNN had already run in Q1; its result must not be presented as a new blind prediction. The block experiment distinguishes preservation of within-block structure from a pixel permutation, but block boundaries also change.
- The noisy-label MLP reaches 100% training accuracy. Useful learning appears early, while memorisation increases gradually; the data do not establish a sharp onset time.
- Q3's autoencoders use a fixed short budget of eight epochs, not converged optima. The 512- and 2,048-value bottlenecks have very close reconstruction errors. Bottleneck-adjacent layers necessarily change parameter count.
- Denoising improves classification over noisy input, but the clean autoencoder baseline gives higher classification accuracy despite worse denoising MSE. The report must include this outcome.
- Q4's frozen representation was supervised in Q1. Clustering does not use labels during fitting or cluster-count selection; it is not an end-to-end unsupervised representation-learning experiment.
- Q4 image scores are one-versus-one decision scores, not probabilities or distances comparable across different kernels. The six displayed training examples have nonzero coefficients in their corresponding pairwise classifiers. A near-zero pair score can coexist with a third-class multiclass prediction; the examples show that explicitly.
- Cluster-mapped recall is a secondary diagnostic using training-majority labels, not a replacement for ARI/NMI. Zero mapped recall does not mean all information about that class is absent from the representation.

The final PDF needs the repository URL and code commit hash. No new training is needed to fill those fields.
