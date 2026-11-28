# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `aea7fccec22eab275a46ebf7a2563432b4f6cf83`.
Adapter/statistics source SHA-256: `a51978b66e92ce98f166ed6c76486b02190f1cf7d98374abe9c31c86cd283844`.
Execution resources: CPU; legacy manifest (GPU used: False).
The run contains **252 unique variant run IDs** across 2 datasets, 7 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes partitions without reshuffling; those partitions were collected from disjoint groups of contributors. Each seed uses 800 rows sampled without replacement from the official training partition using indices independent of target values, while retaining the complete official test partition. Features are standardized using only the training partition. Target arrays are not passed to estimator adapters; target use follows the experiment-specific notes below.

**Provenance erratum:** The raw v1 limitations list incorrectly described both datasets as scikit-learn-bundled. The dataset table and file receipts are authoritative: Wine is the scikit-learn copy; Digits uses the official UCI files. No measured observations were changed.

## Attempt history

- `e3b26ea6bfdb` — failed_before_artifact_creation: KeyError: raw_dim while dispatching KMeans; shared fit helper accessed a reconstruction-only setting.
- `c850bab9702d` — failed_before_artifact_creation: FastICA failed with a NaN entry on the high-dimensional Digits LM10 expansion.
- `aea7fccec22e` — completed_but_superseded: Unbounded held-out higher-order features yielded extremely large Digits NAIVE reconstruction errors; retained in cross_family_real_v1.

## Execution quality flags

- Estimator non-convergence flags by method: FastICA: 8.
- MLP iteration-limit flags: 9 observations.
- Warning-bearing observations by method: FastICA: 8, MLPRegressor_autoencoder: 9.
- Reconstruction MSE above 1e6: 9 observations (examples: digits/PCA/NAIVE=1.55e+65, digits/FastICA/NAIVE=1.55e+65, digits/MLPRegressor_autoencoder/NAIVE=5.76e+64, digits/PCA/NAIVE=2.17e+65, digits/FastICA/NAIVE=2.17e+65). These outputs remain recorded and should not be interpreted as stable estimator performance without a separate numerical audit.

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| IsolationForest | LM10 | average_precision | 3 | 0.0735567 ± 0.00265772 | 0.0709143 | 0.0762294 |
| IsolationForest | LM10 | roc_auc | 3 | 0.383892 ± 0.0233681 | 0.360147 | 0.406864 |
| IsolationForest | LM5 | average_precision | 3 | 0.0745803 ± 0.00599497 | 0.0677363 | 0.0789019 |
| IsolationForest | LM5 | roc_auc | 3 | 0.388953 ± 0.0548381 | 0.326207 | 0.427702 |
| IsolationForest | MOM10 | average_precision | 3 | 0.0685988 ± 0.00457267 | 0.0635448 | 0.0724496 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.333168 ± 0.0493227 | 0.278609 | 0.374597 |
| IsolationForest | MOM5 | average_precision | 3 | 0.0736252 ± 0.0050332 | 0.0678268 | 0.0768655 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.380479 ± 0.0460305 | 0.32763 | 0.411802 |
| IsolationForest | NAIVE | average_precision | 3 | 0.0747788 ± 0.00533855 | 0.0686241 | 0.0781554 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.390972 ± 0.0476832 | 0.336083 | 0.422171 |
| IsolationForest | ORIGINAL | average_precision | 3 | 0.0725575 ± 0.00422369 | 0.0688595 | 0.0771602 |
| IsolationForest | ORIGINAL | roc_auc | 3 | 0.371726 ± 0.036342 | 0.337957 | 0.410185 |
| LocalOutlierFactor | LM10 | average_precision | 3 | 0.0902223 ± 0.00845473 | 0.0804614 | 0.0952647 |
| LocalOutlierFactor | LM10 | roc_auc | 3 | 0.456918 ± 0.0440643 | 0.406733 | 0.489271 |
| LocalOutlierFactor | LM5 | average_precision | 3 | 0.0902223 ± 0.00845473 | 0.0804614 | 0.0952647 |
| LocalOutlierFactor | LM5 | roc_auc | 3 | 0.456918 ± 0.0440643 | 0.406733 | 0.489271 |
| LocalOutlierFactor | MOM10 | average_precision | 3 | 0.0922656 ± 0.0107241 | 0.0799043 | 0.0990819 |
| LocalOutlierFactor | MOM10 | roc_auc | 3 | 0.462204 ± 0.0509011 | 0.403981 | 0.498275 |
| LocalOutlierFactor | MOM5 | average_precision | 3 | 0.0906071 ± 0.00846096 | 0.0808498 | 0.0959156 |
| LocalOutlierFactor | MOM5 | roc_auc | 3 | 0.457313 ± 0.0430598 | 0.408166 | 0.48841 |
| LocalOutlierFactor | NAIVE | average_precision | 3 | 0.0901622 ± 0.00845648 | 0.0804013 | 0.095278 |
| LocalOutlierFactor | NAIVE | roc_auc | 3 | 0.456768 ± 0.0440849 | 0.406524 | 0.488972 |
| LocalOutlierFactor | ORIGINAL | average_precision | 3 | 0.0902282 ± 0.00845691 | 0.0804649 | 0.0952749 |
| LocalOutlierFactor | ORIGINAL | roc_auc | 3 | 0.456939 ± 0.0440706 | 0.406743 | 0.489281 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | heldout_ari | 3 | 0.424365 ± 0.0330441 | 0.39763 | 0.461309 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | heldout_ari | 3 | 0.431347 ± 0.0313017 | 0.401875 | 0.464203 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | heldout_ari | 3 | 0.452274 ± 0.0893809 | 0.37092 | 0.547952 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | heldout_ari | 3 | 0.490123 ± 0.0526506 | 0.4544 | 0.550587 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | heldout_ari | 3 | 0.465666 ± 0.0150261 | 0.451223 | 0.481215 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | heldout_ari | 3 | 0.47406 ± 0.0587235 | 0.42286 | 0.538161 |
| KernelDensity | LM10 | bandwidth | 3 | 0.903563 ± 0.0162302 | 0.886372 | 0.918622 |
| KernelDensity | LM10 | heldout_mean_log_density | 3 | -4.61874 ± 0.0206562 | -4.63536 | -4.59561 |
| KernelDensity | LM5 | bandwidth | 3 | 0.898646 ± 0.0140619 | 0.883491 | 0.911271 |
| KernelDensity | LM5 | heldout_mean_log_density | 3 | -4.61822 ± 0.0208665 | -4.6349 | -4.59482 |
| KernelDensity | MOM10 | bandwidth | 3 | 1.53678 ± 0.0143466 | 1.52033 | 1.54669 |
| KernelDensity | MOM10 | heldout_mean_log_density | 3 | -4.71124 ± 0.0222082 | -4.73092 | -4.68716 |
| KernelDensity | MOM5 | bandwidth | 3 | 1.1032 ± 0.211224 | 0.862136 | 1.25585 |
| KernelDensity | MOM5 | heldout_mean_log_density | 3 | -4.64585 ± 0.0492319 | -4.68224 | -4.58983 |
| KernelDensity | NAIVE | bandwidth | 3 | 0.904992 ± 0.00844857 | 0.895304 | 0.910829 |
| KernelDensity | NAIVE | heldout_mean_log_density | 3 | -4.6189 ± 0.0216188 | -4.63588 | -4.59456 |
| KernelDensity | ORIGINAL | bandwidth | 3 | 0.76839 ± 0.00717332 | 0.760164 | 0.773346 |
| KernelDensity | ORIGINAL | heldout_mean_log_density | 3 | -4.60675 ± 0.0220074 | -4.62493 | -4.58228 |
| FastICA | LM10 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | LM10 | iterations | 3 | 348.667 ± 564.093 | 18 | 1000 |
| FastICA | LM10 | reconstruction_mse | 3 | 1840.08 ± 2935.04 | 0.91367 | 5224.93 |
| FastICA | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | LM5 | iterations | 3 | 41.6667 ± 32.5935 | 15 | 78 |
| FastICA | LM5 | reconstruction_mse | 3 | 1.32262 ± 1.24576 | 0.379223 | 2.73475 |
| FastICA | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| FastICA | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | MOM10 | iterations | 3 | 61 ± 83.2346 | 9 | 157 |
| FastICA | MOM10 | reconstruction_mse | 3 | 10433.2 ± 17586.6 | 3.0199 | 30737.9 |
| FastICA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| FastICA | MOM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | MOM5 | iterations | 3 | 501.667 ± 470.94 | 64 | 1000 |
| FastICA | MOM5 | reconstruction_mse | 3 | 1.84982 ± 2.02588 | 0.433691 | 4.17038 |
| FastICA | MOM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | converged | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | iterations | 3 | 672 ± 568.113 | 16 | 1000 |
| FastICA | NAIVE | reconstruction_mse | 3 | 1.23816e+65 ± 1.11523e+65 | 1.51484e+62 | 2.16756e+65 |
| FastICA | NAIVE | warning_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | ORIGINAL | iterations | 3 | 81 ± 41.0731 | 34 | 110 |
| FastICA | ORIGINAL | reconstruction_mse | 3 | 0.457977 ± 0.0265439 | 0.427355 | 0.474432 |
| FastICA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM10 | reconstruction_mse | 3 | 1819.62 ± 2868.7 | 0.815317 | 5126.61 |
| PCA | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM5 | reconstruction_mse | 3 | 1.29419 ± 1.19747 | 0.379223 | 2.64948 |
| PCA | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM10 | reconstruction_mse | 3 | 10726.1 ± 18094.5 | 2.34128 | 31617.5 |
| PCA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM5 | reconstruction_mse | 3 | 1.84854 ± 2.06757 | 0.386174 | 4.21403 |
| PCA | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | NAIVE | reconstruction_mse | 3 | 1.23816e+65 ± 1.11523e+65 | 1.51484e+62 | 2.16756e+65 |
| PCA | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | ORIGINAL | reconstruction_mse | 3 | 0.369866 ± 0.0153781 | 0.352285 | 0.380813 |
| PCA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | iterations | 3 | 17.3333 ± 1.52753 | 16 | 19 |
| MLPRegressor_autoencoder | LM10 | reconstruction_mse | 3 | 1118.15 ± 1903.12 | 1.1625 | 3315.58 |
| MLPRegressor_autoencoder | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM5 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM5 | iterations | 3 | 16.3333 ± 0.57735 | 16 | 17 |
| MLPRegressor_autoencoder | LM5 | reconstruction_mse | 3 | 1.13867 ± 0.338795 | 0.93812 | 1.52983 |
| MLPRegressor_autoencoder | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM10 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM10 | iterations | 3 | 16.6667 ± 1.1547 | 16 | 18 |
| MLPRegressor_autoencoder | MOM10 | reconstruction_mse | 3 | 2498.06 ± 4212.81 | 1.55169 | 7362.02 |
| MLPRegressor_autoencoder | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM5 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM5 | iterations | 3 | 16.3333 ± 1.52753 | 15 | 18 |
| MLPRegressor_autoencoder | MOM5 | reconstruction_mse | 3 | 1.18348 ± 0.41215 | 0.919065 | 1.65837 |
| MLPRegressor_autoencoder | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | iterations | 3 | 16.3333 ± 0.57735 | 16 | 17 |
| MLPRegressor_autoencoder | NAIVE | reconstruction_mse | 3 | 3.01815e+64 ± 2.88603e+64 | 4.8232e+61 | 5.75732e+64 |
| MLPRegressor_autoencoder | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | iterations | 3 | 19.6667 ± 6.35085 | 16 | 27 |
| MLPRegressor_autoencoder | ORIGINAL | reconstruction_mse | 3 | 0.870723 ± 0.14029 | 0.708732 | 0.952516 |
| MLPRegressor_autoencoder | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| IsolationForest | LM10 | average_precision | 3 | 0.380389 ± 0.0838693 | 0.325521 | 0.476933 |
| IsolationForest | LM10 | roc_auc | 3 | 0.668376 ± 0.0985541 | 0.579487 | 0.774359 |
| IsolationForest | LM5 | average_precision | 3 | 0.389584 ± 0.0634259 | 0.323166 | 0.44952 |
| IsolationForest | LM5 | roc_auc | 3 | 0.675214 ± 0.0864728 | 0.576068 | 0.735043 |
| IsolationForest | MOM10 | average_precision | 3 | 0.402745 ± 0.065586 | 0.337649 | 0.468811 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.68433 ± 0.0427464 | 0.641026 | 0.726496 |
| IsolationForest | MOM5 | average_precision | 3 | 0.384538 ± 0.0527551 | 0.340731 | 0.443099 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.654701 ± 0.0998062 | 0.54359 | 0.736752 |
| IsolationForest | NAIVE | average_precision | 3 | 0.391043 ± 0.0297432 | 0.367503 | 0.424471 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.672934 ± 0.0569601 | 0.611966 | 0.724786 |
| IsolationForest | ORIGINAL | average_precision | 3 | 0.409277 ± 0.029423 | 0.375488 | 0.429243 |
| IsolationForest | ORIGINAL | roc_auc | 3 | 0.680342 ± 0.0947601 | 0.57094 | 0.736752 |
| LocalOutlierFactor | LM10 | average_precision | 3 | 0.268142 ± 0.0518441 | 0.237867 | 0.328005 |
| LocalOutlierFactor | LM10 | roc_auc | 3 | 0.42849 ± 0.127809 | 0.319658 | 0.569231 |
| LocalOutlierFactor | LM5 | average_precision | 3 | 0.269842 ± 0.049418 | 0.240717 | 0.326901 |
| LocalOutlierFactor | LM5 | roc_auc | 3 | 0.435328 ± 0.120514 | 0.328205 | 0.565812 |
| LocalOutlierFactor | MOM10 | average_precision | 3 | 0.291654 ± 0.0180907 | 0.274095 | 0.310233 |
| LocalOutlierFactor | MOM10 | roc_auc | 3 | 0.505413 ± 0.0145383 | 0.488889 | 0.516239 |
| LocalOutlierFactor | MOM5 | average_precision | 3 | 0.262145 ± 0.0314508 | 0.238952 | 0.297943 |
| LocalOutlierFactor | MOM5 | roc_auc | 3 | 0.430199 ± 0.0815751 | 0.364103 | 0.521368 |
| LocalOutlierFactor | NAIVE | average_precision | 3 | 0.260433 ± 0.036363 | 0.235076 | 0.302095 |
| LocalOutlierFactor | NAIVE | roc_auc | 3 | 0.422222 ± 0.101461 | 0.34359 | 0.536752 |
| LocalOutlierFactor | ORIGINAL | average_precision | 3 | 0.249838 ± 0.0217607 | 0.232753 | 0.274336 |
| LocalOutlierFactor | ORIGINAL | roc_auc | 3 | 0.390313 ± 0.0796723 | 0.338462 | 0.482051 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | heldout_ari | 3 | 0.372417 ± 0.0116425 | 0.364524 | 0.385788 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | heldout_ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | heldout_ari | 3 | 0.423075 ± 0.0375238 | 0.38354 | 0.458197 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | heldout_ari | 3 | 0.829518 ± 0.0525194 | 0.777493 | 0.882519 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | heldout_ari | 3 | 0.765302 ± 0.109533 | 0.638824 | 0.828541 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | heldout_ari | 3 | 0.813643 ± 0.0308011 | 0.778225 | 0.834162 |
| KernelDensity | LM10 | bandwidth | 3 | 0.808464 ± 0.0088186 | 0.802785 | 0.818624 |
| KernelDensity | LM10 | heldout_mean_log_density | 3 | -3.64628 ± 0.0569477 | -3.68396 | -3.58077 |
| KernelDensity | LM5 | bandwidth | 3 | 0.796105 ± 0.00779204 | 0.788592 | 0.804149 |
| KernelDensity | LM5 | heldout_mean_log_density | 3 | -3.64019 ± 0.055594 | -3.67717 | -3.57626 |
| KernelDensity | MOM10 | bandwidth | 3 | 1.5229 ± 0.0156727 | 1.50726 | 1.53861 |
| KernelDensity | MOM10 | heldout_mean_log_density | 3 | -4.04112 ± 0.0272718 | -4.06609 | -4.01202 |
| KernelDensity | MOM5 | bandwidth | 3 | 1.11866 ± 0.0362793 | 1.0791 | 1.15037 |
| KernelDensity | MOM5 | heldout_mean_log_density | 3 | -3.81886 ± 0.0539126 | -3.85986 | -3.75779 |
| KernelDensity | NAIVE | bandwidth | 3 | 0.896816 ± 0.00922947 | 0.887609 | 0.906068 |
| KernelDensity | NAIVE | heldout_mean_log_density | 3 | -3.69354 ± 0.0511936 | -3.72737 | -3.63464 |
| KernelDensity | ORIGINAL | bandwidth | 3 | 0.761448 ± 0.00783634 | 0.75363 | 0.769303 |
| KernelDensity | ORIGINAL | heldout_mean_log_density | 3 | -3.62232 ± 0.0624096 | -3.66142 | -3.55034 |
| FastICA | LM10 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | LM10 | iterations | 3 | 337.333 ± 573.887 | 5 | 1000 |
| FastICA | LM10 | reconstruction_mse | 3 | 0.717985 ± 0.41156 | 0.247514 | 1.01131 |
| FastICA | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | iterations | 3 | 338 ± 573.312 | 5 | 1000 |
| FastICA | LM5 | reconstruction_mse | 3 | 0.270191 ± 0.0398889 | 0.225124 | 0.30096 |
| FastICA | LM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | MOM10 | iterations | 3 | 8.66667 ± 0.57735 | 8 | 9 |
| FastICA | MOM10 | reconstruction_mse | 3 | 0.934992 ± 0.291998 | 0.604127 | 1.15663 |
| FastICA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| FastICA | MOM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | MOM5 | iterations | 3 | 340 ± 571.58 | 8 | 1000 |
| FastICA | MOM5 | reconstruction_mse | 3 | 0.241661 ± 0.00689425 | 0.233709 | 0.245957 |
| FastICA | MOM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | iterations | 3 | 342 ± 569.846 | 12 | 1000 |
| FastICA | NAIVE | reconstruction_mse | 3 | 0.226032 ± 0.00233068 | 0.223408 | 0.227861 |
| FastICA | NAIVE | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | ORIGINAL | iterations | 3 | 9.33333 ± 1.1547 | 8 | 10 |
| FastICA | ORIGINAL | reconstruction_mse | 3 | 0.181028 ± 0.00475659 | 0.177982 | 0.186509 |
| FastICA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM10 | reconstruction_mse | 3 | 0.717985 ± 0.41156 | 0.247514 | 1.01131 |
| PCA | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM5 | reconstruction_mse | 3 | 0.270191 ± 0.0398889 | 0.225124 | 0.30096 |
| PCA | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM10 | reconstruction_mse | 3 | 0.934992 ± 0.291998 | 0.604127 | 1.15663 |
| PCA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM5 | reconstruction_mse | 3 | 0.241661 ± 0.00689425 | 0.233709 | 0.245957 |
| PCA | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | NAIVE | reconstruction_mse | 3 | 0.226032 ± 0.00233068 | 0.223408 | 0.227861 |
| PCA | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | ORIGINAL | reconstruction_mse | 3 | 0.181028 ± 0.00475659 | 0.177982 | 0.186509 |
| PCA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | hit_iteration_limit | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM10 | iterations | 3 | 181 ± 64.9692 | 121 | 250 |
| MLPRegressor_autoencoder | LM10 | reconstruction_mse | 3 | 0.972642 ± 0.49606 | 0.585223 | 1.53174 |
| MLPRegressor_autoencoder | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM5 | hit_iteration_limit | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM5 | iterations | 3 | 173.333 ± 81.9288 | 87 | 250 |
| MLPRegressor_autoencoder | LM5 | reconstruction_mse | 3 | 0.879983 ± 0.135091 | 0.740433 | 1.01012 |
| MLPRegressor_autoencoder | LM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM10 | hit_iteration_limit | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM10 | iterations | 3 | 192.667 ± 99.3042 | 78 | 250 |
| MLPRegressor_autoencoder | MOM10 | reconstruction_mse | 3 | 1.07147 ± 0.56872 | 0.588103 | 1.69813 |
| MLPRegressor_autoencoder | MOM10 | warning_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM5 | hit_iteration_limit | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM5 | iterations | 3 | 192.333 ± 99.8816 | 77 | 250 |
| MLPRegressor_autoencoder | MOM5 | reconstruction_mse | 3 | 0.845083 ± 0.149454 | 0.741968 | 1.01648 |
| MLPRegressor_autoencoder | MOM5 | warning_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | NAIVE | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | iterations | 3 | 133.667 ± 36.2537 | 92 | 158 |
| MLPRegressor_autoencoder | NAIVE | reconstruction_mse | 3 | 0.924487 ± 0.0705553 | 0.883274 | 1.00596 |
| MLPRegressor_autoencoder | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | hit_iteration_limit | 3 | 1 ± 0 | 1 | 1 |
| MLPRegressor_autoencoder | ORIGINAL | iterations | 3 | 250 ± 0 | 250 | 250 |
| MLPRegressor_autoencoder | ORIGINAL | reconstruction_mse | 3 | 0.735843 ± 0.105138 | 0.631968 | 0.842199 |
| MLPRegressor_autoencoder | ORIGINAL | warning_count | 3 | 1 ± 0 | 1 | 1 |

## Protocol and caveats

- Target labels are used for stratified splitting and held-out scoring only; adapter runners receive feature arrays, not target arrays.
- Clustering is evaluated with held-out ARI; the known dataset class count is used as K.
- Anomaly metrics use a fixed one-class-versus-rest label policy chosen before scoring and are not a natural anomaly ground truth.
- KDE uses a train-fitted two-component PCA projection and fixed, untuned bandwidth rules.
- MLPRegressor is a small input-as-target reconstruction baseline; convergence and iteration-limit flags are reported.
- Limitation: Wine and Digits are small datasets bundled by scikit-learn; only two datasets and two broad data types are covered.
- Limitation: Digits uses official UCI train/test files; each run takes a target-independent 800-row sample from the official training file, retaining the complete official test file.
- Limitation: Three seeds per dataset-method, no hyperparameter search, and no confirmatory inference.
- Limitation: Moment interventions are generic train-fitted feature augmentation or a fixed density-bandwidth wrapper, not canonical adaptations.
- Limitation: The change-detection family remains evaluated only on the earlier synthetic controlled stream, not a real time series.
- Limitation: Large-scale vision, graph, NLP, generative, temporal, and self-supervised methods remain unimplemented or unvalidated.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/cross_family_real_v1/protocol_runs.json`
- Raw SHA-256: `7a5ef9acf7213ab5f22a0cc0d7e205ced76ec73889df90108896d609d7a424af`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `aba2c5ad88a067a457587623b44499199f2535b8c96f447435853c67c369e8b7`).
