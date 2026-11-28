# Cross-family protocol v3 — exploratory pilot

Executed on Kakarot from source commit `481d4625540a960cd74bf03fed61130acd5660b7`.
Adapter/statistics source SHA-256: `b8665f0fb2bc2ce266d9fc0a450731a29f7fb48b61f9f4759c1df4d6375c8b10`.
Execution resources: CPU (GPU used: False).
The run contains **324 unique variant run IDs** across 2 datasets, 9 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes partitions without reshuffling; those partitions were collected from disjoint groups of contributors. Each seed uses 800 rows sampled without replacement from the official training partition using indices independent of target values, while retaining the complete official test partition. Features are standardized using only the training partition. Target arrays are not passed to estimator adapters; target use follows the experiment-specific notes below.

## Attempt history

- `e3b26ea6bfdb` — failed_before_artifact_creation: KeyError: raw_dim while dispatching KMeans; shared fit helper accessed a reconstruction-only setting.
- `c850bab9702d` — failed_before_artifact_creation: FastICA failed with a NaN entry on the high-dimensional Digits LM10 expansion.
- `aea7fccec22e` — completed_but_superseded: Unbounded held-out higher-order features yielded extremely large Digits NAIVE reconstruction errors; retained in cross_family_real_v1.

## Execution quality flags

- Estimator non-convergence flags by method: FastICA: 9.
- MLP iteration-limit flags: 9 observations.
- Warning-bearing observations by method: FastICA: 9, MLPRegressor_autoencoder: 9.

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| IsolationForest | LM10 | average_precision | 3 | 0.0736012 ± 0.00262475 | 0.0709607 | 0.0762099 |
| IsolationForest | LM10 | roc_auc | 3 | 0.384391 ± 0.0232137 | 0.360599 | 0.406979 |
| IsolationForest | LM5 | average_precision | 3 | 0.0742537 ± 0.00578926 | 0.0676926 | 0.0786431 |
| IsolationForest | LM5 | roc_auc | 3 | 0.386617 ± 0.0535676 | 0.325728 | 0.426491 |
| IsolationForest | MOM10 | average_precision | 3 | 0.0684503 ± 0.00446384 | 0.0635879 | 0.0723626 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.331625 ± 0.0481509 | 0.27915 | 0.373778 |
| IsolationForest | MOM5 | average_precision | 3 | 0.0733879 ± 0.004869 | 0.0678128 | 0.0768044 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.37875 ± 0.0445477 | 0.327491 | 0.408103 |
| IsolationForest | NAIVE | average_precision | 3 | 0.0747406 ± 0.00532396 | 0.0686056 | 0.0781489 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.390918 ± 0.0478805 | 0.335857 | 0.422778 |
| IsolationForest | ORIGINAL | average_precision | 3 | 0.0725575 ± 0.00422369 | 0.0688595 | 0.0771602 |
| IsolationForest | ORIGINAL | roc_auc | 3 | 0.371726 ± 0.036342 | 0.337957 | 0.410185 |
| LocalOutlierFactor | LM10 | average_precision | 3 | 0.0902223 ± 0.00845473 | 0.0804614 | 0.0952647 |
| LocalOutlierFactor | LM10 | roc_auc | 3 | 0.456918 ± 0.0440643 | 0.406733 | 0.489271 |
| LocalOutlierFactor | LM5 | average_precision | 3 | 0.0902223 ± 0.00845473 | 0.0804614 | 0.0952647 |
| LocalOutlierFactor | LM5 | roc_auc | 3 | 0.456918 ± 0.0440643 | 0.406733 | 0.489271 |
| LocalOutlierFactor | MOM10 | average_precision | 3 | 0.0922656 ± 0.0107241 | 0.0799043 | 0.0990819 |
| LocalOutlierFactor | MOM10 | roc_auc | 3 | 0.462204 ± 0.0509011 | 0.403981 | 0.498275 |
| LocalOutlierFactor | MOM5 | average_precision | 3 | 0.0906078 ± 0.00846152 | 0.0808498 | 0.0959156 |
| LocalOutlierFactor | MOM5 | roc_auc | 3 | 0.457314 ± 0.043061 | 0.408166 | 0.488414 |
| LocalOutlierFactor | NAIVE | average_precision | 3 | 0.0901622 ± 0.00845648 | 0.0804013 | 0.095278 |
| LocalOutlierFactor | NAIVE | roc_auc | 3 | 0.456768 ± 0.0440849 | 0.406524 | 0.488972 |
| LocalOutlierFactor | ORIGINAL | average_precision | 3 | 0.0902282 ± 0.00845691 | 0.0804649 | 0.0952749 |
| LocalOutlierFactor | ORIGINAL | roc_auc | 3 | 0.456939 ± 0.0440706 | 0.406743 | 0.489281 |
| Birch | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | heldout_ari | 3 | 0.515597 ± 0.0146317 | 0.49875 | 0.525121 |
| Birch | LM10 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | heldout_ari | 3 | 0.516021 ± 0.0150579 | 0.49875 | 0.526393 |
| Birch | LM5 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | heldout_ari | 3 | 0.50356 ± 0.0482935 | 0.447839 | 0.533318 |
| Birch | MOM10 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | heldout_ari | 3 | 0.522622 ± 0.0178302 | 0.51157 | 0.543191 |
| Birch | MOM5 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | heldout_ari | 3 | 0.51586 ± 0.0149491 | 0.49875 | 0.526393 |
| Birch | NAIVE | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | heldout_ari | 3 | 0.543683 ± 0.0494076 | 0.513757 | 0.60071 |
| Birch | ORIGINAL | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | heldout_ari | 3 | 0.476408 ± 0.0788675 | 0.388614 | 0.541263 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | heldout_ari | 3 | 0.484614 ± 0.0401742 | 0.442955 | 0.523118 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | heldout_ari | 3 | 0.519484 ± 0.0265912 | 0.503278 | 0.550173 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | heldout_ari | 3 | 0.492661 ± 0.0426552 | 0.446208 | 0.530066 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | heldout_ari | 3 | 0.510867 ± 0.0142736 | 0.495193 | 0.523118 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | heldout_ari | 3 | 0.47406 ± 0.0587235 | 0.42286 | 0.538161 |
| MiniBatchKMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | heldout_ari | 3 | 0.526603 ± 0.0454488 | 0.477661 | 0.567478 |
| MiniBatchKMeans | LM10 | inertia | 3 | 32873.7 ± 756.71 | 32009.4 | 33417.1 |
| MiniBatchKMeans | LM10 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | heldout_ari | 3 | 0.505589 ± 0.0507809 | 0.446954 | 0.535353 |
| MiniBatchKMeans | LM5 | inertia | 3 | 32096.1 ± 1077.56 | 31023.6 | 33178.6 |
| MiniBatchKMeans | LM5 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | heldout_ari | 3 | 0.516167 ± 0.041648 | 0.48601 | 0.563687 |
| MiniBatchKMeans | MOM10 | inertia | 3 | 34076.5 ± 911.163 | 33066.9 | 34837.7 |
| MiniBatchKMeans | MOM10 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | heldout_ari | 3 | 0.467129 ± 0.0540154 | 0.404916 | 0.502078 |
| MiniBatchKMeans | MOM5 | inertia | 3 | 32261.8 ± 1103.56 | 31071.3 | 33250.6 |
| MiniBatchKMeans | MOM5 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | heldout_ari | 3 | 0.505314 ± 0.0504223 | 0.447098 | 0.535147 |
| MiniBatchKMeans | NAIVE | inertia | 3 | 32103.9 ± 1078.36 | 31027.7 | 33184.4 |
| MiniBatchKMeans | NAIVE | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | heldout_ari | 3 | 0.481087 ± 0.019123 | 0.461123 | 0.49924 |
| MiniBatchKMeans | ORIGINAL | inertia | 3 | 31202.6 ± 477.95 | 30676.9 | 31611 |
| MiniBatchKMeans | ORIGINAL | iterations | 3 | 3 ± 1 | 2 | 4 |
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
| FastICA | LM10 | iterations | 3 | 365.333 ± 550.688 | 14 | 1000 |
| FastICA | LM10 | reconstruction_mse | 3 | 0.452928 ± 0.0464712 | 0.399274 | 0.480513 |
| FastICA | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | iterations | 3 | 411.333 ± 518.76 | 21 | 1000 |
| FastICA | LM5 | reconstruction_mse | 3 | 0.416659 ± 0.0599211 | 0.378991 | 0.485756 |
| FastICA | LM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | MOM10 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | MOM10 | iterations | 3 | 354.667 ± 558.907 | 26 | 1000 |
| FastICA | MOM10 | reconstruction_mse | 3 | 0.451653 ± 0.0532071 | 0.391404 | 0.492199 |
| FastICA | MOM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | MOM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | MOM5 | iterations | 3 | 345.667 ± 566.67 | 18 | 1000 |
| FastICA | MOM5 | reconstruction_mse | 3 | 0.485862 ± 0.0719372 | 0.407559 | 0.549023 |
| FastICA | MOM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | iterations | 3 | 347 ± 565.517 | 19 | 1000 |
| FastICA | NAIVE | reconstruction_mse | 3 | 0.457645 ± 0.15863 | 0.352147 | 0.640071 |
| FastICA | NAIVE | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | ORIGINAL | iterations | 3 | 81 ± 41.0731 | 34 | 110 |
| FastICA | ORIGINAL | reconstruction_mse | 3 | 0.457977 ± 0.0265439 | 0.427355 | 0.474432 |
| FastICA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM10 | reconstruction_mse | 3 | 0.372794 ± 0.0145815 | 0.357031 | 0.385802 |
| PCA | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM5 | reconstruction_mse | 3 | 0.369764 ± 0.015657 | 0.351687 | 0.378991 |
| PCA | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM10 | reconstruction_mse | 3 | 0.382726 ± 0.0195645 | 0.361174 | 0.399368 |
| PCA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM5 | reconstruction_mse | 3 | 0.370099 ± 0.0166739 | 0.350846 | 0.379848 |
| PCA | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | NAIVE | reconstruction_mse | 3 | 0.371467 ± 0.016737 | 0.352147 | 0.381538 |
| PCA | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | ORIGINAL | reconstruction_mse | 3 | 0.369866 ± 0.0153781 | 0.352285 | 0.380813 |
| PCA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | iterations | 3 | 17.3333 ± 1.52753 | 16 | 19 |
| MLPRegressor_autoencoder | LM10 | reconstruction_mse | 3 | 0.949087 ± 0.0374193 | 0.922576 | 0.991891 |
| MLPRegressor_autoencoder | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM5 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM5 | iterations | 3 | 16.3333 ± 0.57735 | 16 | 17 |
| MLPRegressor_autoencoder | LM5 | reconstruction_mse | 3 | 0.965476 ± 0.0427816 | 0.935905 | 1.01453 |
| MLPRegressor_autoencoder | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM10 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM10 | iterations | 3 | 17 ± 1.73205 | 16 | 19 |
| MLPRegressor_autoencoder | MOM10 | reconstruction_mse | 3 | 0.953493 ± 0.0477647 | 0.90526 | 1.00078 |
| MLPRegressor_autoencoder | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM5 | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | MOM5 | iterations | 3 | 16.3333 ± 1.52753 | 15 | 18 |
| MLPRegressor_autoencoder | MOM5 | reconstruction_mse | 3 | 0.967168 ± 0.0486599 | 0.916889 | 1.01403 |
| MLPRegressor_autoencoder | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | iterations | 3 | 16.3333 ± 0.57735 | 16 | 17 |
| MLPRegressor_autoencoder | NAIVE | reconstruction_mse | 3 | 0.965614 ± 0.0430364 | 0.9359 | 1.01497 |
| MLPRegressor_autoencoder | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | iterations | 3 | 19.6667 ± 6.35085 | 16 | 27 |
| MLPRegressor_autoencoder | ORIGINAL | reconstruction_mse | 3 | 0.870723 ± 0.14029 | 0.708732 | 0.952516 |
| MLPRegressor_autoencoder | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| IsolationForest | LM10 | average_precision | 3 | 0.375177 ± 0.0832932 | 0.31805 | 0.470749 |
| IsolationForest | LM10 | roc_auc | 3 | 0.659829 ± 0.102236 | 0.564103 | 0.767521 |
| IsolationForest | LM5 | average_precision | 3 | 0.388292 ± 0.063081 | 0.321685 | 0.447126 |
| IsolationForest | LM5 | roc_auc | 3 | 0.674644 ± 0.0874528 | 0.574359 | 0.735043 |
| IsolationForest | MOM10 | average_precision | 3 | 0.404255 ± 0.0684686 | 0.338826 | 0.475404 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.689459 ± 0.0444554 | 0.644444 | 0.733333 |
| IsolationForest | MOM5 | average_precision | 3 | 0.38407 ± 0.0519763 | 0.340731 | 0.441695 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.654701 ± 0.0998062 | 0.54359 | 0.736752 |
| IsolationForest | NAIVE | average_precision | 3 | 0.386582 ± 0.0222933 | 0.367503 | 0.411088 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.667806 ± 0.0502556 | 0.611966 | 0.709402 |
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
| Birch | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | heldout_ari | 3 | 0.45578 ± 0.0440866 | 0.407887 | 0.494671 |
| Birch | LM10 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | heldout_ari | 3 | 0.72394 ± 0.0951548 | 0.64516 | 0.82966 |
| Birch | LM5 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | heldout_ari | 3 | 0.638774 ± 0.21814 | 0.401005 | 0.82966 |
| Birch | MOM10 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | heldout_ari | 3 | 0.733989 ± 0.0443869 | 0.691669 | 0.780189 |
| Birch | MOM5 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | heldout_ari | 3 | 0.693323 ± 0.115861 | 0.563535 | 0.786325 |
| Birch | NAIVE | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | heldout_ari | 3 | 0.793302 ± 0.165233 | 0.602547 | 0.892044 |
| Birch | ORIGINAL | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | heldout_ari | 3 | 0.372417 ± 0.0116425 | 0.364524 | 0.385788 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | heldout_ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | heldout_ari | 3 | 0.646176 ± 0.227449 | 0.38354 | 0.777493 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | heldout_ari | 3 | 0.829518 ± 0.0525194 | 0.777493 | 0.882519 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | heldout_ari | 3 | 0.765302 ± 0.109533 | 0.638824 | 0.828541 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | heldout_ari | 3 | 0.813643 ± 0.0308011 | 0.778225 | 0.834162 |
| MiniBatchKMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | heldout_ari | 3 | 0.619596 ± 0.222887 | 0.385788 | 0.82966 |
| MiniBatchKMeans | LM10 | inertia | 3 | 1599.9 ± 96.9702 | 1504.26 | 1698.15 |
| MiniBatchKMeans | LM10 | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | heldout_ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| MiniBatchKMeans | LM5 | inertia | 3 | 1182.38 ± 33.3549 | 1147.51 | 1213.98 |
| MiniBatchKMeans | LM5 | iterations | 3 | 26.3333 ± 10.6927 | 14 | 33 |
| MiniBatchKMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | heldout_ari | 3 | 0.645953 ± 0.227835 | 0.382871 | 0.777493 |
| MiniBatchKMeans | MOM10 | inertia | 3 | 1576.68 ± 111.029 | 1473.06 | 1693.87 |
| MiniBatchKMeans | MOM10 | iterations | 3 | 21.3333 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | heldout_ari | 3 | 0.828666 ± 0.000216976 | 0.828541 | 0.828916 |
| MiniBatchKMeans | MOM5 | inertia | 3 | 1191.57 ± 29.3359 | 1158.75 | 1215.24 |
| MiniBatchKMeans | MOM5 | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | heldout_ari | 3 | 0.674055 ± 0.267577 | 0.365084 | 0.828541 |
| MiniBatchKMeans | NAIVE | inertia | 3 | 1204.54 ± 53.8136 | 1157.05 | 1262.99 |
| MiniBatchKMeans | NAIVE | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | heldout_ari | 3 | 0.813643 ± 0.0308011 | 0.778225 | 0.834162 |
| MiniBatchKMeans | ORIGINAL | inertia | 3 | 876.118 ± 11.9901 | 863.072 | 886.655 |
| MiniBatchKMeans | ORIGINAL | iterations | 3 | 17.3333 ± 4.16333 | 14 | 22 |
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
| FastICA | LM10 | iterations | 3 | 338.333 ± 573.02 | 7 | 1000 |
| FastICA | LM10 | reconstruction_mse | 3 | 0.249241 ± 0.0285433 | 0.229279 | 0.281934 |
| FastICA | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | LM5 | iterations | 3 | 338 ± 573.312 | 5 | 1000 |
| FastICA | LM5 | reconstruction_mse | 3 | 0.21771 ± 0.00723755 | 0.209407 | 0.222679 |
| FastICA | LM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | MOM10 | iterations | 3 | 21.3333 ± 17.2143 | 9 | 41 |
| FastICA | MOM10 | reconstruction_mse | 3 | 0.287936 ± 0.0397173 | 0.261001 | 0.333549 |
| FastICA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| FastICA | MOM5 | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | MOM5 | iterations | 3 | 340 ± 571.58 | 8 | 1000 |
| FastICA | MOM5 | reconstruction_mse | 3 | 0.217689 ± 0.0121213 | 0.207584 | 0.231129 |
| FastICA | MOM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | converged | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| FastICA | NAIVE | iterations | 3 | 342 ± 569.846 | 12 | 1000 |
| FastICA | NAIVE | reconstruction_mse | 3 | 0.208409 ± 0.0113194 | 0.199453 | 0.221131 |
| FastICA | NAIVE | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| FastICA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FastICA | ORIGINAL | iterations | 3 | 9.33333 ± 1.1547 | 8 | 10 |
| FastICA | ORIGINAL | reconstruction_mse | 3 | 0.181028 ± 0.00475659 | 0.177982 | 0.186509 |
| FastICA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM10 | reconstruction_mse | 3 | 0.249241 ± 0.0285433 | 0.229279 | 0.281934 |
| PCA | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | LM5 | reconstruction_mse | 3 | 0.21771 ± 0.00723755 | 0.209407 | 0.222679 |
| PCA | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM10 | reconstruction_mse | 3 | 0.287936 ± 0.0397173 | 0.261001 | 0.333549 |
| PCA | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | MOM5 | reconstruction_mse | 3 | 0.217689 ± 0.0121213 | 0.207584 | 0.231129 |
| PCA | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | NAIVE | reconstruction_mse | 3 | 0.208409 ± 0.0113194 | 0.199453 | 0.221131 |
| PCA | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| PCA | ORIGINAL | reconstruction_mse | 3 | 0.181028 ± 0.00475659 | 0.177982 | 0.186509 |
| PCA | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | LM10 | hit_iteration_limit | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM10 | iterations | 3 | 188.667 ± 64.7328 | 121 | 250 |
| MLPRegressor_autoencoder | LM10 | reconstruction_mse | 3 | 0.72065 ± 0.117397 | 0.585223 | 0.793515 |
| MLPRegressor_autoencoder | LM10 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM5 | hit_iteration_limit | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | LM5 | iterations | 3 | 177.667 ± 75.1421 | 100 | 250 |
| MLPRegressor_autoencoder | LM5 | reconstruction_mse | 3 | 0.814616 ± 0.178704 | 0.643011 | 0.99966 |
| MLPRegressor_autoencoder | LM5 | warning_count | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM10 | hit_iteration_limit | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM10 | iterations | 3 | 192.667 ± 99.3042 | 78 | 250 |
| MLPRegressor_autoencoder | MOM10 | reconstruction_mse | 3 | 0.745449 ± 0.163451 | 0.588103 | 0.914387 |
| MLPRegressor_autoencoder | MOM10 | warning_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM5 | hit_iteration_limit | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | MOM5 | iterations | 3 | 193.667 ± 97.5722 | 81 | 250 |
| MLPRegressor_autoencoder | MOM5 | reconstruction_mse | 3 | 0.792591 ± 0.192402 | 0.675912 | 1.01466 |
| MLPRegressor_autoencoder | MOM5 | warning_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| MLPRegressor_autoencoder | NAIVE | hit_iteration_limit | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | NAIVE | iterations | 3 | 135 ± 33.9559 | 96 | 158 |
| MLPRegressor_autoencoder | NAIVE | reconstruction_mse | 3 | 0.886318 ± 0.10113 | 0.81838 | 1.00254 |
| MLPRegressor_autoencoder | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| MLPRegressor_autoencoder | ORIGINAL | hit_iteration_limit | 3 | 1 ± 0 | 1 | 1 |
| MLPRegressor_autoencoder | ORIGINAL | iterations | 3 | 250 ± 0 | 250 | 250 |
| MLPRegressor_autoencoder | ORIGINAL | reconstruction_mse | 3 | 0.735843 ± 0.105138 | 0.631968 | 0.842199 |
| MLPRegressor_autoencoder | ORIGINAL | warning_count | 3 | 1 ± 0 | 1 | 1 |

## Protocol and caveats

- Target labels are used for stratified splitting and held-out scoring only; adapter runners receive feature arrays, not target arrays.
- Clustering methods are evaluated with held-out ARI; the predeclared dataset class count is used as K.
- MiniBatchKMeans uses fixed batch_size 128, 300 iterations maximum and ten initializations; Birch uses threshold 0.5 and branching_factor 50.
- Anomaly metrics use a fixed one-class-versus-rest label policy chosen before scoring and are not a natural anomaly ground truth.
- KDE uses a train-fitted two-component PCA projection and fixed, untuned bandwidth rules.
- MLPRegressor is a small input-as-target reconstruction baseline; convergence and iteration-limit flags are reported.
- Limitation: Wine is a small scikit-learn copy of UCI Wine and Digits is the official UCI Optdigits source; only two small datasets and two broad data types are covered.
- Limitation: Digits uses official UCI train/test files; each run takes a target-independent 800-row sample from the official training file, retaining the complete official test file.
- Limitation: Three seeds per dataset-method, no hyperparameter search, and no confirmatory inference.
- Limitation: Moment interventions are generic train-fitted feature augmentation or a fixed density-bandwidth wrapper, not canonical adaptations.
- Limitation: The change-detection family remains evaluated only on the separately reported synthetic controlled stream, not a real time series.
- Limitation: Large-scale vision, graph, NLP, generative, temporal, and self-supervised methods remain unimplemented or unvalidated.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/cross_family_real_v3/protocol_runs.json`
- Raw SHA-256: `079d94a75fc5276834dda5699f50122a5d76d04a3fe2207d857a86ae728748b4`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `aba2c5ad88a067a457587623b44499199f2535b8c96f447435853c67c369e8b7`).
