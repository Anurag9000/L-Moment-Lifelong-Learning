# CLARANS real-data v1 — exploratory pilot

Executed on Kakarot from source commit `bb2dc7b3362a65dd099c82898b3e011430a5478d`.
Adapter/statistics source SHA-256: `3cb1d4c2bd7355fbdaf497a20b6ec025955eebc8326dd093e59cff3c43bd1d2c`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| CLARANS | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM10 | heldout_ari | 3 | 0.508647 ± 0.0502323 | 0.463995 | 0.563034 |
| CLARANS | LM10 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | LM10 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | LM10 | medoid_objective | 3 | 5117.56 ± 44.8971 | 5068.88 | 5157.34 |
| CLARANS | LM10 | neighbors_examined | 3 | 1592.33 ± 368.923 | 1185 | 1904 |
| CLARANS | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM5 | heldout_ari | 3 | 0.508647 ± 0.0502323 | 0.463995 | 0.563034 |
| CLARANS | LM5 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | LM5 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | LM5 | medoid_objective | 3 | 5104.25 ± 44.4181 | 5056.04 | 5143.51 |
| CLARANS | LM5 | neighbors_examined | 3 | 1592.33 ± 368.923 | 1185 | 1904 |
| CLARANS | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM10 | heldout_ari | 3 | 0.54913 ± 0.0320565 | 0.518421 | 0.582383 |
| CLARANS | MOM10 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | MOM10 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | MOM10 | medoid_objective | 3 | 5273.99 ± 34.221 | 5235.02 | 5299.12 |
| CLARANS | MOM10 | neighbors_examined | 3 | 3027.67 ± 521.655 | 2722 | 3630 |
| CLARANS | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM5 | heldout_ari | 3 | 0.544095 ± 0.0210871 | 0.520869 | 0.56204 |
| CLARANS | MOM5 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | MOM5 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | MOM5 | medoid_objective | 3 | 5121.36 ± 29.4668 | 5087.46 | 5140.91 |
| CLARANS | MOM5 | neighbors_examined | 3 | 1967.33 ± 627.504 | 1528 | 2686 |
| CLARANS | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | NAIVE | heldout_ari | 3 | 0.508647 ± 0.0502323 | 0.463995 | 0.563034 |
| CLARANS | NAIVE | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | NAIVE | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | NAIVE | medoid_objective | 3 | 5104.48 ± 44.4947 | 5056.21 | 5143.85 |
| CLARANS | NAIVE | neighbors_examined | 3 | 1592.33 ± 368.923 | 1185 | 1904 |
| CLARANS | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | ORIGINAL | heldout_ari | 3 | 0.487906 ± 0.0664801 | 0.436689 | 0.563034 |
| CLARANS | ORIGINAL | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | ORIGINAL | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | ORIGINAL | medoid_objective | 3 | 5089.55 ± 39.6138 | 5045.5 | 5122.26 |
| CLARANS | ORIGINAL | neighbors_examined | 3 | 1680.67 ± 227.089 | 1450 | 1904 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| CLARANS | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM10 | heldout_ari | 3 | 0.764846 ± 0.104339 | 0.683179 | 0.882389 |
| CLARANS | LM10 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | LM10 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | LM10 | medoid_objective | 3 | 396.349 ± 14.3627 | 380.6 | 408.726 |
| CLARANS | LM10 | neighbors_examined | 3 | 1029 ± 193.311 | 909 | 1252 |
| CLARANS | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | LM5 | heldout_ari | 3 | 0.765821 ± 0.105988 | 0.683179 | 0.885316 |
| CLARANS | LM5 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | LM5 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | LM5 | medoid_objective | 3 | 375.485 ± 5.77206 | 369.236 | 380.616 |
| CLARANS | LM5 | neighbors_examined | 3 | 1087.67 ± 171.949 | 909 | 1252 |
| CLARANS | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM10 | heldout_ari | 3 | 0.782828 ± 0.088757 | 0.731584 | 0.885316 |
| CLARANS | MOM10 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | MOM10 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | MOM10 | medoid_objective | 3 | 418.133 ± 11.9212 | 404.468 | 426.401 |
| CLARANS | MOM10 | neighbors_examined | 3 | 1256.33 ± 219.887 | 1096 | 1507 |
| CLARANS | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | MOM5 | heldout_ari | 3 | 0.781264 ± 0.0996402 | 0.683179 | 0.882389 |
| CLARANS | MOM5 | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | MOM5 | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | MOM5 | medoid_objective | 3 | 380.383 ± 3.10515 | 376.807 | 382.4 |
| CLARANS | MOM5 | neighbors_examined | 3 | 1309 ± 176.542 | 1168 | 1507 |
| CLARANS | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | NAIVE | heldout_ari | 3 | 0.765488 ± 0.105131 | 0.688735 | 0.885316 |
| CLARANS | NAIVE | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | NAIVE | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | NAIVE | medoid_objective | 3 | 376.563 ± 4.75475 | 371.995 | 381.484 |
| CLARANS | NAIVE | neighbors_examined | 3 | 1219.67 ± 180.683 | 1025 | 1382 |
| CLARANS | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARANS | ORIGINAL | heldout_ari | 3 | 0.767673 ± 0.103849 | 0.688735 | 0.885316 |
| CLARANS | ORIGINAL | local_minima | 3 | 2 ± 0 | 2 | 2 |
| CLARANS | ORIGINAL | max_neighbors | 3 | 250 ± 0 | 250 | 250 |
| CLARANS | ORIGINAL | medoid_objective | 3 | 344.107 ± 1.50022 | 342.665 | 345.66 |
| CLARANS | ORIGINAL | neighbors_examined | 3 | 1353.33 ± 292.48 | 1025 | 1586 |

## Protocol and caveats

- CLARANS searches randomized one-medoid/one-nonmedoid neighbors and returns the best of two local minima.
- Three split seeds vary data splits and seed the two randomized local searches per fit.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the PAM objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- This is a custom CLARANS implementation following Ng and Han (1994), not an original software reproduction.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: Neighbor costs are recomputed against all training rows; these datasets do not establish large-scale throughput.
- Limitation: The feature augmentation is generic, not a canonical CLARANS adaptation, and changes Euclidean geometry by design.
- Limitation: No objective-aware L-moment core replacement is mathematically claimed; medoids and original dissimilarity minimization remain intact.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/clarans_realdata_v1/protocol_runs.json`
- Raw SHA-256: `7aa9120c3be5ef1f82ebd3dce02be6aad9e818d413fcbb7bab95c4e80021a558`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).

## CLARANS-specific interpretation

Held-out ARI is mean ± sample standard deviation across three data splits. Values remain separated by dataset.

| Dataset | ORIGINAL | LM5 | LM10 | MOM5 | MOM10 | NAIVE |
|---|---:|---:|---:|---:|---:|---:|
| wine | 0.7677 ± 0.1038 | 0.7658 ± 0.1060 | 0.7648 ± 0.1043 | 0.7813 ± 0.0996 | 0.7828 ± 0.0888 | 0.7655 ± 0.1051 |
| digits | 0.4879 ± 0.0665 | 0.5086 ± 0.0502 | 0.5086 ± 0.0502 | 0.5441 ± 0.0211 | 0.5491 ± 0.0321 | 0.5086 ± 0.0502 |

On Wine, ORIGINAL, LM5, LM10, and NAIVE are close; MOM controls are higher in this pilot. On Optdigits, LM5/LM10/NAIVE match each other and outperform ORIGINAL by a small mean margin, while MOM controls are higher. This randomized search has only three split seeds and fixed search parameters; it does not establish general benefit or statistical significance.
