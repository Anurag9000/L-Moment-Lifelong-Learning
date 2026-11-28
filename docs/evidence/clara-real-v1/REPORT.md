# CLARA real-data v1 — exploratory pilot

Executed on Kakarot from source commit `309b22356c407532cea60285384f4d73ae2922f6`.
Adapter/statistics source SHA-256: `ebf5546c2b77cd81ad6d7c83e9ccad71201ece9abc022e56bd8889a39a06c254`.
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
| CLARA | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM10 | heldout_ari | 3 | 0.408585 ± 0.0644177 | 0.335072 | 0.455169 |
| CLARA | LM10 | medoid_objective | 3 | 5360.73 ± 20.2863 | 5337.45 | 5374.59 |
| CLARA | LM10 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | LM10 | sample_size | 3 | 60 ± 0 | 60 | 60 |
| CLARA | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM5 | heldout_ari | 3 | 0.408585 ± 0.0644177 | 0.335072 | 0.455169 |
| CLARA | LM5 | medoid_objective | 3 | 5347.22 ± 19.7565 | 5324.64 | 5361.32 |
| CLARA | LM5 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | LM5 | sample_size | 3 | 60 ± 0 | 60 | 60 |
| CLARA | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM10 | heldout_ari | 3 | 0.386946 ± 0.0248612 | 0.365334 | 0.414116 |
| CLARA | MOM10 | medoid_objective | 3 | 5569.69 ± 100.688 | 5505.46 | 5685.73 |
| CLARA | MOM10 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | MOM10 | sample_size | 3 | 60 ± 0 | 60 | 60 |
| CLARA | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM5 | heldout_ari | 3 | 0.369085 ± 0.0471723 | 0.34176 | 0.423555 |
| CLARA | MOM5 | medoid_objective | 3 | 5418.02 ± 57.8947 | 5362.54 | 5478.06 |
| CLARA | MOM5 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | MOM5 | sample_size | 3 | 60 ± 0 | 60 | 60 |
| CLARA | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | NAIVE | heldout_ari | 3 | 0.408585 ± 0.0644177 | 0.335072 | 0.455169 |
| CLARA | NAIVE | medoid_objective | 3 | 5347.43 ± 19.7877 | 5324.8 | 5361.49 |
| CLARA | NAIVE | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | NAIVE | sample_size | 3 | 60 ± 0 | 60 | 60 |
| CLARA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | ORIGINAL | heldout_ari | 3 | 0.408392 ± 0.0642977 | 0.335072 | 0.455169 |
| CLARA | ORIGINAL | medoid_objective | 3 | 5333.54 ± 17.7693 | 5314.08 | 5348.91 |
| CLARA | ORIGINAL | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | ORIGINAL | sample_size | 3 | 60 ± 0 | 60 | 60 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| CLARA | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM10 | heldout_ari | 3 | 0.781366 ± 0.0900241 | 0.728969 | 0.885316 |
| CLARA | LM10 | medoid_objective | 3 | 402.624 ± 5.66765 | 397.766 | 408.851 |
| CLARA | LM10 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | LM10 | sample_size | 3 | 46 ± 0 | 46 | 46 |
| CLARA | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | LM5 | heldout_ari | 3 | 0.832506 ± 0.0889466 | 0.729813 | 0.885316 |
| CLARA | LM5 | medoid_objective | 3 | 378.681 ± 1.73798 | 377.253 | 380.616 |
| CLARA | LM5 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | LM5 | sample_size | 3 | 46 ± 0 | 46 | 46 |
| CLARA | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM10 | heldout_ari | 3 | 0.813678 ± 0.0620412 | 0.777493 | 0.885316 |
| CLARA | MOM10 | medoid_objective | 3 | 421.754 ± 7.50969 | 413.516 | 428.216 |
| CLARA | MOM10 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | MOM10 | sample_size | 3 | 46 ± 0 | 46 | 46 |
| CLARA | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | MOM5 | heldout_ari | 3 | 0.832506 ± 0.0889466 | 0.729813 | 0.885316 |
| CLARA | MOM5 | medoid_objective | 3 | 383.492 ± 1.61988 | 381.95 | 385.18 |
| CLARA | MOM5 | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | MOM5 | sample_size | 3 | 46 ± 0 | 46 | 46 |
| CLARA | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | NAIVE | heldout_ari | 3 | 0.83069 ± 0.0920916 | 0.724365 | 0.885316 |
| CLARA | NAIVE | medoid_objective | 3 | 379.555 ± 2.00185 | 377.488 | 381.484 |
| CLARA | NAIVE | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | NAIVE | sample_size | 3 | 46 ± 0 | 46 | 46 |
| CLARA | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| CLARA | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| CLARA | ORIGINAL | heldout_ari | 3 | 0.832225 ± 0.089434 | 0.728969 | 0.885316 |
| CLARA | ORIGINAL | medoid_objective | 3 | 348.271 ± 4.1291 | 345.66 | 353.032 |
| CLARA | ORIGINAL | sample_count | 3 | 5 ± 0 | 5 | 5 |
| CLARA | ORIGINAL | sample_size | 3 | 46 ± 0 | 46 | 46 |

## Protocol and caveats

- CLARA fits PAM on five deterministic subsets, then selects the candidate with lowest Euclidean nearest-medoid cost over all training rows.
- Three split seeds vary data splits; each CLARA fit also has five deterministic samples seeded from that split.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the PAM objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- This is a custom CLARA implementation using the repository PAM reference; it is not an original software reproduction.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: Each sampled PAM fit stores a pairwise matrix sized by the declared sample; these small datasets do not establish large-scale throughput.
- Limitation: The feature augmentation is generic, not a canonical CLARA adaptation, and changes Euclidean geometry by design.
- Limitation: No objective-aware L-moment core replacement is mathematically claimed; medoids and original dissimilarity minimization remain intact.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/clara_realdata_v1/protocol_runs.json`
- Raw SHA-256: `116e4c5214e1f3e0ea7d02972182f822c1cc4ef8b6039b4f395d26a4075d176e`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).

## CLARA-specific interpretation

Held-out ARI is shown below as mean ± sample standard deviation across three splits. Dataset values are kept separate; these small-sample results are exploratory.

| Dataset | ORIGINAL | LM5 | LM10 | MOM5 | MOM10 | NAIVE |
|---|---:|---:|---:|---:|---:|---:|
| wine | 0.8322 ± 0.0894 | 0.8325 ± 0.0889 | 0.7814 ± 0.0900 | 0.8325 ± 0.0889 | 0.8137 ± 0.0620 | 0.8307 ± 0.0921 |
| digits | 0.4084 ± 0.0643 | 0.4086 ± 0.0644 | 0.4086 ± 0.0644 | 0.3691 ± 0.0472 | 0.3869 ± 0.0249 | 0.4086 ± 0.0644 |

Wine has closely grouped ORIGINAL, LM5, MOM5, and NAIVE means; LM10 and MOM10 differ. On Optdigits ORIGINAL, LM5, LM10, and NAIVE are nearly identical at the displayed precision, while the MOM controls are lower. This does not establish a general advantage for any variant. The run uses one fixed CLARA sample count and no tuning.
