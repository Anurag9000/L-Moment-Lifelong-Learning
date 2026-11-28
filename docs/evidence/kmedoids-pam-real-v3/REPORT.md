# Cross-family protocol v3 — exploratory pilot

Executed on Kakarot from source commit `bd30f16f11fd7404528f4bb2210166ff3f1f75fb`.
Adapter/statistics source SHA-256: `e70209caa863af1c74a93e4f17ad2ef5ce1180538cb170bb7b02a5f71f055a42`.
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
| KMedoids_PAM | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM10 | heldout_ari | 3 | 0.58254 ± 0.0554534 | 0.518941 | 0.620782 |
| KMedoids_PAM | LM10 | medoid_objective | 3 | 4997.07 ± 30.6475 | 4962.69 | 5021.51 |
| KMedoids_PAM | LM10 | swap_count | 3 | 3.33333 ± 0.57735 | 3 | 4 |
| KMedoids_PAM | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM5 | heldout_ari | 3 | 0.58254 ± 0.0554534 | 0.518941 | 0.620782 |
| KMedoids_PAM | LM5 | medoid_objective | 3 | 4983.79 ± 30.3376 | 4949.84 | 5008.25 |
| KMedoids_PAM | LM5 | swap_count | 3 | 3.33333 ± 0.57735 | 3 | 4 |
| KMedoids_PAM | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM10 | heldout_ari | 3 | 0.567326 ± 0.00498918 | 0.562166 | 0.572124 |
| KMedoids_PAM | MOM10 | medoid_objective | 3 | 5158.83 ± 18.3464 | 5145.19 | 5179.69 |
| KMedoids_PAM | MOM10 | swap_count | 3 | 4 ± 1 | 3 | 5 |
| KMedoids_PAM | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM5 | heldout_ari | 3 | 0.58737 ± 0.0443509 | 0.536295 | 0.616145 |
| KMedoids_PAM | MOM5 | medoid_objective | 3 | 5013.27 ± 30.9264 | 4981.21 | 5042.92 |
| KMedoids_PAM | MOM5 | swap_count | 3 | 4.66667 ± 1.52753 | 3 | 6 |
| KMedoids_PAM | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | NAIVE | heldout_ari | 3 | 0.58254 ± 0.0554534 | 0.518941 | 0.620782 |
| KMedoids_PAM | NAIVE | medoid_objective | 3 | 4984.01 ± 30.348 | 4950.02 | 5008.4 |
| KMedoids_PAM | NAIVE | swap_count | 3 | 3.33333 ± 0.57735 | 3 | 4 |
| KMedoids_PAM | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | ORIGINAL | heldout_ari | 3 | 0.58254 ± 0.0554534 | 0.518941 | 0.620782 |
| KMedoids_PAM | ORIGINAL | medoid_objective | 3 | 4970.23 ± 28.6691 | 4939.28 | 4995.88 |
| KMedoids_PAM | ORIGINAL | swap_count | 3 | 3.33333 ± 0.57735 | 3 | 4 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| KMedoids_PAM | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM10 | heldout_ari | 3 | 0.764846 ± 0.104339 | 0.683179 | 0.882389 |
| KMedoids_PAM | LM10 | medoid_objective | 3 | 396.349 ± 14.3627 | 380.6 | 408.726 |
| KMedoids_PAM | LM10 | swap_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| KMedoids_PAM | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | LM5 | heldout_ari | 3 | 0.765821 ± 0.105988 | 0.683179 | 0.885316 |
| KMedoids_PAM | LM5 | medoid_objective | 3 | 375.485 ± 5.77206 | 369.236 | 380.616 |
| KMedoids_PAM | LM5 | swap_count | 3 | 1 ± 1 | 0 | 2 |
| KMedoids_PAM | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM10 | heldout_ari | 3 | 0.782828 ± 0.088757 | 0.731584 | 0.885316 |
| KMedoids_PAM | MOM10 | medoid_objective | 3 | 418.133 ± 11.9212 | 404.468 | 426.401 |
| KMedoids_PAM | MOM10 | swap_count | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | MOM5 | heldout_ari | 3 | 0.781264 ± 0.0996402 | 0.683179 | 0.882389 |
| KMedoids_PAM | MOM5 | medoid_objective | 3 | 380.383 ± 3.10515 | 376.807 | 382.4 |
| KMedoids_PAM | MOM5 | swap_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |
| KMedoids_PAM | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | NAIVE | heldout_ari | 3 | 0.765488 ± 0.105131 | 0.688735 | 0.885316 |
| KMedoids_PAM | NAIVE | medoid_objective | 3 | 376.563 ± 4.75475 | 371.995 | 381.484 |
| KMedoids_PAM | NAIVE | swap_count | 3 | 1 ± 1 | 0 | 2 |
| KMedoids_PAM | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMedoids_PAM | ORIGINAL | heldout_ari | 3 | 0.767673 ± 0.103849 | 0.688735 | 0.885316 |
| KMedoids_PAM | ORIGINAL | medoid_objective | 3 | 344.107 ± 1.50022 | 342.665 | 345.66 |
| KMedoids_PAM | ORIGINAL | swap_count | 3 | 0.666667 ± 0.57735 | 0 | 1 |

## Protocol and caveats

- PAM uses the Euclidean sum-of-dissimilarities medoid objective with BUILD initialization and exhaustive improving SWAPs.
- The method is deterministic given the split; the three seed IDs vary data splits and do not represent stochastic PAM restarts.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the PAM objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- This custom Python implementation follows PAM BUILD/SWAP and its upstream tie order, but is not a reproduction of the authors' original software. Direct execution of scikit-learn-extra was unavailable in the project environment.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: PAM stores a full pairwise distance matrix and is intended for small/medium samples; no large-scale medoid variant is tested.
- Limitation: The feature augmentation is generic, not a canonical PAM adaptation, and changes Euclidean geometry by design.
- Limitation: No objective-aware L-moment core replacement is mathematically claimed; medoids and original dissimilarity minimization remain intact.
- Audit note: The custom implementation follows BUILD/SWAP tie iteration from scikit-learn-extra source commit da55e27dbbc4c028874ab4f1e1057bd073480ba1 and matches a definition-level test oracle. Direct execution of that package was not achieved: SciPy source-build metadata failed because the Cython compiler check could not run.
- Audit note: CPU execution and GPU non-use are recorded. Wall-clock runtime and peak process memory were not captured by the v3 adapter and are not inferred retrospectively.
- Audit note: All 36 v2/v3 paired output hashes match; this tie-policy conformance correction left this pilot output unchanged.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/kmedoids_pam_realdata_v3/protocol_runs.json`
- Raw SHA-256: `4f6650323cf0744c11f2467286a7af5838ef661d4879cd47146c5b81b1ea853f`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).
