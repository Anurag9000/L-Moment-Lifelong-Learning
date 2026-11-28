# Real-data cross-family LM protocol 1 — exploratory pilot

Executed on Kakarot from source commit `13d11067cc7ec5ae1cbcb1762defd11ca60d5536`.
Adapter/statistics source SHA-256: `4f87fcd53e8d767cd976a79024860a0a6799254ecc1926118c8ed4c4f174a8d1`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [UCI record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [UCI record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes partitions without reshuffling; those partitions were collected from disjoint groups of contributors. Each seed uses 800 rows sampled without replacement from the official training partition using indices independent of target values, while retaining the complete official test partition. Features are standardized using only the training partition. Target arrays are not passed to estimator adapters; Wine targets affect only split stratification and held-out scoring.

## Execution quality flags

- Estimator non-convergence flags by method: none.
- MLP iteration-limit flags: 0 observations.

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| GaussianMixture | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | heldout_ari | 3 | 0.477201 ± 0.0462746 | 0.429457 | 0.521852 |
| GaussianMixture | LM10 | iterations | 3 | 5.66667 ± 2.88675 | 4 | 9 |
| GaussianMixture | LM10 | lower_bound | 3 | 61.5775 ± 0.905622 | 60.6184 | 62.4179 |
| GaussianMixture | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | heldout_ari | 3 | 0.402948 ± 0.0361773 | 0.36406 | 0.435606 |
| GaussianMixture | LM5 | iterations | 3 | 6 ± 2.64575 | 4 | 9 |
| GaussianMixture | LM5 | lower_bound | 3 | 43.3714 ± 0.739516 | 42.8864 | 44.2225 |
| GaussianMixture | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | heldout_ari | 3 | 0.385578 ± 0.0820129 | 0.30073 | 0.464427 |
| GaussianMixture | MOM10 | iterations | 3 | 5 ± 4.3589 | 2 | 10 |
| GaussianMixture | MOM10 | lower_bound | 3 | 51.3438 ± 1.22068 | 50.3967 | 52.7214 |
| GaussianMixture | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | heldout_ari | 3 | 0.373396 ± 0.0550545 | 0.309903 | 0.407878 |
| GaussianMixture | MOM5 | iterations | 3 | 5 ± 3 | 2 | 8 |
| GaussianMixture | MOM5 | lower_bound | 3 | 41.7288 ± 2.33411 | 39.2356 | 43.862 |
| GaussianMixture | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | heldout_ari | 3 | 0.449254 ± 0.0368885 | 0.42198 | 0.491226 |
| GaussianMixture | NAIVE | iterations | 3 | 5.33333 ± 1.52753 | 4 | 7 |
| GaussianMixture | NAIVE | lower_bound | 3 | 43.6814 ± 0.836423 | 42.7985 | 44.4619 |
| GaussianMixture | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | heldout_ari | 3 | 0.41202 ± 0.0354957 | 0.375922 | 0.446881 |
| GaussianMixture | ORIGINAL | iterations | 3 | 5.66667 ± 1.52753 | 4 | 7 |
| GaussianMixture | ORIGINAL | lower_bound | 3 | 35.9666 ± 1.68752 | 34.0188 | 36.9889 |
| GaussianMixture | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| GaussianMixture | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | heldout_ari | 3 | 0.240789 ± 0.218445 | -0.0109052 | 0.380986 |
| GaussianMixture | LM10 | iterations | 3 | 15.3333 ± 7.37111 | 7 | 21 |
| GaussianMixture | LM10 | lower_bound | 3 | 1.06596 ± 0.71531 | 0.252323 | 1.59594 |
| GaussianMixture | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | heldout_ari | 3 | 0.584949 ± 0.212301 | 0.449976 | 0.82966 |
| GaussianMixture | LM5 | iterations | 3 | 3.66667 ± 2.88675 | 2 | 7 |
| GaussianMixture | LM5 | lower_bound | 3 | -10.2507 ± 0.662514 | -10.8211 | -9.52405 |
| GaussianMixture | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | heldout_ari | 3 | 0.455867 ± 0.116997 | 0.361501 | 0.586774 |
| GaussianMixture | MOM10 | iterations | 3 | 5 ± 3 | 2 | 8 |
| GaussianMixture | MOM10 | lower_bound | 3 | 0.0614937 ± 1.64306 | -1.73091 | 1.49632 |
| GaussianMixture | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | heldout_ari | 3 | 0.5983 ± 0.177852 | 0.424781 | 0.780189 |
| GaussianMixture | MOM5 | iterations | 3 | 4.33333 ± 3.21455 | 2 | 8 |
| GaussianMixture | MOM5 | lower_bound | 3 | -11.3519 ± 0.183386 | -11.5115 | -11.1516 |
| GaussianMixture | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | heldout_ari | 3 | 0.595414 ± 0.236311 | 0.357092 | 0.82966 |
| GaussianMixture | NAIVE | iterations | 3 | 7.66667 ± 8.14453 | 2 | 17 |
| GaussianMixture | NAIVE | lower_bound | 3 | -7.84333 ± 0.588548 | -8.50017 | -7.36388 |
| GaussianMixture | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | heldout_ari | 3 | 0.814085 ± 0.0765621 | 0.731326 | 0.882389 |
| GaussianMixture | ORIGINAL | iterations | 3 | 2 ± 0 | 2 | 2 |
| GaussianMixture | ORIGINAL | lower_bound | 3 | -11.0962 ± 0.0425644 | -11.1412 | -11.0565 |
| GaussianMixture | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

## Protocol and caveats

- GaussianMixture is the named scikit-learn full-covariance reference; class count is a predeclared task parameter and labels are evaluator-only.
- LM and control variants use the same pooled train-fitted higher-order feature adapter as real-data protocol v2.
- Held-out ARI is external evaluation only; it is not used for fitting, component selection, or configuration choice.
- Convergence flags, lower bounds, and warnings are retained for each variant.
- Limitation: Only Wine and Optdigits are covered, with three seeds per dataset.
- Limitation: No hyperparameter search, strong published baseline reproduction, or confirmatory inference.
- Limitation: Anomaly and clustering labels are task evaluation labels, not learner inputs.
- No result here is a publication-grade or confirmatory claim. The datasets are small, source-specific, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. The manifest also hashes the downloaded UCI files and their exact source URLs.

## Artifact hashes

- Raw result: `results/gmm_real_v1/protocol_runs.json`
- Raw SHA-256: `b996db44b4001571ca3c2bf1f412a7b6ed9f69903488a62da5132c487f6e858e`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `eca8f8ef6114272afa3bfbf36e3895163abbe0293c68e76ac455fde2d4ef9b31`).
