# Fuzzy C-means five-start follow-up — exploratory pilot

Executed on Kakarot from source commit `5ce20e730cb5c298b11a6cb96cb06fe4497cd0e7`.
Adapter/statistics source SHA-256: `cf3775f56e39f6d611b0b259ef2ac1b3677e1962b28fe4d653a6c523901f89c0`.
Execution resources: CPU (GPU used: False; 20 logical CPUs; process peak RSS 444940 KiB).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Discovery metric summary

Coverage and full mapped accuracy use every held-out example. Mapping is evaluation-set Hungarian assignment after predictions are fixed; it is an optimistic post-hoc clustering score, not a learner signal or causal stream map. Prequential scoring is explicitly not applicable to these static batch methods.

| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| digits | FuzzyCMeans | LM10 | 1 | 0.351697 | 0.351697 | 0.213246 | 0.374434 | not_applicable | True | True |
| digits | FuzzyCMeans | LM5 | 1 | 0.351326 | 0.351326 | 0.21317 | 0.374466 | not_applicable | True | True |
| digits | FuzzyCMeans | MOM10 | 1 | 0.349657 | 0.349657 | 0.205456 | 0.378511 | not_applicable | True | True |
| digits | FuzzyCMeans | MOM5 | 1 | 0.349842 | 0.349842 | 0.203208 | 0.365374 | not_applicable | True | True |
| digits | FuzzyCMeans | NAIVE | 1 | 0.351326 | 0.351326 | 0.21317 | 0.374466 | not_applicable | True | True |
| digits | FuzzyCMeans | ORIGINAL | 1 | 0.351141 | 0.351141 | 0.212677 | 0.373644 | not_applicable | True | False |
| wine | FuzzyCMeans | LM10 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeans | LM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeans | MOM10 | 1 | 0.925926 | 0.925926 | 0.77929 | 0.784752 | not_applicable | True | True |
| wine | FuzzyCMeans | MOM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeans | NAIVE | 1 | 0.938272 | 0.938272 | 0.812342 | 0.82245 | not_applicable | True | True |
| wine | FuzzyCMeans | ORIGINAL | 1 | 0.944444 | 0.944444 | 0.830694 | 0.848352 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| FuzzyCMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | LM10 | acc | 3 | 0.351697 ± 0.0344975 | 0.3133 | 0.380078 |
| FuzzyCMeans | LM10 | ari | 3 | 0.213246 ± 0.0196889 | 0.199492 | 0.2358 |
| FuzzyCMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | covered_acc | 3 | 0.351697 ± 0.0344975 | 0.3133 | 0.380078 |
| FuzzyCMeans | LM10 | covered_mapped_accuracy | 3 | 0.351697 ± 0.0344975 | 0.3133 | 0.380078 |
| FuzzyCMeans | LM10 | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| FuzzyCMeans | LM10 | fit_seconds | 3 | 0.0254341 ± 0.000504788 | 0.0249251 | 0.0259346 |
| FuzzyCMeans | LM10 | full_mapped_accuracy | 3 | 0.351697 ± 0.0344975 | 0.3133 | 0.380078 |
| FuzzyCMeans | LM10 | fuzzy_objective | 3 | 4950.39 ± 61.883 | 4881.12 | 5000.22 |
| FuzzyCMeans | LM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 1.59083e-12 | 0.1 | 0.1 |
| FuzzyCMeans | LM10 | iterations | 3 | 10.6667 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM10 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | LM10 | nmi | 3 | 0.374434 ± 0.0122676 | 0.365264 | 0.388369 |
| FuzzyCMeans | LM10 | partition_entropy | 3 | 2.30259 ± 7.95437e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | LM10 | prediction_seconds | 3 | 0.00182278 ± 9.95036e-06 | 0.00181191 | 0.00183144 |
| FuzzyCMeans | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | selected_init | 3 | 2 ± 2 | 0 | 4 |
| FuzzyCMeans | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | LM5 | acc | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | LM5 | ari | 3 | 0.21317 ± 0.0195574 | 0.199492 | 0.235571 |
| FuzzyCMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | covered_acc | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | LM5 | covered_mapped_accuracy | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | LM5 | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| FuzzyCMeans | LM5 | fit_seconds | 3 | 0.0248821 ± 0.000915282 | 0.0241648 | 0.025913 |
| FuzzyCMeans | LM5 | full_mapped_accuracy | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | LM5 | fuzzy_objective | 3 | 4854.51 ± 62.1481 | 4785.26 | 4905.43 |
| FuzzyCMeans | LM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 1.59419e-12 | 0.1 | 0.1 |
| FuzzyCMeans | LM5 | iterations | 3 | 10.6667 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM5 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | LM5 | nmi | 3 | 0.374466 ± 0.0123224 | 0.365264 | 0.388465 |
| FuzzyCMeans | LM5 | partition_entropy | 3 | 2.30259 ± 7.97052e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | LM5 | prediction_seconds | 3 | 0.00174192 ± 4.69673e-05 | 0.00169058 | 0.00178272 |
| FuzzyCMeans | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | selected_init | 3 | 2 ± 2 | 0 | 4 |
| FuzzyCMeans | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM10 | acc | 3 | 0.349657 ± 0.0188329 | 0.328881 | 0.365609 |
| FuzzyCMeans | MOM10 | ari | 3 | 0.205456 ± 0.0116002 | 0.197331 | 0.218741 |
| FuzzyCMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | covered_acc | 3 | 0.349657 ± 0.0188329 | 0.328881 | 0.365609 |
| FuzzyCMeans | MOM10 | covered_mapped_accuracy | 3 | 0.349657 ± 0.0188329 | 0.328881 | 0.365609 |
| FuzzyCMeans | MOM10 | estimated_k | 3 | 7.33333 ± 0.57735 | 7 | 8 |
| FuzzyCMeans | MOM10 | fit_seconds | 3 | 0.0246304 ± 0.000846113 | 0.0241141 | 0.0256069 |
| FuzzyCMeans | MOM10 | full_mapped_accuracy | 3 | 0.349657 ± 0.0188329 | 0.328881 | 0.365609 |
| FuzzyCMeans | MOM10 | fuzzy_objective | 3 | 5141.34 ± 59.4527 | 5073.62 | 5184.94 |
| FuzzyCMeans | MOM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 4.79243e-13 | 0.1 | 0.1 |
| FuzzyCMeans | MOM10 | iterations | 3 | 10.6667 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM10 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | MOM10 | nmi | 3 | 0.378511 ± 0.0195844 | 0.3566 | 0.394312 |
| FuzzyCMeans | MOM10 | partition_entropy | 3 | 2.30259 ± 2.39616e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | MOM10 | prediction_seconds | 3 | 0.00173732 ± 5.4749e-05 | 0.00167509 | 0.00177808 |
| FuzzyCMeans | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | selected_init | 3 | 2 ± 2 | 0 | 4 |
| FuzzyCMeans | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM5 | acc | 3 | 0.349842 ± 0.0400101 | 0.304953 | 0.381747 |
| FuzzyCMeans | MOM5 | ari | 3 | 0.203208 ± 0.0383555 | 0.163866 | 0.240494 |
| FuzzyCMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | covered_acc | 3 | 0.349842 ± 0.0400101 | 0.304953 | 0.381747 |
| FuzzyCMeans | MOM5 | covered_mapped_accuracy | 3 | 0.349842 ± 0.0400101 | 0.304953 | 0.381747 |
| FuzzyCMeans | MOM5 | estimated_k | 3 | 8.33333 ± 1.52753 | 7 | 10 |
| FuzzyCMeans | MOM5 | fit_seconds | 3 | 0.0243176 ± 0.0011299 | 0.0232785 | 0.0255205 |
| FuzzyCMeans | MOM5 | full_mapped_accuracy | 3 | 0.349842 ± 0.0400101 | 0.304953 | 0.381747 |
| FuzzyCMeans | MOM5 | fuzzy_objective | 3 | 4898.88 ± 60.998 | 4829.03 | 4941.65 |
| FuzzyCMeans | MOM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 3.54548e-13 | 0.1 | 0.1 |
| FuzzyCMeans | MOM5 | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM5 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | MOM5 | nmi | 3 | 0.365374 ± 0.030299 | 0.332088 | 0.391347 |
| FuzzyCMeans | MOM5 | partition_entropy | 3 | 2.30259 ± 1.77288e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | MOM5 | prediction_seconds | 3 | 0.00173355 ± 4.14317e-05 | 0.0016902 | 0.00177275 |
| FuzzyCMeans | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | selected_init | 3 | 2.66667 ± 2.3094 | 0 | 4 |
| FuzzyCMeans | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | NAIVE | acc | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | NAIVE | ari | 3 | 0.21317 ± 0.0195574 | 0.199492 | 0.235571 |
| FuzzyCMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | covered_acc | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | NAIVE | covered_mapped_accuracy | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | NAIVE | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| FuzzyCMeans | NAIVE | fit_seconds | 3 | 0.0243905 ± 0.000188835 | 0.0242202 | 0.0245936 |
| FuzzyCMeans | NAIVE | full_mapped_accuracy | 3 | 0.351326 ± 0.0340426 | 0.3133 | 0.378965 |
| FuzzyCMeans | NAIVE | fuzzy_objective | 3 | 4855.32 ± 62.4843 | 4785.79 | 4906.78 |
| FuzzyCMeans | NAIVE | fuzzy_partition_coefficient | 3 | 0.1 ± 1.59285e-12 | 0.1 | 0.1 |
| FuzzyCMeans | NAIVE | iterations | 3 | 10.6667 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | NAIVE | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | NAIVE | nmi | 3 | 0.374466 ± 0.0123224 | 0.365264 | 0.388465 |
| FuzzyCMeans | NAIVE | partition_entropy | 3 | 2.30259 ± 7.96421e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | NAIVE | prediction_seconds | 3 | 0.00172324 ± 3.55192e-05 | 0.00168335 | 0.00175144 |
| FuzzyCMeans | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | selected_init | 3 | 2 ± 2 | 0 | 4 |
| FuzzyCMeans | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | acc | 3 | 0.351141 ± 0.0343535 | 0.312743 | 0.378965 |
| FuzzyCMeans | ORIGINAL | ari | 3 | 0.212677 ± 0.0201111 | 0.198003 | 0.235601 |
| FuzzyCMeans | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | covered_acc | 3 | 0.351141 ± 0.0343535 | 0.312743 | 0.378965 |
| FuzzyCMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.351141 ± 0.0343535 | 0.312743 | 0.378965 |
| FuzzyCMeans | ORIGINAL | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| FuzzyCMeans | ORIGINAL | fit_seconds | 3 | 0.0237267 ± 0.000559741 | 0.023268 | 0.0243504 |
| FuzzyCMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.351141 ± 0.0343535 | 0.312743 | 0.378965 |
| FuzzyCMeans | ORIGINAL | fuzzy_objective | 3 | 4773.33 ± 46.188 | 4720 | 4800 |
| FuzzyCMeans | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.1 ± 1.59386e-12 | 0.1 | 0.1 |
| FuzzyCMeans | ORIGINAL | iterations | 3 | 10.6667 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | ORIGINAL | nmi | 3 | 0.373644 ± 0.0127188 | 0.363794 | 0.388003 |
| FuzzyCMeans | ORIGINAL | partition_entropy | 3 | 2.30259 ± 7.96926e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | ORIGINAL | prediction_seconds | 3 | 0.00167691 ± 1.21008e-05 | 0.00166332 | 0.00168652 |
| FuzzyCMeans | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | selected_init | 3 | 2 ± 2 | 0 | 4 |
| FuzzyCMeans | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| FuzzyCMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | LM10 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM10 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM10 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | LM10 | fit_seconds | 3 | 0.00755102 ± 0.00121798 | 0.00644191 | 0.0088545 |
| FuzzyCMeans | LM10 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM10 | fuzzy_objective | 3 | 788.108 ± 53.2883 | 727.437 | 827.325 |
| FuzzyCMeans | LM10 | fuzzy_partition_coefficient | 3 | 0.454976 ± 0.0126736 | 0.443073 | 0.4683 |
| FuzzyCMeans | LM10 | iterations | 3 | 36 ± 8.544 | 28 | 45 |
| FuzzyCMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM10 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | LM10 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | LM10 | partition_entropy | 3 | 0.924521 ± 0.0169113 | 0.90656 | 0.940139 |
| FuzzyCMeans | LM10 | prediction_seconds | 3 | 6.53763e-05 ± 4.48694e-06 | 6.0296e-05 | 6.8797e-05 |
| FuzzyCMeans | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | selected_init | 3 | 1.33333 ± 0.57735 | 1 | 2 |
| FuzzyCMeans | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | LM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | LM5 | fit_seconds | 3 | 0.00684114 ± 0.000849371 | 0.00602079 | 0.00771682 |
| FuzzyCMeans | LM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM5 | fuzzy_objective | 3 | 622.889 ± 11.8211 | 609.248 | 630.129 |
| FuzzyCMeans | LM5 | fuzzy_partition_coefficient | 3 | 0.45963 ± 0.00968014 | 0.450864 | 0.470019 |
| FuzzyCMeans | LM5 | iterations | 3 | 29.3333 ± 3.05505 | 26 | 32 |
| FuzzyCMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM5 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | LM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | LM5 | partition_entropy | 3 | 0.917888 ± 0.0126363 | 0.904137 | 0.92899 |
| FuzzyCMeans | LM5 | prediction_seconds | 3 | 6.58567e-05 ± 3.87679e-06 | 6.1786e-05 | 6.9505e-05 |
| FuzzyCMeans | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | selected_init | 3 | 4 ± 0 | 4 | 4 |
| FuzzyCMeans | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM10 | acc | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeans | MOM10 | ari | 3 | 0.77929 ± 0.00155612 | 0.777493 | 0.780189 |
| FuzzyCMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | covered_acc | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeans | MOM10 | covered_mapped_accuracy | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeans | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | MOM10 | fit_seconds | 3 | 0.00772331 ± 0.00149727 | 0.00652394 | 0.00940139 |
| FuzzyCMeans | MOM10 | full_mapped_accuracy | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeans | MOM10 | fuzzy_objective | 3 | 809.331 ± 37.2065 | 766.455 | 833.131 |
| FuzzyCMeans | MOM10 | fuzzy_partition_coefficient | 3 | 0.44501 ± 0.0177877 | 0.434647 | 0.465549 |
| FuzzyCMeans | MOM10 | iterations | 3 | 33 ± 8.544 | 24 | 41 |
| FuzzyCMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM10 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | MOM10 | nmi | 3 | 0.784752 ± 0.00383454 | 0.782538 | 0.78918 |
| FuzzyCMeans | MOM10 | partition_entropy | 3 | 0.937093 ± 0.0249577 | 0.908292 | 0.952373 |
| FuzzyCMeans | MOM10 | prediction_seconds | 3 | 6.5285e-05 ± 4.41673e-07 | 6.4775e-05 | 6.5541e-05 |
| FuzzyCMeans | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | selected_init | 3 | 2.66667 ± 1.52753 | 1 | 4 |
| FuzzyCMeans | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | MOM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | MOM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | MOM5 | fit_seconds | 3 | 0.00728515 ± 0.00116026 | 0.00618411 | 0.00849672 |
| FuzzyCMeans | MOM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | MOM5 | fuzzy_objective | 3 | 628.971 ± 9.72346 | 618.42 | 637.571 |
| FuzzyCMeans | MOM5 | fuzzy_partition_coefficient | 3 | 0.452521 ± 0.00874442 | 0.447098 | 0.462609 |
| FuzzyCMeans | MOM5 | iterations | 3 | 31.6667 ± 6.02771 | 26 | 38 |
| FuzzyCMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM5 | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | MOM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | MOM5 | partition_entropy | 3 | 0.92771 ± 0.0115926 | 0.914329 | 0.93472 |
| FuzzyCMeans | MOM5 | prediction_seconds | 3 | 6.49577e-05 ± 3.26881e-06 | 6.1284e-05 | 6.7545e-05 |
| FuzzyCMeans | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | selected_init | 3 | 1.66667 ± 1.52753 | 0 | 3 |
| FuzzyCMeans | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | NAIVE | acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeans | NAIVE | ari | 3 | 0.812342 ± 0.028056 | 0.779946 | 0.828541 |
| FuzzyCMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | covered_acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeans | NAIVE | covered_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeans | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | NAIVE | fit_seconds | 3 | 0.00730645 ± 0.000467458 | 0.00701672 | 0.00784572 |
| FuzzyCMeans | NAIVE | full_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeans | NAIVE | fuzzy_objective | 3 | 626.357 ± 9.39084 | 615.585 | 632.82 |
| FuzzyCMeans | NAIVE | fuzzy_partition_coefficient | 3 | 0.456254 ± 0.013784 | 0.441258 | 0.468372 |
| FuzzyCMeans | NAIVE | iterations | 3 | 29.6667 ± 3.21455 | 26 | 32 |
| FuzzyCMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | NAIVE | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | NAIVE | nmi | 3 | 0.82245 ± 0.0539306 | 0.760176 | 0.853586 |
| FuzzyCMeans | NAIVE | partition_entropy | 3 | 0.922676 ± 0.0182356 | 0.906443 | 0.942407 |
| FuzzyCMeans | NAIVE | prediction_seconds | 3 | 6.74717e-05 ± 4.40315e-06 | 6.3599e-05 | 7.2261e-05 |
| FuzzyCMeans | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | selected_init | 3 | 1.33333 ± 0.57735 | 1 | 2 |
| FuzzyCMeans | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeans | ORIGINAL | ari | 3 | 0.830694 ± 0.0535779 | 0.778225 | 0.885316 |
| FuzzyCMeans | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | covered_acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeans | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeans | ORIGINAL | fit_seconds | 3 | 0.00668184 ± 0.000630061 | 0.00618929 | 0.00739182 |
| FuzzyCMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeans | ORIGINAL | fuzzy_objective | 3 | 500.114 ± 2.15105 | 498.698 | 502.589 |
| FuzzyCMeans | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.472589 ± 0.00848076 | 0.463658 | 0.480534 |
| FuzzyCMeans | ORIGINAL | iterations | 3 | 26.6667 ± 2.3094 | 24 | 28 |
| FuzzyCMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | n_init | 3 | 5 ± 0 | 5 | 5 |
| FuzzyCMeans | ORIGINAL | nmi | 3 | 0.848352 ± 0.0220926 | 0.824112 | 0.867357 |
| FuzzyCMeans | ORIGINAL | partition_entropy | 3 | 0.899427 ± 0.0107746 | 0.889168 | 0.910652 |
| FuzzyCMeans | ORIGINAL | prediction_seconds | 3 | 6.30703e-05 ± 1.78761e-06 | 6.1645e-05 | 6.5076e-05 |
| FuzzyCMeans | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | selected_init | 3 | 3.33333 ± 1.1547 | 2 | 4 |
| FuzzyCMeans | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- Five independent membership initializations use the same objective, and the minimum training fuzzy objective is selected without evaluator labels.
- Three split seeds define data splits; each split and feature variant uses five deterministic initialization seeds.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the fuzzy C-means objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- Static clustering has prequential status not_applicable with an explicit reason; full mapped accuracy uses the evaluation-set Hungarian protocol.
- This is a custom implementation of the standard fuzzy C-means objective and alternating updates, not an original software reproduction.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: Five-start selection mitigates but does not eliminate local minima or characterize initialization sensitivity exhaustively.
- Limitation: The feature augmentation is generic, not a canonical fuzzy C-means adaptation, and changes Euclidean geometry by design.
- Limitation: No objective-aware L-moment core replacement is mathematically claimed; fuzzy memberships and weighted squared-error minimization remain intact.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/fuzzy_cmeans_multistart_realdata_v1/protocol_runs.json`
- Raw SHA-256: `a693e30c464758e28f7942ba370dea824dd278a5d1b642f552de1e7bde5e6742`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).

## Multi-start follow-up and partition diagnostics

Each cell fits five deterministic initializations on training features and selects the fit with lowest training fuzzy objective. Held-out labels do not affect initialization or selection. All comparisons use the same five-start budget.

| Dataset | Variant | ARI mean ± SD | Full mapped accuracy | FPC | Entropy | Estimated clusters | Mean fit seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| wine | ORIGINAL | 0.8307 ± 0.0536 | 0.9444 | 0.4726 | 0.8994 | 3.00 | 0.00668 |
| wine | LM5 | 0.8315 ± 0.0936 | 0.9444 | 0.4596 | 0.9179 | 3.00 | 0.00684 |
| wine | LM10 | 0.8315 ± 0.0936 | 0.9444 | 0.4550 | 0.9245 | 3.00 | 0.00755 |
| wine | MOM5 | 0.8315 ± 0.0936 | 0.9444 | 0.4525 | 0.9277 | 3.00 | 0.00729 |
| wine | MOM10 | 0.7793 ± 0.0016 | 0.9259 | 0.4450 | 0.9371 | 3.00 | 0.00772 |
| wine | NAIVE | 0.8123 ± 0.0281 | 0.9383 | 0.4563 | 0.9227 | 3.00 | 0.00731 |
| digits | ORIGINAL | 0.2127 ± 0.0201 | 0.3511 | 0.1000 | 2.3026 | 8.67 | 0.02373 |
| digits | LM5 | 0.2132 ± 0.0196 | 0.3513 | 0.1000 | 2.3026 | 8.67 | 0.02488 |
| digits | LM10 | 0.2132 ± 0.0197 | 0.3517 | 0.1000 | 2.3026 | 8.67 | 0.02543 |
| digits | MOM5 | 0.2032 ± 0.0384 | 0.3498 | 0.1000 | 2.3026 | 8.33 | 0.02432 |
| digits | MOM10 | 0.2055 ± 0.0116 | 0.3497 | 0.1000 | 2.3026 | 7.33 | 0.02463 |
| digits | NAIVE | 0.2132 ± 0.0196 | 0.3513 | 0.1000 | 2.3026 | 8.67 | 0.02439 |

Five starts did not resolve the Optdigits collapse: every variant still has near-uniform memberships (FPC 0.1, entropy log 10), and the argmax assignments estimate fewer than ten clusters on average. Treat its ARI and mapped accuracy as invalid indicators of a useful ten-cluster partition. This remains a negative result for the tested representation, scaling, fuzzifier, and initialization policy.

On Wine, ORIGINAL, LM5, and LM10 are close in mean ARI; MOM10 is lower. These results are exploratory, with three splits, and no variant was selected from held-out outcomes.
