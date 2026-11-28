# Fuzzy C-means real-data v1 — exploratory pilot

Executed on Kakarot from source commit `684161e8bf5f306d69aa7fa641b00ea683579296`.
Adapter/statistics source SHA-256: `62d5a7a4da6085ad9f229602f997908ce2e0b8329c83fc72795878e298d73acf`.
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
| digits | FuzzyCMeans | LM10 | 1 | 0.350399 | 0.350399 | 0.206694 | 0.378097 | not_applicable | True | True |
| digits | FuzzyCMeans | LM5 | 1 | 0.350213 | 0.350213 | 0.206651 | 0.378211 | not_applicable | True | True |
| digits | FuzzyCMeans | MOM10 | 1 | 0.331664 | 0.331664 | 0.212061 | 0.387974 | not_applicable | True | True |
| digits | FuzzyCMeans | MOM5 | 1 | 0.347431 | 0.347431 | 0.206088 | 0.37693 | not_applicable | True | True |
| digits | FuzzyCMeans | NAIVE | 1 | 0.350213 | 0.350213 | 0.206651 | 0.378211 | not_applicable | True | True |
| digits | FuzzyCMeans | ORIGINAL | 1 | 0.349471 | 0.349471 | 0.206308 | 0.377475 | not_applicable | True | False |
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
| FuzzyCMeans | LM10 | acc | 3 | 0.350399 ± 0.0388198 | 0.307179 | 0.382304 |
| FuzzyCMeans | LM10 | ari | 3 | 0.206694 ± 0.0157896 | 0.19215 | 0.223488 |
| FuzzyCMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | covered_acc | 3 | 0.350399 ± 0.0388198 | 0.307179 | 0.382304 |
| FuzzyCMeans | LM10 | covered_mapped_accuracy | 3 | 0.350399 ± 0.0388198 | 0.307179 | 0.382304 |
| FuzzyCMeans | LM10 | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | LM10 | fit_seconds | 3 | 0.00567896 ± 0.00043426 | 0.00518402 | 0.00599611 |
| FuzzyCMeans | LM10 | full_mapped_accuracy | 3 | 0.350399 ± 0.0388198 | 0.307179 | 0.382304 |
| FuzzyCMeans | LM10 | fuzzy_objective | 3 | 4950.39 ± 61.883 | 4881.12 | 5000.22 |
| FuzzyCMeans | LM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 7.74107e-13 | 0.1 | 0.1 |
| FuzzyCMeans | LM10 | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM10 | nmi | 3 | 0.378097 ± 0.0115448 | 0.369668 | 0.391255 |
| FuzzyCMeans | LM10 | partition_entropy | 3 | 2.30259 ± 3.8703e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | LM10 | prediction_seconds | 3 | 0.00186496 ± 9.18945e-05 | 0.00178773 | 0.00196659 |
| FuzzyCMeans | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | LM5 | acc | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | LM5 | ari | 3 | 0.206651 ± 0.0158498 | 0.192019 | 0.223488 |
| FuzzyCMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | covered_acc | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | LM5 | covered_mapped_accuracy | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | LM5 | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | LM5 | fit_seconds | 3 | 0.00514132 ± 0.000414337 | 0.00467673 | 0.00547258 |
| FuzzyCMeans | LM5 | full_mapped_accuracy | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | LM5 | fuzzy_objective | 3 | 4854.51 ± 62.1481 | 4785.26 | 4905.43 |
| FuzzyCMeans | LM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 7.73315e-13 | 0.1 | 0.1 |
| FuzzyCMeans | LM5 | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM5 | nmi | 3 | 0.378211 ± 0.0114761 | 0.369668 | 0.391255 |
| FuzzyCMeans | LM5 | partition_entropy | 3 | 2.30259 ± 3.86666e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | LM5 | prediction_seconds | 3 | 0.00171985 ± 7.65425e-05 | 0.00164516 | 0.00179812 |
| FuzzyCMeans | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM10 | acc | 3 | 0.331664 ± 0.0343535 | 0.292154 | 0.35448 |
| FuzzyCMeans | MOM10 | ari | 3 | 0.212061 ± 0.0102464 | 0.200295 | 0.219025 |
| FuzzyCMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | covered_acc | 3 | 0.331664 ± 0.0343535 | 0.292154 | 0.35448 |
| FuzzyCMeans | MOM10 | covered_mapped_accuracy | 3 | 0.331664 ± 0.0343535 | 0.292154 | 0.35448 |
| FuzzyCMeans | MOM10 | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | MOM10 | fit_seconds | 3 | 0.00543816 ± 0.000509695 | 0.00497891 | 0.00598654 |
| FuzzyCMeans | MOM10 | full_mapped_accuracy | 3 | 0.331664 ± 0.0343535 | 0.292154 | 0.35448 |
| FuzzyCMeans | MOM10 | fuzzy_objective | 3 | 5141.34 ± 59.4527 | 5073.62 | 5184.94 |
| FuzzyCMeans | MOM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 4.42865e-12 | 0.1 | 0.1 |
| FuzzyCMeans | MOM10 | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM10 | nmi | 3 | 0.387974 ± 0.0176942 | 0.367983 | 0.401625 |
| FuzzyCMeans | MOM10 | partition_entropy | 3 | 2.30259 ± 2.2143e-11 | 2.30259 | 2.30259 |
| FuzzyCMeans | MOM10 | prediction_seconds | 3 | 0.00183426 ± 0.000185273 | 0.00171439 | 0.00204766 |
| FuzzyCMeans | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | MOM5 | acc | 3 | 0.347431 ± 0.0424912 | 0.299388 | 0.380078 |
| FuzzyCMeans | MOM5 | ari | 3 | 0.206088 ± 0.0182033 | 0.188312 | 0.224691 |
| FuzzyCMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | covered_acc | 3 | 0.347431 ± 0.0424912 | 0.299388 | 0.380078 |
| FuzzyCMeans | MOM5 | covered_mapped_accuracy | 3 | 0.347431 ± 0.0424912 | 0.299388 | 0.380078 |
| FuzzyCMeans | MOM5 | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | MOM5 | fit_seconds | 3 | 0.00522761 ± 0.000430052 | 0.00494027 | 0.00572202 |
| FuzzyCMeans | MOM5 | full_mapped_accuracy | 3 | 0.347431 ± 0.0424912 | 0.299388 | 0.380078 |
| FuzzyCMeans | MOM5 | fuzzy_objective | 3 | 4898.88 ± 60.998 | 4829.03 | 4941.65 |
| FuzzyCMeans | MOM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 8.07924e-13 | 0.1 | 0.1 |
| FuzzyCMeans | MOM5 | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM5 | nmi | 3 | 0.37693 ± 0.014009 | 0.365532 | 0.39257 |
| FuzzyCMeans | MOM5 | partition_entropy | 3 | 2.30259 ± 4.03976e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | MOM5 | prediction_seconds | 3 | 0.00177231 ± 0.000158731 | 0.00161308 | 0.00193054 |
| FuzzyCMeans | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | NAIVE | acc | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | NAIVE | ari | 3 | 0.206651 ± 0.0158498 | 0.192019 | 0.223488 |
| FuzzyCMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | covered_acc | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | NAIVE | covered_mapped_accuracy | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | NAIVE | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | NAIVE | fit_seconds | 3 | 0.0053402 ± 0.000538109 | 0.00502095 | 0.00596147 |
| FuzzyCMeans | NAIVE | full_mapped_accuracy | 3 | 0.350213 ± 0.0391296 | 0.306622 | 0.382304 |
| FuzzyCMeans | NAIVE | fuzzy_objective | 3 | 4855.32 ± 62.4843 | 4785.79 | 4906.78 |
| FuzzyCMeans | NAIVE | fuzzy_partition_coefficient | 3 | 0.1 ± 7.80029e-13 | 0.1 | 0.1 |
| FuzzyCMeans | NAIVE | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | NAIVE | nmi | 3 | 0.378211 ± 0.0114761 | 0.369668 | 0.391255 |
| FuzzyCMeans | NAIVE | partition_entropy | 3 | 2.30259 ± 3.90014e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | NAIVE | prediction_seconds | 3 | 0.0017496 ± 0.000119596 | 0.00167197 | 0.00188733 |
| FuzzyCMeans | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | acc | 3 | 0.349471 ± 0.0392981 | 0.305509 | 0.381191 |
| FuzzyCMeans | ORIGINAL | ari | 3 | 0.206308 ± 0.0154636 | 0.191871 | 0.222626 |
| FuzzyCMeans | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | covered_acc | 3 | 0.349471 ± 0.0392981 | 0.305509 | 0.381191 |
| FuzzyCMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.349471 ± 0.0392981 | 0.305509 | 0.381191 |
| FuzzyCMeans | ORIGINAL | estimated_k | 3 | 8 ± 0 | 8 | 8 |
| FuzzyCMeans | ORIGINAL | fit_seconds | 3 | 0.00488344 ± 0.000484753 | 0.00433483 | 0.00525397 |
| FuzzyCMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.349471 ± 0.0392981 | 0.305509 | 0.381191 |
| FuzzyCMeans | ORIGINAL | fuzzy_objective | 3 | 4773.33 ± 46.188 | 4720 | 4800 |
| FuzzyCMeans | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.1 ± 7.74694e-13 | 0.1 | 0.1 |
| FuzzyCMeans | ORIGINAL | iterations | 3 | 10.3333 ± 0.57735 | 10 | 11 |
| FuzzyCMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | nmi | 3 | 0.377475 ± 0.0112102 | 0.369134 | 0.390218 |
| FuzzyCMeans | ORIGINAL | partition_entropy | 3 | 2.30259 ± 3.87344e-12 | 2.30259 | 2.30259 |
| FuzzyCMeans | ORIGINAL | prediction_seconds | 3 | 0.00159895 ± 0.000123245 | 0.00148023 | 0.00172627 |
| FuzzyCMeans | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | LM10 | fit_seconds | 3 | 0.00155655 ± 0.000221846 | 0.00135407 | 0.00179369 |
| FuzzyCMeans | LM10 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM10 | fuzzy_objective | 3 | 788.108 ± 53.2883 | 727.437 | 827.325 |
| FuzzyCMeans | LM10 | fuzzy_partition_coefficient | 3 | 0.454975 ± 0.0126737 | 0.443073 | 0.4683 |
| FuzzyCMeans | LM10 | iterations | 3 | 30.3333 ± 2.08167 | 28 | 32 |
| FuzzyCMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM10 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | LM10 | partition_entropy | 3 | 0.924522 ± 0.0169116 | 0.90656 | 0.940139 |
| FuzzyCMeans | LM10 | prediction_seconds | 3 | 6.58937e-05 ± 4.59628e-06 | 6.2767e-05 | 7.1171e-05 |
| FuzzyCMeans | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | LM5 | fit_seconds | 3 | 0.00147373 ± 0.000241377 | 0.00124074 | 0.0017227 |
| FuzzyCMeans | LM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | LM5 | fuzzy_objective | 3 | 622.889 ± 11.8211 | 609.248 | 630.129 |
| FuzzyCMeans | LM5 | fuzzy_partition_coefficient | 3 | 0.459629 ± 0.00968008 | 0.450864 | 0.470018 |
| FuzzyCMeans | LM5 | iterations | 3 | 29 ± 2.64575 | 26 | 31 |
| FuzzyCMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | LM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | LM5 | partition_entropy | 3 | 0.917889 ± 0.0126362 | 0.904138 | 0.92899 |
| FuzzyCMeans | LM5 | prediction_seconds | 3 | 6.5485e-05 ± 6.08229e-06 | 5.9633e-05 | 7.1774e-05 |
| FuzzyCMeans | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | MOM10 | fit_seconds | 3 | 0.00162231 ± 0.000539029 | 0.00130639 | 0.0022447 |
| FuzzyCMeans | MOM10 | full_mapped_accuracy | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeans | MOM10 | fuzzy_objective | 3 | 809.331 ± 37.2065 | 766.455 | 833.131 |
| FuzzyCMeans | MOM10 | fuzzy_partition_coefficient | 3 | 0.445009 ± 0.0177873 | 0.434647 | 0.465548 |
| FuzzyCMeans | MOM10 | iterations | 3 | 32.3333 ± 9.29157 | 26 | 43 |
| FuzzyCMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM10 | nmi | 3 | 0.784752 ± 0.00383454 | 0.782538 | 0.78918 |
| FuzzyCMeans | MOM10 | partition_entropy | 3 | 0.937093 ± 0.0249572 | 0.908293 | 0.952373 |
| FuzzyCMeans | MOM10 | prediction_seconds | 3 | 6.1718e-05 ± 3.48417e-06 | 5.8307e-05 | 6.5271e-05 |
| FuzzyCMeans | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | MOM5 | fit_seconds | 3 | 0.00150493 ± 0.000323922 | 0.00119559 | 0.00184169 |
| FuzzyCMeans | MOM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeans | MOM5 | fuzzy_objective | 3 | 628.971 ± 9.72346 | 618.42 | 637.571 |
| FuzzyCMeans | MOM5 | fuzzy_partition_coefficient | 3 | 0.452521 ± 0.00874457 | 0.447098 | 0.462609 |
| FuzzyCMeans | MOM5 | iterations | 3 | 30.6667 ± 4.50925 | 26 | 35 |
| FuzzyCMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | MOM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeans | MOM5 | partition_entropy | 3 | 0.92771 ± 0.0115928 | 0.914329 | 0.934721 |
| FuzzyCMeans | MOM5 | prediction_seconds | 3 | 6.26223e-05 ± 3.83579e-06 | 5.9444e-05 | 6.6883e-05 |
| FuzzyCMeans | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | NAIVE | fit_seconds | 3 | 0.00142529 ± 0.000199819 | 0.00122866 | 0.00162815 |
| FuzzyCMeans | NAIVE | full_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeans | NAIVE | fuzzy_objective | 3 | 626.357 ± 9.39084 | 615.585 | 632.82 |
| FuzzyCMeans | NAIVE | fuzzy_partition_coefficient | 3 | 0.456254 ± 0.0137839 | 0.441258 | 0.468371 |
| FuzzyCMeans | NAIVE | iterations | 3 | 29.3333 ± 2.51661 | 27 | 32 |
| FuzzyCMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeans | NAIVE | nmi | 3 | 0.82245 ± 0.0539306 | 0.760176 | 0.853586 |
| FuzzyCMeans | NAIVE | partition_entropy | 3 | 0.922677 ± 0.0182355 | 0.906444 | 0.942408 |
| FuzzyCMeans | NAIVE | prediction_seconds | 3 | 6.40023e-05 ± 5.51743e-06 | 5.8675e-05 | 6.9692e-05 |
| FuzzyCMeans | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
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
| FuzzyCMeans | ORIGINAL | fit_seconds | 3 | 0.00139053 ± 0.000100351 | 0.00131259 | 0.00150376 |
| FuzzyCMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeans | ORIGINAL | fuzzy_objective | 3 | 500.114 ± 2.15105 | 498.698 | 502.589 |
| FuzzyCMeans | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.472589 ± 0.00848081 | 0.463658 | 0.480533 |
| FuzzyCMeans | ORIGINAL | iterations | 3 | 25.3333 ± 2.88675 | 22 | 27 |
| FuzzyCMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeans | ORIGINAL | nmi | 3 | 0.848352 ± 0.0220926 | 0.824112 | 0.867357 |
| FuzzyCMeans | ORIGINAL | partition_entropy | 3 | 0.899428 ± 0.0107747 | 0.889169 | 0.910653 |
| FuzzyCMeans | ORIGINAL | prediction_seconds | 3 | 6.56707e-05 ± 3.9321e-06 | 6.1318e-05 | 6.8966e-05 |
| FuzzyCMeans | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeans | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- Fuzzy C-means alternates weighted centroid updates and normalized membership updates to reduce the fuzzy squared-error objective.
- Three split seeds vary data splits and initialize the fuzzy membership matrix deterministically.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the fuzzy C-means objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- Static clustering has prequential status not_applicable with an explicit reason; full mapped accuracy uses the evaluation-set Hungarian protocol.
- This is a custom implementation of the standard fuzzy C-means objective and alternating updates, not an original software reproduction.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: Single random initialization per split; local minima and initialization sensitivity are not explored.
- Limitation: The feature augmentation is generic, not a canonical fuzzy C-means adaptation, and changes Euclidean geometry by design.
- Limitation: No objective-aware L-moment core replacement is mathematically claimed; fuzzy memberships and weighted squared-error minimization remain intact.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/fuzzy_cmeans_realdata_v1/protocol_runs.json`
- Raw SHA-256: `feae53ae7b175cd5b7f49979a520d658ec3894430cb60f7ca61a6e9bb3f2ffa7`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).

## Fuzzy C-means interpretation and diagnostics

Metrics below are means ± sample standard deviations over three splits. Static discovery reports use full held-out coverage, full and covered mapped accuracy, ARI/NMI, and post-hoc evaluation-set Hungarian mapping. Prequential metrics are explicitly not applicable to this batch method.

| Dataset | Variant | ARI | Full mapped accuracy | Fuzzy partition coefficient | Partition entropy | Estimated clusters | Fit seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| wine | ORIGINAL | 0.8307 ± 0.0536 | 0.9444 ± 0.0185 | 0.4726 | 0.8994 | 3 | 0.00139 |
| wine | LM5 | 0.8315 ± 0.0936 | 0.9444 ± 0.0321 | 0.4596 | 0.9179 | 3 | 0.00147 |
| wine | LM10 | 0.8315 ± 0.0936 | 0.9444 ± 0.0321 | 0.4550 | 0.9245 | 3 | 0.00156 |
| wine | MOM5 | 0.8315 ± 0.0936 | 0.9444 ± 0.0321 | 0.4525 | 0.9277 | 3 | 0.00150 |
| wine | MOM10 | 0.7793 ± 0.0016 | 0.9259 ± 0.0000 | 0.4450 | 0.9371 | 3 | 0.00162 |
| wine | NAIVE | 0.8123 ± 0.0281 | 0.9383 ± 0.0107 | 0.4563 | 0.9227 | 3 | 0.00143 |
| digits | ORIGINAL | 0.2063 ± 0.0155 | 0.3495 ± 0.0393 | 0.1000 | 2.3026 | 8 | 0.00488 |
| digits | LM5 | 0.2067 ± 0.0158 | 0.3502 ± 0.0391 | 0.1000 | 2.3026 | 8 | 0.00514 |
| digits | LM10 | 0.2067 ± 0.0158 | 0.3504 ± 0.0388 | 0.1000 | 2.3026 | 8 | 0.00568 |
| digits | MOM5 | 0.2061 ± 0.0182 | 0.3474 ± 0.0425 | 0.1000 | 2.3026 | 8 | 0.00523 |
| digits | MOM10 | 0.2121 ± 0.0102 | 0.3317 ± 0.0344 | 0.1000 | 2.3026 | 8 | 0.00544 |
| digits | NAIVE | 0.2067 ± 0.0158 | 0.3502 ± 0.0391 | 0.1000 | 2.3026 | 8 | 0.00534 |

The Optdigits runs converged numerically but all six variants collapsed to nearly uniform membership: the fuzzy partition coefficient is 0.1000 (the minimum 1/10) and partition entropy is 2.3026 (log 10). Argmax labels therefore do not represent a meaningful ten-cluster partition; the associated ARI and post-hoc mapped accuracy are retained as observed outputs but should not be interpreted as successful clustering. This is a negative result for the current initialization and feature scaling. It motivates an independently specified multi-start and scale-matched follow-up, not tuning these held-out results.

Wine produced nonuniform memberships and converged for all variants. ORIGINAL/LM5/MOM5 have similar mean ARI; LM10 was nearly identical to LM5, while MOM10 was lower. With three splits and one initialization per run, these are descriptive comparisons only. The same data are not used to select the settings.

A first execution attempt failed during report scoring before any result serialization because evaluator metadata lacked `n_clusters`; the scorer was corrected to derive K from the membership matrix. The failed attempt is retained at `docs/evidence/fuzzy-cmeans-real-v1/attempts/attempt-001.md`; the completed run is bound to the corrected committed source revision above.
