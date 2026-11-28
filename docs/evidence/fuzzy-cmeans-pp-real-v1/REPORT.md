# Fuzzy C-means++ real-data v1 — exploratory pilot

Executed on Kakarot from source commit `e03b0479e59a7d38892f05d8afa44d49e3af244f`.
Adapter/statistics source SHA-256: `619ad550237ef320af3514bc7dccd81129a72b5f002412b5e586ad45b24e8506`.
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
| digits | FuzzyCMeansPlusPlus | LM10 | 1 | 0.289186 | 0.289186 | 0.163156 | 0.325598 | not_applicable | True | True |
| digits | FuzzyCMeansPlusPlus | LM5 | 1 | 0.325172 | 0.325172 | 0.166688 | 0.334965 | not_applicable | True | True |
| digits | FuzzyCMeansPlusPlus | MOM10 | 1 | 0.358561 | 0.358561 | 0.215018 | 0.386587 | not_applicable | True | True |
| digits | FuzzyCMeansPlusPlus | MOM5 | 1 | 0.301243 | 0.301243 | 0.178676 | 0.336816 | not_applicable | True | True |
| digits | FuzzyCMeansPlusPlus | NAIVE | 1 | 0.324986 | 0.324986 | 0.166406 | 0.334433 | not_applicable | True | True |
| digits | FuzzyCMeansPlusPlus | ORIGINAL | 1 | 0.324986 | 0.324986 | 0.177526 | 0.343618 | not_applicable | True | False |
| wine | FuzzyCMeansPlusPlus | LM10 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeansPlusPlus | LM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeansPlusPlus | MOM10 | 1 | 0.925926 | 0.925926 | 0.77929 | 0.784752 | not_applicable | True | True |
| wine | FuzzyCMeansPlusPlus | MOM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | FuzzyCMeansPlusPlus | NAIVE | 1 | 0.938272 | 0.938272 | 0.812342 | 0.82245 | not_applicable | True | True |
| wine | FuzzyCMeansPlusPlus | ORIGINAL | 1 | 0.944444 | 0.944444 | 0.830694 | 0.848352 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| FuzzyCMeansPlusPlus | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | LM10 | acc | 3 | 0.289186 ± 0.0118092 | 0.276016 | 0.298831 |
| FuzzyCMeansPlusPlus | LM10 | ari | 3 | 0.163156 ± 0.0159258 | 0.145654 | 0.176795 |
| FuzzyCMeansPlusPlus | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | covered_acc | 3 | 0.289186 ± 0.0118092 | 0.276016 | 0.298831 |
| FuzzyCMeansPlusPlus | LM10 | covered_mapped_accuracy | 3 | 0.289186 ± 0.0118092 | 0.276016 | 0.298831 |
| FuzzyCMeansPlusPlus | LM10 | estimated_k | 3 | 6 ± 1.73205 | 4 | 7 |
| FuzzyCMeansPlusPlus | LM10 | fit_seconds | 3 | 0.00863938 ± 0.000587191 | 0.00829759 | 0.0093174 |
| FuzzyCMeansPlusPlus | LM10 | full_mapped_accuracy | 3 | 0.289186 ± 0.0118092 | 0.276016 | 0.298831 |
| FuzzyCMeansPlusPlus | LM10 | fuzzy_objective | 3 | 4950.39 ± 61.883 | 4881.12 | 5000.22 |
| FuzzyCMeansPlusPlus | LM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 2.52467e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | LM10 | iterations | 3 | 15.3333 ± 1.1547 | 14 | 16 |
| FuzzyCMeansPlusPlus | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | LM10 | nmi | 3 | 0.325598 ± 0.0167563 | 0.306545 | 0.338042 |
| FuzzyCMeansPlusPlus | LM10 | partition_entropy | 3 | 2.30259 ± 1.26234e-11 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | LM10 | prediction_seconds | 3 | 0.00168645 ± 0.000123366 | 0.00155661 | 0.00180211 |
| FuzzyCMeansPlusPlus | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeansPlusPlus | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | LM5 | acc | 3 | 0.325172 ± 0.0394371 | 0.299944 | 0.370618 |
| FuzzyCMeansPlusPlus | LM5 | ari | 3 | 0.166688 ± 0.0346988 | 0.14462 | 0.206683 |
| FuzzyCMeansPlusPlus | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | covered_acc | 3 | 0.325172 ± 0.0394371 | 0.299944 | 0.370618 |
| FuzzyCMeansPlusPlus | LM5 | covered_mapped_accuracy | 3 | 0.325172 ± 0.0394371 | 0.299944 | 0.370618 |
| FuzzyCMeansPlusPlus | LM5 | estimated_k | 3 | 6.66667 ± 1.52753 | 5 | 8 |
| FuzzyCMeansPlusPlus | LM5 | fit_seconds | 3 | 0.00778455 ± 0.000710823 | 0.00698238 | 0.00833618 |
| FuzzyCMeansPlusPlus | LM5 | full_mapped_accuracy | 3 | 0.325172 ± 0.0394371 | 0.299944 | 0.370618 |
| FuzzyCMeansPlusPlus | LM5 | fuzzy_objective | 3 | 4854.51 ± 62.1481 | 4785.26 | 4905.43 |
| FuzzyCMeansPlusPlus | LM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 6.33073e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | LM5 | iterations | 3 | 14.6667 ± 0.57735 | 14 | 15 |
| FuzzyCMeansPlusPlus | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | LM5 | nmi | 3 | 0.334965 ± 0.0516644 | 0.302769 | 0.394558 |
| FuzzyCMeansPlusPlus | LM5 | partition_entropy | 3 | 2.30259 ± 3.16536e-11 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | LM5 | prediction_seconds | 3 | 0.00177374 ± 0.000347397 | 0.00143897 | 0.00213252 |
| FuzzyCMeansPlusPlus | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeansPlusPlus | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | MOM10 | acc | 3 | 0.358561 ± 0.0298968 | 0.324986 | 0.382304 |
| FuzzyCMeansPlusPlus | MOM10 | ari | 3 | 0.215018 ± 0.0451685 | 0.163161 | 0.245772 |
| FuzzyCMeansPlusPlus | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | covered_acc | 3 | 0.358561 ± 0.0298968 | 0.324986 | 0.382304 |
| FuzzyCMeansPlusPlus | MOM10 | covered_mapped_accuracy | 3 | 0.358561 ± 0.0298968 | 0.324986 | 0.382304 |
| FuzzyCMeansPlusPlus | MOM10 | estimated_k | 3 | 6.66667 ± 1.1547 | 6 | 8 |
| FuzzyCMeansPlusPlus | MOM10 | fit_seconds | 3 | 0.00856786 ± 0.000847916 | 0.00803189 | 0.00954543 |
| FuzzyCMeansPlusPlus | MOM10 | full_mapped_accuracy | 3 | 0.358561 ± 0.0298968 | 0.324986 | 0.382304 |
| FuzzyCMeansPlusPlus | MOM10 | fuzzy_objective | 3 | 5141.34 ± 59.4527 | 5073.62 | 5184.94 |
| FuzzyCMeansPlusPlus | MOM10 | fuzzy_partition_coefficient | 3 | 0.1 ± 1.09511e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | MOM10 | iterations | 3 | 15 ± 1 | 14 | 16 |
| FuzzyCMeansPlusPlus | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | MOM10 | nmi | 3 | 0.386587 ± 0.0376845 | 0.343251 | 0.41166 |
| FuzzyCMeansPlusPlus | MOM10 | partition_entropy | 3 | 2.30259 ± 5.47553e-12 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | MOM10 | prediction_seconds | 3 | 0.0016871 ± 0.000145431 | 0.00157457 | 0.00185131 |
| FuzzyCMeansPlusPlus | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeansPlusPlus | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | MOM5 | acc | 3 | 0.301243 ± 0.0200977 | 0.282137 | 0.322204 |
| FuzzyCMeansPlusPlus | MOM5 | ari | 3 | 0.178676 ± 0.0149565 | 0.161842 | 0.190432 |
| FuzzyCMeansPlusPlus | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | covered_acc | 3 | 0.301243 ± 0.0200977 | 0.282137 | 0.322204 |
| FuzzyCMeansPlusPlus | MOM5 | covered_mapped_accuracy | 3 | 0.301243 ± 0.0200977 | 0.282137 | 0.322204 |
| FuzzyCMeansPlusPlus | MOM5 | estimated_k | 3 | 6.33333 ± 0.57735 | 6 | 7 |
| FuzzyCMeansPlusPlus | MOM5 | fit_seconds | 3 | 0.00853268 ± 0.000978674 | 0.00745935 | 0.00937558 |
| FuzzyCMeansPlusPlus | MOM5 | full_mapped_accuracy | 3 | 0.301243 ± 0.0200977 | 0.282137 | 0.322204 |
| FuzzyCMeansPlusPlus | MOM5 | fuzzy_objective | 3 | 4898.88 ± 60.998 | 4829.03 | 4941.65 |
| FuzzyCMeansPlusPlus | MOM5 | fuzzy_partition_coefficient | 3 | 0.1 ± 4.80644e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | MOM5 | iterations | 3 | 14.6667 ± 0.57735 | 14 | 15 |
| FuzzyCMeansPlusPlus | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | MOM5 | nmi | 3 | 0.336816 ± 0.0118136 | 0.323362 | 0.345493 |
| FuzzyCMeansPlusPlus | MOM5 | partition_entropy | 3 | 2.30259 ± 2.40323e-11 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | MOM5 | prediction_seconds | 3 | 0.00162729 ± 0.000112659 | 0.00149848 | 0.00170744 |
| FuzzyCMeansPlusPlus | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeansPlusPlus | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | NAIVE | acc | 3 | 0.324986 ± 0.039616 | 0.299388 | 0.370618 |
| FuzzyCMeansPlusPlus | NAIVE | ari | 3 | 0.166406 ± 0.0349198 | 0.14462 | 0.206683 |
| FuzzyCMeansPlusPlus | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | covered_acc | 3 | 0.324986 ± 0.039616 | 0.299388 | 0.370618 |
| FuzzyCMeansPlusPlus | NAIVE | covered_mapped_accuracy | 3 | 0.324986 ± 0.039616 | 0.299388 | 0.370618 |
| FuzzyCMeansPlusPlus | NAIVE | estimated_k | 3 | 6.66667 ± 1.52753 | 5 | 8 |
| FuzzyCMeansPlusPlus | NAIVE | fit_seconds | 3 | 0.00785745 ± 0.00035763 | 0.00747258 | 0.00817952 |
| FuzzyCMeansPlusPlus | NAIVE | full_mapped_accuracy | 3 | 0.324986 ± 0.039616 | 0.299388 | 0.370618 |
| FuzzyCMeansPlusPlus | NAIVE | fuzzy_objective | 3 | 4855.32 ± 62.4843 | 4785.79 | 4906.78 |
| FuzzyCMeansPlusPlus | NAIVE | fuzzy_partition_coefficient | 3 | 0.1 ± 6.31131e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | NAIVE | iterations | 3 | 14.6667 ± 0.57735 | 14 | 15 |
| FuzzyCMeansPlusPlus | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | NAIVE | nmi | 3 | 0.334433 ± 0.0520943 | 0.302769 | 0.394558 |
| FuzzyCMeansPlusPlus | NAIVE | partition_entropy | 3 | 2.30259 ± 3.15568e-11 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | NAIVE | prediction_seconds | 3 | 0.00160665 ± 8.36954e-05 | 0.00152837 | 0.00169487 |
| FuzzyCMeansPlusPlus | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| FuzzyCMeansPlusPlus | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | acc | 3 | 0.324986 ± 0.00588926 | 0.318308 | 0.329438 |
| FuzzyCMeansPlusPlus | ORIGINAL | ari | 3 | 0.177526 ± 0.0163295 | 0.161398 | 0.19405 |
| FuzzyCMeansPlusPlus | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | covered_acc | 3 | 0.324986 ± 0.00588926 | 0.318308 | 0.329438 |
| FuzzyCMeansPlusPlus | ORIGINAL | covered_mapped_accuracy | 3 | 0.324986 ± 0.00588926 | 0.318308 | 0.329438 |
| FuzzyCMeansPlusPlus | ORIGINAL | estimated_k | 3 | 6 ± 1.73205 | 4 | 7 |
| FuzzyCMeansPlusPlus | ORIGINAL | fit_seconds | 3 | 0.00868437 ± 0.0016301 | 0.00759383 | 0.0105583 |
| FuzzyCMeansPlusPlus | ORIGINAL | full_mapped_accuracy | 3 | 0.324986 ± 0.00588926 | 0.318308 | 0.329438 |
| FuzzyCMeansPlusPlus | ORIGINAL | fuzzy_objective | 3 | 4773.33 ± 46.188 | 4720 | 4800 |
| FuzzyCMeansPlusPlus | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.1 ± 2.21643e-12 | 0.1 | 0.1 |
| FuzzyCMeansPlusPlus | ORIGINAL | iterations | 3 | 15.3333 ± 0.57735 | 15 | 16 |
| FuzzyCMeansPlusPlus | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | nmi | 3 | 0.343618 ± 0.0117198 | 0.330315 | 0.352421 |
| FuzzyCMeansPlusPlus | ORIGINAL | partition_entropy | 3 | 2.30259 ± 1.10821e-11 | 2.30259 | 2.30259 |
| FuzzyCMeansPlusPlus | ORIGINAL | prediction_seconds | 3 | 0.00161925 ± 8.89666e-05 | 0.00151776 | 0.00168376 |
| FuzzyCMeansPlusPlus | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| FuzzyCMeansPlusPlus | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | LM10 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM10 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeansPlusPlus | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM10 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | LM10 | fit_seconds | 3 | 0.00132408 ± 0.000129401 | 0.00117742 | 0.00142216 |
| FuzzyCMeansPlusPlus | LM10 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM10 | fuzzy_objective | 3 | 788.108 ± 53.2883 | 727.437 | 827.325 |
| FuzzyCMeansPlusPlus | LM10 | fuzzy_partition_coefficient | 3 | 0.454975 ± 0.0126738 | 0.443073 | 0.4683 |
| FuzzyCMeansPlusPlus | LM10 | iterations | 3 | 25 ± 2.64575 | 23 | 28 |
| FuzzyCMeansPlusPlus | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | LM10 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeansPlusPlus | LM10 | partition_entropy | 3 | 0.924522 ± 0.0169117 | 0.90656 | 0.940139 |
| FuzzyCMeansPlusPlus | LM10 | prediction_seconds | 3 | 5.9684e-05 ± 6.88951e-06 | 5.3832e-05 | 6.7277e-05 |
| FuzzyCMeansPlusPlus | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | LM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeansPlusPlus | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | LM5 | fit_seconds | 3 | 0.00116337 ± 0.000127592 | 0.00101609 | 0.00124049 |
| FuzzyCMeansPlusPlus | LM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | LM5 | fuzzy_objective | 3 | 622.889 ± 11.8211 | 609.248 | 630.129 |
| FuzzyCMeansPlusPlus | LM5 | fuzzy_partition_coefficient | 3 | 0.459629 ± 0.00968059 | 0.450863 | 0.470019 |
| FuzzyCMeansPlusPlus | LM5 | iterations | 3 | 22.3333 ± 1.52753 | 21 | 24 |
| FuzzyCMeansPlusPlus | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | LM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeansPlusPlus | LM5 | partition_entropy | 3 | 0.917889 ± 0.0126369 | 0.904137 | 0.928991 |
| FuzzyCMeansPlusPlus | LM5 | prediction_seconds | 3 | 5.78493e-05 ± 2.57285e-06 | 5.6096e-05 | 6.0803e-05 |
| FuzzyCMeansPlusPlus | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | MOM10 | acc | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeansPlusPlus | MOM10 | ari | 3 | 0.77929 ± 0.00155612 | 0.777493 | 0.780189 |
| FuzzyCMeansPlusPlus | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | covered_acc | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeansPlusPlus | MOM10 | covered_mapped_accuracy | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeansPlusPlus | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | MOM10 | fit_seconds | 3 | 0.00136654 ± 0.000241707 | 0.00115498 | 0.00162997 |
| FuzzyCMeansPlusPlus | MOM10 | full_mapped_accuracy | 3 | 0.925926 ± 0 | 0.925926 | 0.925926 |
| FuzzyCMeansPlusPlus | MOM10 | fuzzy_objective | 3 | 809.331 ± 37.2065 | 766.455 | 833.131 |
| FuzzyCMeansPlusPlus | MOM10 | fuzzy_partition_coefficient | 3 | 0.445009 ± 0.0177874 | 0.434647 | 0.465548 |
| FuzzyCMeansPlusPlus | MOM10 | iterations | 3 | 27 ± 2 | 25 | 29 |
| FuzzyCMeansPlusPlus | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | MOM10 | nmi | 3 | 0.784752 ± 0.00383454 | 0.782538 | 0.78918 |
| FuzzyCMeansPlusPlus | MOM10 | partition_entropy | 3 | 0.937093 ± 0.0249574 | 0.908293 | 0.952373 |
| FuzzyCMeansPlusPlus | MOM10 | prediction_seconds | 3 | 5.73227e-05 ± 5.61573e-06 | 5.1918e-05 | 6.3128e-05 |
| FuzzyCMeansPlusPlus | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | MOM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | MOM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| FuzzyCMeansPlusPlus | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | MOM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | MOM5 | fit_seconds | 3 | 0.000985306 ± 0.000375487 | 0.000644485 | 0.00138782 |
| FuzzyCMeansPlusPlus | MOM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| FuzzyCMeansPlusPlus | MOM5 | fuzzy_objective | 3 | 628.971 ± 9.72346 | 618.42 | 637.571 |
| FuzzyCMeansPlusPlus | MOM5 | fuzzy_partition_coefficient | 3 | 0.452521 ± 0.00874412 | 0.447099 | 0.462608 |
| FuzzyCMeansPlusPlus | MOM5 | iterations | 3 | 18 ± 6 | 12 | 24 |
| FuzzyCMeansPlusPlus | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | MOM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| FuzzyCMeansPlusPlus | MOM5 | partition_entropy | 3 | 0.92771 ± 0.0115922 | 0.914329 | 0.93472 |
| FuzzyCMeansPlusPlus | MOM5 | prediction_seconds | 3 | 5.66263e-05 ± 5.22622e-06 | 5.3064e-05 | 6.2626e-05 |
| FuzzyCMeansPlusPlus | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | NAIVE | acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeansPlusPlus | NAIVE | ari | 3 | 0.812342 ± 0.028056 | 0.779946 | 0.828541 |
| FuzzyCMeansPlusPlus | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | covered_acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeansPlusPlus | NAIVE | covered_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeansPlusPlus | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | NAIVE | fit_seconds | 3 | 0.00129629 ± 0.000293565 | 0.00100847 | 0.00159528 |
| FuzzyCMeansPlusPlus | NAIVE | full_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| FuzzyCMeansPlusPlus | NAIVE | fuzzy_objective | 3 | 626.357 ± 9.39084 | 615.585 | 632.82 |
| FuzzyCMeansPlusPlus | NAIVE | fuzzy_partition_coefficient | 3 | 0.456254 ± 0.013784 | 0.441258 | 0.468371 |
| FuzzyCMeansPlusPlus | NAIVE | iterations | 3 | 26.3333 ± 7.57188 | 21 | 35 |
| FuzzyCMeansPlusPlus | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| FuzzyCMeansPlusPlus | NAIVE | nmi | 3 | 0.82245 ± 0.0539306 | 0.760176 | 0.853586 |
| FuzzyCMeansPlusPlus | NAIVE | partition_entropy | 3 | 0.922677 ± 0.0182357 | 0.906443 | 0.942408 |
| FuzzyCMeansPlusPlus | NAIVE | prediction_seconds | 3 | 5.74583e-05 ± 5.2516e-06 | 5.1678e-05 | 6.1936e-05 |
| FuzzyCMeansPlusPlus | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeansPlusPlus | ORIGINAL | ari | 3 | 0.830694 ± 0.0535779 | 0.778225 | 0.885316 |
| FuzzyCMeansPlusPlus | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | covered_acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeansPlusPlus | ORIGINAL | covered_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeansPlusPlus | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| FuzzyCMeansPlusPlus | ORIGINAL | fit_seconds | 3 | 0.00151591 ± 0.000501055 | 0.000944934 | 0.0018823 |
| FuzzyCMeansPlusPlus | ORIGINAL | full_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| FuzzyCMeansPlusPlus | ORIGINAL | fuzzy_objective | 3 | 500.114 ± 2.15105 | 498.698 | 502.589 |
| FuzzyCMeansPlusPlus | ORIGINAL | fuzzy_partition_coefficient | 3 | 0.472589 ± 0.00848093 | 0.463658 | 0.480534 |
| FuzzyCMeansPlusPlus | ORIGINAL | iterations | 3 | 25.3333 ± 10.6927 | 13 | 32 |
| FuzzyCMeansPlusPlus | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| FuzzyCMeansPlusPlus | ORIGINAL | nmi | 3 | 0.848352 ± 0.0220926 | 0.824112 | 0.867357 |
| FuzzyCMeansPlusPlus | ORIGINAL | partition_entropy | 3 | 0.899428 ± 0.0107748 | 0.889168 | 0.910653 |
| FuzzyCMeansPlusPlus | ORIGINAL | prediction_seconds | 3 | 6.00517e-05 ± 4.67321e-06 | 5.4786e-05 | 6.3706e-05 |
| FuzzyCMeansPlusPlus | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| FuzzyCMeansPlusPlus | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- Fuzzy C-means++ uses K-means++ seeding, then the standard fuzzy C-means membership and weighted-centroid updates.
- Three split seeds define data splits and seed the K-means++ center selection deterministically.
- LM5/LM10/MOM5/MOM10/NAIVE variants change only train-fitted feature geometry; they do not replace the fuzzy C-means objective.
- Known dataset class counts are predeclared protocol settings. Test labels are evaluator-only and never passed to the clustering adapter.
- Static clustering has prequential status not_applicable with an explicit reason; full mapped accuracy uses the evaluation-set Hungarian protocol.
- This custom implementation follows the Fuzzy C-means++ seeding idea from Stetco et al. (2015) and Bezdek-style updates; it is not their original software reproduction.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: One K-means++ initialization per split; no multi-start search or cluster-count tuning.
- Limitation: The feature augmentation is generic, not a canonical FCM++ adaptation, and changes Euclidean geometry by design.
- Limitation: L-moments change input geometry; they do not replace the FCM++ initialization or fuzzy objective.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/fuzzy_cmeans_pp_realdata_v1/protocol_runs.json`
- Raw SHA-256: `003c4b93827077f6f0582d26383b97b2a6efb30306b478a5f527f24cc40a75eb`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).

## Fuzzy C-means++ results and initialization audit

The method seeds centers with K-means++ sampling from training observations, converts distances to a fuzzy membership initialization, then uses the standard fuzzy squared-error updates. Each of the six variants uses one deterministic initialization per split. The original paper reports the seeding method and its evaluation; this repository run is a custom implementation, not a software reproduction.

| Dataset | Variant | ARI mean ± SD | Full mapped accuracy | FPC | Entropy | Estimated clusters |
|---|---|---:|---:|---:|---:|---:|
| wine | ORIGINAL | 0.8307 ± 0.0536 | 0.9444 | 0.4726 | 0.8994 | 3.00 |
| wine | LM5 | 0.8315 ± 0.0936 | 0.9444 | 0.4596 | 0.9179 | 3.00 |
| wine | LM10 | 0.8315 ± 0.0936 | 0.9444 | 0.4550 | 0.9245 | 3.00 |
| wine | MOM5 | 0.8315 ± 0.0936 | 0.9444 | 0.4525 | 0.9277 | 3.00 |
| wine | MOM10 | 0.7793 ± 0.0016 | 0.9259 | 0.4450 | 0.9371 | 3.00 |
| wine | NAIVE | 0.8123 ± 0.0281 | 0.9383 | 0.4563 | 0.9227 | 3.00 |
| digits | ORIGINAL | 0.1775 ± 0.0163 | 0.3250 | 0.1000 | 2.3026 | 6.00 |
| digits | LM5 | 0.1667 ± 0.0347 | 0.3252 | 0.1000 | 2.3026 | 6.67 |
| digits | LM10 | 0.1632 ± 0.0159 | 0.2892 | 0.1000 | 2.3026 | 6.00 |
| digits | MOM5 | 0.1787 ± 0.0150 | 0.3012 | 0.1000 | 2.3026 | 6.33 |
| digits | MOM10 | 0.2150 ± 0.0452 | 0.3586 | 0.1000 | 2.3026 | 6.67 |
| digits | NAIVE | 0.1664 ± 0.0349 | 0.3250 | 0.1000 | 2.3026 | 6.67 |

Fuzzy C-means++ did not resolve the Optdigits degeneracy: all 18 variant/split cells have FPC 0.1 and entropy log 10, the values for uniform ten-way memberships. The argmax assignments estimate fewer than ten clusters on average, so ARI and post-hoc mapped accuracy do not demonstrate a valid ten-cluster partition. Fuzzy C-means++ is numerically convergent here but not successful for this dataset and setup.

On Wine, ORIGINAL and LM5/LM10 are close; MOM10 is lower. Relative to the random-initialized FCM reports, the K-means++ seeding did not improve the Optdigits fuzzy partition diagnostics. These outcomes are exploratory (three splits, one seeding per cell) and not evidence for or against general superiority.
