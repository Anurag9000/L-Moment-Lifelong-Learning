# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `f391b919f3b224c76925d7a19c633dd6c795bfa5`.
Adapter/statistics source SHA-256: `66eb3ee578831794d9128ab67fae69592eac61b88307b519540a470642fd6d29`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

## Degeneracy audit — negative result

All **36/36** training fits produced exactly one cluster. Held-out ARI and NMI were both **0 in 36/36 cells**, even though held-out coverage averaged 0.916 overall. The q90 fifth-neighbor epsilon rule therefore failed by connecting nearly every training point into one component. The nonzero coverage and full-mapped scores do not rescue the clustering result; the best response is to preserve this failed calibration and test a separately named, label-free selection rule.

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Discovery metric summary

Coverage and full mapped accuracy use every held-out example. Mapping is evaluation-set Hungarian assignment after predictions are fixed; it is an optimistic post-hoc clustering score, not a learner signal or causal stream map. Prequential scoring is explicitly not applicable to these static batch methods.

| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| digits | DBSCAN | LM10 | 0.921536 | 0.099425 | 0.107905 | 0 | 0 | not_applicable | True | True |
| digits | DBSCAN | LM5 | 0.921536 | 0.099425 | 0.107905 | 0 | 0 | not_applicable | True | True |
| digits | DBSCAN | MOM10 | 0.92135 | 0.099425 | 0.107932 | 0 | 0 | not_applicable | True | True |
| digits | DBSCAN | MOM5 | 0.919124 | 0.099425 | 0.10819 | 0 | 0 | not_applicable | True | True |
| digits | DBSCAN | NAIVE | 0.919866 | 0.099425 | 0.108103 | 0 | 0 | not_applicable | True | True |
| digits | DBSCAN | ORIGINAL | 0.921536 | 0.099425 | 0.107905 | 0 | 0 | not_applicable | True | False |
| wine | DBSCAN | LM10 | 0.907407 | 0.32716 | 0.360703 | 0 | 0 | not_applicable | True | True |
| wine | DBSCAN | LM5 | 0.907407 | 0.32716 | 0.360703 | 0 | 0 | not_applicable | True | True |
| wine | DBSCAN | MOM10 | 0.901235 | 0.32716 | 0.363284 | 0 | 0 | not_applicable | True | True |
| wine | DBSCAN | MOM5 | 0.907407 | 0.32716 | 0.360703 | 0 | 0 | not_applicable | True | True |
| wine | DBSCAN | NAIVE | 0.907407 | 0.32716 | 0.360703 | 0 | 0 | not_applicable | True | True |
| wine | DBSCAN | ORIGINAL | 0.932099 | 0.339506 | 0.364244 | 0 | 0 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| DBSCAN | LM10 | abstentions | 3 | 141 ± 28.8271 | 110 | 167 |
| DBSCAN | LM10 | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | LM10 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | coverage | 3 | 0.921536 ± 0.0160418 | 0.907067 | 0.938787 |
| DBSCAN | LM10 | covered_acc | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | LM10 | covered_mapped_accuracy | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | LM10 | epsilon | 3 | 6.47633 ± 0.181628 | 6.32661 | 6.67838 |
| DBSCAN | LM10 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | feature_delta_l1 | 3 | 0.046302 ± 0.00657393 | 0.0403209 | 0.0533405 |
| DBSCAN | LM10 | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM10 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | LM10 | training_noise_count | 3 | 48.6667 ± 2.08167 | 47 | 51 |
| DBSCAN | LM10 | training_noise_fraction | 3 | 0.0608333 ± 0.00260208 | 0.05875 | 0.06375 |
| DBSCAN | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | LM5 | abstentions | 3 | 141 ± 28.8271 | 110 | 167 |
| DBSCAN | LM5 | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | coverage | 3 | 0.921536 ± 0.0160418 | 0.907067 | 0.938787 |
| DBSCAN | LM5 | covered_acc | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | LM5 | covered_mapped_accuracy | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | LM5 | epsilon | 3 | 6.47633 ± 0.181628 | 6.32661 | 6.67838 |
| DBSCAN | LM5 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | feature_delta_l1 | 3 | 0.065548 ± 0.0116524 | 0.0548781 | 0.0779818 |
| DBSCAN | LM5 | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM5 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | LM5 | training_noise_count | 3 | 48.6667 ± 2.08167 | 47 | 51 |
| DBSCAN | LM5 | training_noise_fraction | 3 | 0.0608333 ± 0.00260208 | 0.05875 | 0.06375 |
| DBSCAN | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | MOM10 | abstentions | 3 | 141.333 ± 33.1713 | 105 | 170 |
| DBSCAN | MOM10 | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | MOM10 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | coverage | 3 | 0.92135 ± 0.0184593 | 0.905398 | 0.941569 |
| DBSCAN | MOM10 | covered_acc | 3 | 0.107932 ± 0.00151191 | 0.106383 | 0.109404 |
| DBSCAN | MOM10 | covered_mapped_accuracy | 3 | 0.107932 ± 0.00151191 | 0.106383 | 0.109404 |
| DBSCAN | MOM10 | epsilon | 3 | 6.70833 ± 0.215385 | 6.52467 | 6.94539 |
| DBSCAN | MOM10 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | feature_delta_l1 | 3 | 0.446979 ± 0.00283766 | 0.443894 | 0.449477 |
| DBSCAN | MOM10 | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM10 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | MOM10 | training_noise_count | 3 | 49.3333 ± 4.04145 | 45 | 53 |
| DBSCAN | MOM10 | training_noise_fraction | 3 | 0.0616667 ± 0.00505181 | 0.05625 | 0.06625 |
| DBSCAN | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | MOM5 | abstentions | 3 | 145.333 ± 30.2379 | 112 | 171 |
| DBSCAN | MOM5 | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | coverage | 3 | 0.919124 ± 0.0168269 | 0.904841 | 0.937674 |
| DBSCAN | MOM5 | covered_acc | 3 | 0.10819 ± 0.00132504 | 0.106825 | 0.109471 |
| DBSCAN | MOM5 | covered_mapped_accuracy | 3 | 0.10819 ± 0.00132504 | 0.106825 | 0.109471 |
| DBSCAN | MOM5 | epsilon | 3 | 6.52138 ± 0.203252 | 6.34838 | 6.74523 |
| DBSCAN | MOM5 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | feature_delta_l1 | 3 | 0.310093 ± 0.0135775 | 0.297234 | 0.32429 |
| DBSCAN | MOM5 | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM5 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | MOM5 | training_noise_count | 3 | 49.3333 ± 2.08167 | 47 | 51 |
| DBSCAN | MOM5 | training_noise_fraction | 3 | 0.0616667 ± 0.00260208 | 0.05875 | 0.06375 |
| DBSCAN | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | NAIVE | abstentions | 3 | 144 ± 31.0966 | 110 | 171 |
| DBSCAN | NAIVE | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | coverage | 3 | 0.919866 ± 0.0173047 | 0.904841 | 0.938787 |
| DBSCAN | NAIVE | covered_acc | 3 | 0.108103 ± 0.00138679 | 0.106698 | 0.109471 |
| DBSCAN | NAIVE | covered_mapped_accuracy | 3 | 0.108103 ± 0.00138679 | 0.106698 | 0.109471 |
| DBSCAN | NAIVE | epsilon | 3 | 6.47642 ± 0.181539 | 6.32684 | 6.6784 |
| DBSCAN | NAIVE | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | feature_delta_l1 | 3 | 0.0688934 ± 0.0119011 | 0.0581379 | 0.0816789 |
| DBSCAN | NAIVE | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | NAIVE | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | NAIVE | training_noise_count | 3 | 48.6667 ± 2.08167 | 47 | 51 |
| DBSCAN | NAIVE | training_noise_fraction | 3 | 0.0608333 ± 0.00260208 | 0.05875 | 0.06375 |
| DBSCAN | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | ORIGINAL | abstentions | 3 | 141 ± 28.8271 | 110 | 167 |
| DBSCAN | ORIGINAL | acc | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | coverage | 3 | 0.921536 ± 0.0160418 | 0.907067 | 0.938787 |
| DBSCAN | ORIGINAL | covered_acc | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | ORIGINAL | covered_mapped_accuracy | 3 | 0.107905 ± 0.00125458 | 0.106698 | 0.109202 |
| DBSCAN | ORIGINAL | epsilon | 3 | 6.47627 ± 0.181665 | 6.32647 | 6.67834 |
| DBSCAN | ORIGINAL | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | full_mapped_accuracy | 3 | 0.099425 ± 0.000642571 | 0.099054 | 0.100167 |
| DBSCAN | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | training_core_count | 3 | 720 ± 0 | 720 | 720 |
| DBSCAN | ORIGINAL | training_noise_count | 3 | 48.6667 ± 2.08167 | 47 | 51 |
| DBSCAN | ORIGINAL | training_noise_fraction | 3 | 0.0608333 ± 0.00260208 | 0.05875 | 0.06375 |
| DBSCAN | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| DBSCAN | LM10 | abstentions | 3 | 5 ± 1.73205 | 3 | 6 |
| DBSCAN | LM10 | acc | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | LM10 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | coverage | 3 | 0.907407 ± 0.032075 | 0.888889 | 0.944444 |
| DBSCAN | LM10 | covered_acc | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | LM10 | covered_mapped_accuracy | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | LM10 | epsilon | 3 | 3.50846 ± 0.282367 | 3.29446 | 3.82849 |
| DBSCAN | LM10 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | feature_delta_l1 | 3 | 0.300039 ± 0.0733782 | 0.22077 | 0.365591 |
| DBSCAN | LM10 | full_mapped_accuracy | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM10 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | LM10 | training_noise_count | 3 | 7 ± 1.73205 | 6 | 9 |
| DBSCAN | LM10 | training_noise_fraction | 3 | 0.0564516 ± 0.0139682 | 0.0483871 | 0.0725806 |
| DBSCAN | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | abstentions | 3 | 5 ± 1.73205 | 3 | 6 |
| DBSCAN | LM5 | acc | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | coverage | 3 | 0.907407 ± 0.032075 | 0.888889 | 0.944444 |
| DBSCAN | LM5 | covered_acc | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | LM5 | covered_mapped_accuracy | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | LM5 | epsilon | 3 | 3.40251 ± 0.148824 | 3.29396 | 3.57216 |
| DBSCAN | LM5 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | feature_delta_l1 | 3 | 0.473799 ± 0.0730577 | 0.394667 | 0.538683 |
| DBSCAN | LM5 | full_mapped_accuracy | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM5 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | LM5 | training_noise_count | 3 | 7 ± 1.73205 | 6 | 9 |
| DBSCAN | LM5 | training_noise_fraction | 3 | 0.0564516 ± 0.0139682 | 0.0483871 | 0.0725806 |
| DBSCAN | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM10 | abstentions | 3 | 5.33333 ± 2.51661 | 3 | 8 |
| DBSCAN | MOM10 | acc | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | MOM10 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | coverage | 3 | 0.901235 ± 0.0466039 | 0.851852 | 0.944444 |
| DBSCAN | MOM10 | covered_acc | 3 | 0.363284 ± 0.00902594 | 0.352941 | 0.369565 |
| DBSCAN | MOM10 | covered_mapped_accuracy | 3 | 0.363284 ± 0.00902594 | 0.352941 | 0.369565 |
| DBSCAN | MOM10 | epsilon | 3 | 4.03957 ± 0.210397 | 3.8421 | 4.26086 |
| DBSCAN | MOM10 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | feature_delta_l1 | 3 | 0.463774 ± 0.0336818 | 0.427783 | 0.494535 |
| DBSCAN | MOM10 | full_mapped_accuracy | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM10 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | MOM10 | training_noise_count | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| DBSCAN | MOM10 | training_noise_fraction | 3 | 0.0698925 ± 0.0093121 | 0.0645161 | 0.0806452 |
| DBSCAN | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | abstentions | 3 | 5 ± 1.73205 | 3 | 6 |
| DBSCAN | MOM5 | acc | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | coverage | 3 | 0.907407 ± 0.032075 | 0.888889 | 0.944444 |
| DBSCAN | MOM5 | covered_acc | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | MOM5 | covered_mapped_accuracy | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | MOM5 | epsilon | 3 | 3.50921 ± 0.221936 | 3.35703 | 3.76386 |
| DBSCAN | MOM5 | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | feature_delta_l1 | 3 | 0.552059 ± 0.0486056 | 0.509374 | 0.604961 |
| DBSCAN | MOM5 | full_mapped_accuracy | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM5 | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | MOM5 | training_noise_count | 3 | 6.66667 ± 1.1547 | 6 | 8 |
| DBSCAN | MOM5 | training_noise_fraction | 3 | 0.0537634 ± 0.0093121 | 0.0483871 | 0.0645161 |
| DBSCAN | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | abstentions | 3 | 5 ± 1.73205 | 3 | 6 |
| DBSCAN | NAIVE | acc | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | coverage | 3 | 0.907407 ± 0.032075 | 0.888889 | 0.944444 |
| DBSCAN | NAIVE | covered_acc | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | NAIVE | covered_mapped_accuracy | 3 | 0.360703 ± 0.0123971 | 0.352941 | 0.375 |
| DBSCAN | NAIVE | epsilon | 3 | 3.448 ± 0.192472 | 3.33649 | 3.67024 |
| DBSCAN | NAIVE | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | feature_delta_l1 | 3 | 0.533795 ± 0.0648847 | 0.469862 | 0.599592 |
| DBSCAN | NAIVE | full_mapped_accuracy | 3 | 0.32716 ± 0.0106917 | 0.314815 | 0.333333 |
| DBSCAN | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | NAIVE | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | NAIVE | training_noise_count | 3 | 7 ± 0 | 7 | 7 |
| DBSCAN | NAIVE | training_noise_fraction | 3 | 0.0564516 ± 0 | 0.0564516 | 0.0564516 |
| DBSCAN | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | ORIGINAL | abstentions | 3 | 3.66667 ± 1.52753 | 2 | 5 |
| DBSCAN | ORIGINAL | acc | 3 | 0.339506 ± 0.0106917 | 0.333333 | 0.351852 |
| DBSCAN | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | ari | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | coverage | 3 | 0.932099 ± 0.0282875 | 0.907407 | 0.962963 |
| DBSCAN | ORIGINAL | covered_acc | 3 | 0.364244 ± 0.003804 | 0.36 | 0.367347 |
| DBSCAN | ORIGINAL | covered_mapped_accuracy | 3 | 0.364244 ± 0.003804 | 0.36 | 0.367347 |
| DBSCAN | ORIGINAL | epsilon | 3 | 3.2455 ± 0.0567114 | 3.19596 | 3.30735 |
| DBSCAN | ORIGINAL | estimated_k | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | full_mapped_accuracy | 3 | 0.339506 ± 0.0106917 | 0.333333 | 0.351852 |
| DBSCAN | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | nmi | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | training_cluster_count | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | training_core_count | 3 | 111 ± 0 | 111 | 111 |
| DBSCAN | ORIGINAL | training_noise_count | 3 | 5 ± 1 | 4 | 6 |
| DBSCAN | ORIGINAL | training_noise_fraction | 3 | 0.0403226 ± 0.00806452 | 0.0322581 | 0.0483871 |
| DBSCAN | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- The fitted training estimator is sklearn DBSCAN; epsilon is calibrated by the same predeclared, label-free 90th-percentile fifth-neighbor rule for every feature variant.
- sklearn DBSCAN has no predict method. The held-out nearest-core assignment is an explicit wrapper: assign to the nearest fitted core point within epsilon, else emit abstention -1.
- Held-out labels are evaluator-only. Coverage and full mapped accuracy include every held-out row; covered ARI/NMI are also reported.
- Static batch evaluation has prequential status not_applicable; no causal streaming claim is made.
- LM5/LM10/MOM5/MOM10/NAIVE change train-fitted feature geometry and the same label-free epsilon rule is reapplied; this is an augmentation study, not a replacement of DBSCAN's density-connectivity definition.
- Limitation: Only Wine and Optdigits are included, with three split seeds and no hyperparameter search or confirmatory inference.
- Limitation: The nearest-core prediction extension is not part of sklearn DBSCAN and can differ from alternative inductive extensions.
- Limitation: The single epsilon quantile rule is not independently tuned and may be inappropriate for data with varying density.
- Limitation: The generic moment feature map is not a canonical DBSCAN adaptation; any differences are conditional on this declared mapping and calibration rule.
- Limitation: No large-scale, variable-density, or non-Euclidean density clustering benchmarks are included.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/dbscan_realdata_v1/protocol_runs.json`
- Raw SHA-256: `97fb67348c0cd67e718421a0f3a0df1ac7149a67377399b45db960ffa2f8e74d`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).
