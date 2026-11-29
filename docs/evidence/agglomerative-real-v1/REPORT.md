# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `e16ce5806efdb6c14e82b7659af7e15f928483f4`.
Adapter/statistics source SHA-256: `94d6278c35ac102bd688ff305d07d9324bc72acee4225aa97675ac16f4c395c6`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine observations are sampled without replacement from all bundled UCI Wine rows using a target-independent seed-specific selection. Optdigits uses the official UCI training partition only; each seed selects rows without targets. For both datasets, StandardScaler is fitted on the complete unlabeled clustering sample. Labels are withheld from the Ward learner and used by the evaluator only after clustering.

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Discovery metric summary

Coverage and full mapped accuracy use every row in the transductive clustering sample. Mapping is evaluation-set Hungarian assignment after cluster assignments are fixed; it is an optimistic post-hoc score, not a learner signal. Prequential scoring is not applicable to this static batch method.

| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| digits | AgglomerativeClustering_Ward | LM10 | 1 | 0.652083 | 0.652083 | 0.511561 | 0.696998 | not_applicable | True | True |
| digits | AgglomerativeClustering_Ward | LM5 | 1 | 0.6525 | 0.6525 | 0.511578 | 0.696397 | not_applicable | True | True |
| digits | AgglomerativeClustering_Ward | MOM10 | 1 | 0.64375 | 0.64375 | 0.528533 | 0.687756 | not_applicable | True | True |
| digits | AgglomerativeClustering_Ward | MOM5 | 1 | 0.64625 | 0.64625 | 0.527084 | 0.689521 | not_applicable | True | True |
| digits | AgglomerativeClustering_Ward | NAIVE | 1 | 0.6525 | 0.6525 | 0.511578 | 0.696397 | not_applicable | True | True |
| digits | AgglomerativeClustering_Ward | ORIGINAL | 1 | 0.674583 | 0.674583 | 0.548501 | 0.706592 | not_applicable | True | False |
| wine | AgglomerativeClustering_Ward | LM10 | 1 | 0.763441 | 0.763441 | 0.579074 | 0.655697 | not_applicable | True | True |
| wine | AgglomerativeClustering_Ward | LM5 | 1 | 0.922043 | 0.922043 | 0.777673 | 0.7815 | not_applicable | True | True |
| wine | AgglomerativeClustering_Ward | MOM10 | 1 | 0.696237 | 0.696237 | 0.485881 | 0.564217 | not_applicable | True | True |
| wine | AgglomerativeClustering_Ward | MOM5 | 1 | 0.900538 | 0.900538 | 0.71423 | 0.719888 | not_applicable | True | True |
| wine | AgglomerativeClustering_Ward | NAIVE | 1 | 0.91129 | 0.91129 | 0.744296 | 0.73764 | not_applicable | True | True |
| wine | AgglomerativeClustering_Ward | ORIGINAL | 1 | 0.932796 | 0.932796 | 0.80971 | 0.8209 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| AgglomerativeClustering_Ward | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | LM10 | acc | 3 | 0.652083 ± 0.0309822 | 0.63 | 0.6875 |
| AgglomerativeClustering_Ward | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| AgglomerativeClustering_Ward | LM10 | ari | 3 | 0.511561 ± 0.0372758 | 0.478063 | 0.551717 |
| AgglomerativeClustering_Ward | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | covered_acc | 3 | 0.652083 ± 0.0309822 | 0.63 | 0.6875 |
| AgglomerativeClustering_Ward | LM10 | covered_mapped_accuracy | 3 | 0.652083 ± 0.0309822 | 0.63 | 0.6875 |
| AgglomerativeClustering_Ward | LM10 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | LM10 | feature_delta_l1 | 3 | 0.046302 ± 0.00657393 | 0.0403209 | 0.0533405 |
| AgglomerativeClustering_Ward | LM10 | fit_seconds | 3 | 0.0113652 ± 0.000211339 | 0.0111553 | 0.0115779 |
| AgglomerativeClustering_Ward | LM10 | full_mapped_accuracy | 3 | 0.652083 ± 0.0309822 | 0.63 | 0.6875 |
| AgglomerativeClustering_Ward | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | LM10 | nmi | 3 | 0.696998 ± 0.0217308 | 0.672266 | 0.713033 |
| AgglomerativeClustering_Ward | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | LM5 | acc | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM5 | ari | 3 | 0.511578 ± 0.037271 | 0.478063 | 0.551717 |
| AgglomerativeClustering_Ward | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | covered_acc | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | LM5 | covered_mapped_accuracy | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | LM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | LM5 | feature_delta_l1 | 3 | 0.065548 ± 0.0116524 | 0.0548781 | 0.0779818 |
| AgglomerativeClustering_Ward | LM5 | fit_seconds | 3 | 0.0106979 ± 0.0006399 | 0.00997199 | 0.0111804 |
| AgglomerativeClustering_Ward | LM5 | full_mapped_accuracy | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | LM5 | nmi | 3 | 0.696397 ± 0.0227575 | 0.670462 | 0.713033 |
| AgglomerativeClustering_Ward | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | MOM10 | acc | 3 | 0.64375 ± 0.0458939 | 0.59125 | 0.67625 |
| AgglomerativeClustering_Ward | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| AgglomerativeClustering_Ward | MOM10 | ari | 3 | 0.528533 ± 0.0524267 | 0.468001 | 0.559469 |
| AgglomerativeClustering_Ward | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | covered_acc | 3 | 0.64375 ± 0.0458939 | 0.59125 | 0.67625 |
| AgglomerativeClustering_Ward | MOM10 | covered_mapped_accuracy | 3 | 0.64375 ± 0.0458939 | 0.59125 | 0.67625 |
| AgglomerativeClustering_Ward | MOM10 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM10 | feature_delta_l1 | 3 | 0.446979 ± 0.00283766 | 0.443894 | 0.449477 |
| AgglomerativeClustering_Ward | MOM10 | fit_seconds | 3 | 0.010754 ± 0.000164031 | 0.0106059 | 0.0109303 |
| AgglomerativeClustering_Ward | MOM10 | full_mapped_accuracy | 3 | 0.64375 ± 0.0458939 | 0.59125 | 0.67625 |
| AgglomerativeClustering_Ward | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | MOM10 | nmi | 3 | 0.687756 ± 0.0399223 | 0.644652 | 0.723462 |
| AgglomerativeClustering_Ward | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | MOM5 | acc | 3 | 0.64625 ± 0.0307967 | 0.61375 | 0.675 |
| AgglomerativeClustering_Ward | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM5 | ari | 3 | 0.527084 ± 0.0319412 | 0.497535 | 0.560973 |
| AgglomerativeClustering_Ward | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | covered_acc | 3 | 0.64625 ± 0.0307967 | 0.61375 | 0.675 |
| AgglomerativeClustering_Ward | MOM5 | covered_mapped_accuracy | 3 | 0.64625 ± 0.0307967 | 0.61375 | 0.675 |
| AgglomerativeClustering_Ward | MOM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM5 | feature_delta_l1 | 3 | 0.310093 ± 0.0135775 | 0.297234 | 0.32429 |
| AgglomerativeClustering_Ward | MOM5 | fit_seconds | 3 | 0.0101439 ± 0.000283851 | 0.00991999 | 0.0104631 |
| AgglomerativeClustering_Ward | MOM5 | full_mapped_accuracy | 3 | 0.64625 ± 0.0307967 | 0.61375 | 0.675 |
| AgglomerativeClustering_Ward | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | MOM5 | nmi | 3 | 0.689521 ± 0.0221016 | 0.673628 | 0.71476 |
| AgglomerativeClustering_Ward | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | NAIVE | acc | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | NAIVE | ari | 3 | 0.511578 ± 0.037271 | 0.478063 | 0.551717 |
| AgglomerativeClustering_Ward | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | covered_acc | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | NAIVE | covered_mapped_accuracy | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | NAIVE | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | NAIVE | feature_delta_l1 | 3 | 0.0688934 ± 0.0119011 | 0.0581379 | 0.0816789 |
| AgglomerativeClustering_Ward | NAIVE | fit_seconds | 3 | 0.0101888 ± 0.000490543 | 0.00976974 | 0.0107284 |
| AgglomerativeClustering_Ward | NAIVE | full_mapped_accuracy | 3 | 0.6525 ± 0.030542 | 0.63125 | 0.6875 |
| AgglomerativeClustering_Ward | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | NAIVE | nmi | 3 | 0.696397 ± 0.0227575 | 0.670462 | 0.713033 |
| AgglomerativeClustering_Ward | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | acc | 3 | 0.674583 ± 0.0593761 | 0.615 | 0.73375 |
| AgglomerativeClustering_Ward | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | ari | 3 | 0.548501 ± 0.0557522 | 0.497755 | 0.608181 |
| AgglomerativeClustering_Ward | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | covered_acc | 3 | 0.674583 ± 0.0593761 | 0.615 | 0.73375 |
| AgglomerativeClustering_Ward | ORIGINAL | covered_mapped_accuracy | 3 | 0.674583 ± 0.0593761 | 0.615 | 0.73375 |
| AgglomerativeClustering_Ward | ORIGINAL | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | fit_seconds | 3 | 0.00986198 ± 0.00077537 | 0.00932157 | 0.0107504 |
| AgglomerativeClustering_Ward | ORIGINAL | full_mapped_accuracy | 3 | 0.674583 ± 0.0593761 | 0.615 | 0.73375 |
| AgglomerativeClustering_Ward | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | nmi | 3 | 0.706592 ± 0.0338519 | 0.671967 | 0.739614 |
| AgglomerativeClustering_Ward | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | training_cluster_count | 3 | 10 ± 0 | 10 | 10 |
| AgglomerativeClustering_Ward | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| AgglomerativeClustering_Ward | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | LM10 | acc | 3 | 0.763441 ± 0.156654 | 0.629032 | 0.935484 |
| AgglomerativeClustering_Ward | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| AgglomerativeClustering_Ward | LM10 | ari | 3 | 0.579074 ± 0.199643 | 0.426068 | 0.804906 |
| AgglomerativeClustering_Ward | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | covered_acc | 3 | 0.763441 ± 0.156654 | 0.629032 | 0.935484 |
| AgglomerativeClustering_Ward | LM10 | covered_mapped_accuracy | 3 | 0.763441 ± 0.156654 | 0.629032 | 0.935484 |
| AgglomerativeClustering_Ward | LM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM10 | feature_delta_l1 | 3 | 0.276056 ± 0.0627433 | 0.223526 | 0.345532 |
| AgglomerativeClustering_Ward | LM10 | fit_seconds | 3 | 0.000476265 ± 5.68907e-05 | 0.000410593 | 0.000510485 |
| AgglomerativeClustering_Ward | LM10 | full_mapped_accuracy | 3 | 0.763441 ± 0.156654 | 0.629032 | 0.935484 |
| AgglomerativeClustering_Ward | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | LM10 | nmi | 3 | 0.655697 ± 0.13276 | 0.556137 | 0.806428 |
| AgglomerativeClustering_Ward | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM10 | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | LM5 | acc | 3 | 0.922043 ± 0.0444159 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM5 | ari | 3 | 0.777673 ± 0.112156 | 0.648527 | 0.850602 |
| AgglomerativeClustering_Ward | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | covered_acc | 3 | 0.922043 ± 0.0444159 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | LM5 | covered_mapped_accuracy | 3 | 0.922043 ± 0.0444159 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM5 | feature_delta_l1 | 3 | 0.454069 ± 0.0660884 | 0.400131 | 0.527789 |
| AgglomerativeClustering_Ward | LM5 | fit_seconds | 3 | 0.000474701 ± 4.23603e-05 | 0.00044646 | 0.000523408 |
| AgglomerativeClustering_Ward | LM5 | full_mapped_accuracy | 3 | 0.922043 ± 0.0444159 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | LM5 | nmi | 3 | 0.7815 ± 0.0936192 | 0.674156 | 0.84624 |
| AgglomerativeClustering_Ward | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | LM5 | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | MOM10 | acc | 3 | 0.696237 ± 0.181467 | 0.564516 | 0.903226 |
| AgglomerativeClustering_Ward | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| AgglomerativeClustering_Ward | MOM10 | ari | 3 | 0.485881 ± 0.218325 | 0.298487 | 0.72562 |
| AgglomerativeClustering_Ward | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | covered_acc | 3 | 0.696237 ± 0.181467 | 0.564516 | 0.903226 |
| AgglomerativeClustering_Ward | MOM10 | covered_mapped_accuracy | 3 | 0.696237 ± 0.181467 | 0.564516 | 0.903226 |
| AgglomerativeClustering_Ward | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM10 | feature_delta_l1 | 3 | 0.444794 ± 0.0332738 | 0.421199 | 0.482852 |
| AgglomerativeClustering_Ward | MOM10 | fit_seconds | 3 | 0.000466306 ± 5.42526e-05 | 0.000405736 | 0.000510441 |
| AgglomerativeClustering_Ward | MOM10 | full_mapped_accuracy | 3 | 0.696237 ± 0.181467 | 0.564516 | 0.903226 |
| AgglomerativeClustering_Ward | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | MOM10 | nmi | 3 | 0.564217 ± 0.164418 | 0.406213 | 0.734375 |
| AgglomerativeClustering_Ward | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM10 | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | MOM5 | acc | 3 | 0.900538 ± 0.0335753 | 0.862903 | 0.927419 |
| AgglomerativeClustering_Ward | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM5 | ari | 3 | 0.71423 ± 0.0863316 | 0.6173 | 0.782861 |
| AgglomerativeClustering_Ward | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | covered_acc | 3 | 0.900538 ± 0.0335753 | 0.862903 | 0.927419 |
| AgglomerativeClustering_Ward | MOM5 | covered_mapped_accuracy | 3 | 0.900538 ± 0.0335753 | 0.862903 | 0.927419 |
| AgglomerativeClustering_Ward | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM5 | feature_delta_l1 | 3 | 0.542249 ± 0.051303 | 0.499765 | 0.599244 |
| AgglomerativeClustering_Ward | MOM5 | fit_seconds | 3 | 0.000425855 ± 2.8465e-05 | 0.000397687 | 0.000454608 |
| AgglomerativeClustering_Ward | MOM5 | full_mapped_accuracy | 3 | 0.900538 ± 0.0335753 | 0.862903 | 0.927419 |
| AgglomerativeClustering_Ward | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | MOM5 | nmi | 3 | 0.719888 ± 0.086743 | 0.629817 | 0.802868 |
| AgglomerativeClustering_Ward | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | MOM5 | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | NAIVE | acc | 3 | 0.91129 ± 0.0403226 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | NAIVE | ari | 3 | 0.744296 ± 0.105745 | 0.63912 | 0.850602 |
| AgglomerativeClustering_Ward | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | covered_acc | 3 | 0.91129 ± 0.0403226 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | NAIVE | covered_mapped_accuracy | 3 | 0.91129 ± 0.0403226 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | NAIVE | feature_delta_l1 | 3 | 0.515062 ± 0.0600071 | 0.463717 | 0.581028 |
| AgglomerativeClustering_Ward | NAIVE | fit_seconds | 3 | 0.000455811 ± 2.54925e-05 | 0.000429735 | 0.000480677 |
| AgglomerativeClustering_Ward | NAIVE | full_mapped_accuracy | 3 | 0.91129 ± 0.0403226 | 0.870968 | 0.951613 |
| AgglomerativeClustering_Ward | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| AgglomerativeClustering_Ward | NAIVE | nmi | 3 | 0.73764 ± 0.0994501 | 0.651015 | 0.84624 |
| AgglomerativeClustering_Ward | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | NAIVE | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | acc | 3 | 0.932796 ± 0.0472538 | 0.879032 | 0.967742 |
| AgglomerativeClustering_Ward | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | ari | 3 | 0.80971 ± 0.120473 | 0.67247 | 0.89802 |
| AgglomerativeClustering_Ward | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | covered_acc | 3 | 0.932796 ± 0.0472538 | 0.879032 | 0.967742 |
| AgglomerativeClustering_Ward | ORIGINAL | covered_mapped_accuracy | 3 | 0.932796 ± 0.0472538 | 0.879032 | 0.967742 |
| AgglomerativeClustering_Ward | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | fit_seconds | 3 | 0.00367097 ± 0.00547331 | 0.000470938 | 0.00999084 |
| AgglomerativeClustering_Ward | ORIGINAL | full_mapped_accuracy | 3 | 0.932796 ± 0.0472538 | 0.879032 | 0.967742 |
| AgglomerativeClustering_Ward | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| AgglomerativeClustering_Ward | ORIGINAL | nmi | 3 | 0.8209 ± 0.0944759 | 0.715518 | 0.898018 |
| AgglomerativeClustering_Ward | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| AgglomerativeClustering_Ward | ORIGINAL | training_cluster_count | 3 | 3 ± 0 | 3 | 3 |
| AgglomerativeClustering_Ward | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- Reference is sklearn Ward agglomerative clustering with Euclidean metric and a predeclared cut at the dataset class count; the original feature matrix and target labels are separated between learner and evaluator.
- AgglomerativeClustering has no out-of-sample predict API. This is transductive batch clustering on each complete unlabeled clustering sample; predictions are scored on those same rows after fitting.
- Wine samples are selected by a seeded random row permutation without targets; Optdigits uses a seeded target-independent subset of the official training partition.
- Static batch evaluation has prequential status not_applicable. Coverage, full/covered mapped accuracy, ARI/NMI, activation, configuration comparability, and fit time are reported.
- LM5/LM10/MOM5/MOM10/NAIVE alter only the declared input geometry; Ward linkage and Euclidean variance-minimization remain unchanged.
- Limitation: Only Wine and Optdigits with three seeded samples; exploratory, not confirmatory.
- Limitation: The number of clusters is supplied from the dataset protocol, so unknown-K discovery is not tested.
- Limitation: Hungarian mapped accuracy is post-hoc on the same unlabeled batch used for clustering and is optimistic; ARI/NMI are also in-sample clustering metrics.
- Limitation: The generic moment feature map is an augmentation, not a canonical Ward-core replacement.
- Limitation: No large-scale memory/time comparison, alternative linkage criterion, or hierarchical stability analysis is included.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/agglomerative_realdata_v1/protocol_runs.json`
- Raw SHA-256: `11c63e8796d9dce4dd1bcdbda395390b7cba47d2dfdf34f1f7c62f1bc11c0877`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `7d30422f94363af53d498c6b26e409ce6ca95f3ae10344636fa9f4b5194a9c2c`).
