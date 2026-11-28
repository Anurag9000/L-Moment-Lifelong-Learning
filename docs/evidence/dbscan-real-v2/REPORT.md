# Cross-family protocol v2 — exploratory pilot

Executed on Kakarot from source commit `e718ca73832f15b900b80da5b846a2be0e34b087`.
Adapter/statistics source SHA-256: `9098155373bf76aa4625d78de05c742e6f12e6fcfcee667af02b1d904a37e3ed`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 2 datasets, 1 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes partitions without reshuffling; those partitions were collected from disjoint groups of contributors. Each seed uses 800 rows sampled without replacement from the official training partition using indices independent of target values, while retaining the complete official test partition. Features are standardized using only the training partition. Target arrays are not passed to estimator adapters; target use follows the experiment-specific notes below.

## Post-run quality audit and interpretation

The v1 q90 calibration had one cluster and zero held-out ARI/NMI in all 36 cells. This v2 training-only selection produced at least two training clusters in **36/36 cells**, with no selection fallback. Selection used training features only; held-out labels were not available to the epsilon selector.

Results remain mixed and strongly dataset-dependent. On Optdigits, LM5 exactly matches ORIGINAL across the three recorded seeds; LM10 has higher mean ARI (0.633 vs 0.576) but lower mean coverage (0.488 vs 0.557) and full mapped accuracy (0.237 vs 0.262). On Wine, ORIGINAL has higher mean ARI/NMI than LM5 and LM10; their coverage/full-mapped-accuracy tradeoffs do not establish a general advantage. Across only three splits, the selection metric is not semantic validation. No superiority or confirmatory claim follows. See the seed-level `summary.csv` and paired deltas in the manifest.

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Discovery metric summary

Coverage and full mapped accuracy use every held-out example. Mapping is evaluation-set Hungarian assignment after predictions are fixed; it is an optimistic post-hoc clustering score, not a learner signal or causal stream map. Prequential scoring is explicitly not applicable to these static batch methods.

| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| digits | DBSCAN | LM10 | 0.55704 | 0.261733 | 0.618645 | 0.575633 | 0.61817 | not_applicable | True | True |
| digits | DBSCAN | LM5 | 0.55704 | 0.261733 | 0.618645 | 0.575633 | 0.61817 | not_applicable | True | True |
| digits | DBSCAN | MOM10 | 0.48785 | 0.237433 | 0.661301 | 0.632711 | 0.635992 | not_applicable | True | True |
| digits | DBSCAN | MOM5 | 0.636617 | 0.180115 | 0.423302 | 0.329478 | 0.399886 | not_applicable | True | True |
| digits | DBSCAN | NAIVE | 0.55704 | 0.261733 | 0.618645 | 0.575633 | 0.61817 | not_applicable | True | True |
| digits | DBSCAN | ORIGINAL | 0.55704 | 0.261733 | 0.618645 | 0.575633 | 0.61817 | not_applicable | True | False |
| wine | DBSCAN | LM10 | 0.691358 | 0.617284 | 0.887637 | 0.760633 | 0.826502 | not_applicable | True | True |
| wine | DBSCAN | LM5 | 0.660494 | 0.592593 | 0.898649 | 0.794825 | 0.859128 | not_applicable | True | True |
| wine | DBSCAN | MOM10 | 0.654321 | 0.512346 | 0.799071 | 0.680839 | 0.808945 | not_applicable | True | True |
| wine | DBSCAN | MOM5 | 0.691358 | 0.561728 | 0.811891 | 0.670555 | 0.785995 | not_applicable | True | True |
| wine | DBSCAN | NAIVE | 0.697531 | 0.567901 | 0.816917 | 0.717236 | 0.782943 | not_applicable | True | True |
| wine | DBSCAN | ORIGINAL | 0.623457 | 0.567901 | 0.916667 | 0.846437 | 0.905747 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| DBSCAN | LM10 | abstentions | 3 | 796 ± 533.722 | 223 | 1279 |
| DBSCAN | LM10 | acc | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | LM10 | ari | 3 | 0.575633 ± 0.504995 | 0.000345456 | 0.945759 |
| DBSCAN | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | coverage | 3 | 0.55704 ± 0.297007 | 0.288258 | 0.875904 |
| DBSCAN | LM10 | covered_acc | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | LM10 | covered_mapped_accuracy | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | LM10 | epsilon | 3 | 4.84696 ± 0.890462 | 4.10999 | 5.8364 |
| DBSCAN | LM10 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | LM10 | estimated_k | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM10 | feature_delta_l1 | 3 | 0.046302 ± 0.00657393 | 0.0403209 | 0.0533405 |
| DBSCAN | LM10 | full_mapped_accuracy | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM10 | nmi | 3 | 0.61817 ± 0.516528 | 0.0226156 | 0.943995 |
| DBSCAN | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | selected_epsilon_quantile | 3 | 0.466667 ± 0.305505 | 0.2 | 0.8 |
| DBSCAN | LM10 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | selection_score | 3 | 0.112179 ± 0.0103667 | 0.100293 | 0.119349 |
| DBSCAN | LM10 | selection_training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM10 | selection_training_coverage | 3 | 0.625 ± 0.263181 | 0.365 | 0.89125 |
| DBSCAN | LM10 | selection_training_silhouette | 3 | 0.199204 ± 0.0709922 | 0.133912 | 0.274776 |
| DBSCAN | LM10 | training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM10 | training_core_count | 3 | 373.333 ± 244.404 | 160 | 640 |
| DBSCAN | LM10 | training_noise_count | 3 | 300 ± 210.545 | 87 | 508 |
| DBSCAN | LM10 | training_noise_fraction | 3 | 0.375 ± 0.263181 | 0.10875 | 0.635 |
| DBSCAN | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | LM5 | abstentions | 3 | 796 ± 533.722 | 223 | 1279 |
| DBSCAN | LM5 | acc | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | ari | 3 | 0.575633 ± 0.504995 | 0.000345456 | 0.945759 |
| DBSCAN | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | coverage | 3 | 0.55704 ± 0.297007 | 0.288258 | 0.875904 |
| DBSCAN | LM5 | covered_acc | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | LM5 | covered_mapped_accuracy | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | LM5 | epsilon | 3 | 4.84696 ± 0.890462 | 4.10999 | 5.8364 |
| DBSCAN | LM5 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | LM5 | estimated_k | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM5 | feature_delta_l1 | 3 | 0.065548 ± 0.0116524 | 0.0548781 | 0.0779818 |
| DBSCAN | LM5 | full_mapped_accuracy | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM5 | nmi | 3 | 0.61817 ± 0.516528 | 0.0226156 | 0.943995 |
| DBSCAN | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | selected_epsilon_quantile | 3 | 0.466667 ± 0.305505 | 0.2 | 0.8 |
| DBSCAN | LM5 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | selection_score | 3 | 0.112179 ± 0.0103667 | 0.100293 | 0.119349 |
| DBSCAN | LM5 | selection_training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM5 | selection_training_coverage | 3 | 0.625 ± 0.263181 | 0.365 | 0.89125 |
| DBSCAN | LM5 | selection_training_silhouette | 3 | 0.199204 ± 0.0709922 | 0.133912 | 0.274776 |
| DBSCAN | LM5 | training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | LM5 | training_core_count | 3 | 373.333 ± 244.404 | 160 | 640 |
| DBSCAN | LM5 | training_noise_count | 3 | 300 ± 210.545 | 87 | 508 |
| DBSCAN | LM5 | training_noise_fraction | 3 | 0.375 ± 0.263181 | 0.10875 | 0.635 |
| DBSCAN | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | MOM10 | abstentions | 3 | 920.333 ± 504.514 | 346 | 1292 |
| DBSCAN | MOM10 | acc | 3 | 0.237433 ± 0.123098 | 0.104062 | 0.346689 |
| DBSCAN | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | MOM10 | ari | 3 | 0.632711 ± 0.548142 | -0.000100517 | 0.960159 |
| DBSCAN | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | coverage | 3 | 0.48785 ± 0.280753 | 0.281024 | 0.807457 |
| DBSCAN | MOM10 | covered_acc | 3 | 0.661301 ± 0.461104 | 0.128877 | 0.930693 |
| DBSCAN | MOM10 | covered_mapped_accuracy | 3 | 0.661301 ± 0.461104 | 0.128877 | 0.930693 |
| DBSCAN | MOM10 | epsilon | 3 | 4.7854 ± 0.735452 | 4.26184 | 5.62623 |
| DBSCAN | MOM10 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | MOM10 | estimated_k | 3 | 11.3333 ± 8.14453 | 2 | 17 |
| DBSCAN | MOM10 | feature_delta_l1 | 3 | 0.446979 ± 0.00283766 | 0.443894 | 0.449477 |
| DBSCAN | MOM10 | full_mapped_accuracy | 3 | 0.237433 ± 0.123098 | 0.104062 | 0.346689 |
| DBSCAN | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM10 | nmi | 3 | 0.635992 ± 0.538264 | 0.0144599 | 0.94797 |
| DBSCAN | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | selected_epsilon_quantile | 3 | 0.4 ± 0.264575 | 0.2 | 0.7 |
| DBSCAN | MOM10 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | selection_score | 3 | 0.135918 ± 0.0643262 | 0.0874778 | 0.208903 |
| DBSCAN | MOM10 | selection_training_cluster_count | 3 | 12 ± 8.7178 | 2 | 18 |
| DBSCAN | MOM10 | selection_training_coverage | 3 | 0.563333 ± 0.240395 | 0.37 | 0.8325 |
| DBSCAN | MOM10 | selection_training_silhouette | 3 | 0.238607 ± 0.0113956 | 0.228458 | 0.250935 |
| DBSCAN | MOM10 | training_cluster_count | 3 | 12 ± 8.7178 | 2 | 18 |
| DBSCAN | MOM10 | training_core_count | 3 | 320 ± 211.66 | 160 | 560 |
| DBSCAN | MOM10 | training_noise_count | 3 | 349.333 ± 192.316 | 134 | 504 |
| DBSCAN | MOM10 | training_noise_fraction | 3 | 0.436667 ± 0.240395 | 0.1675 | 0.63 |
| DBSCAN | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | MOM5 | abstentions | 3 | 653 ± 555.825 | 228 | 1282 |
| DBSCAN | MOM5 | acc | 3 | 0.180115 ± 0.0786697 | 0.108514 | 0.264329 |
| DBSCAN | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | ari | 3 | 0.329478 ± 0.531731 | 0.000330057 | 0.942923 |
| DBSCAN | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | coverage | 3 | 0.636617 ± 0.309307 | 0.286589 | 0.873122 |
| DBSCAN | MOM5 | covered_acc | 3 | 0.423302 ± 0.434997 | 0.124283 | 0.92233 |
| DBSCAN | MOM5 | covered_mapped_accuracy | 3 | 0.423302 ± 0.434997 | 0.124283 | 0.92233 |
| DBSCAN | MOM5 | epsilon | 3 | 5.10003 ± 0.894595 | 4.11522 | 5.86246 |
| DBSCAN | MOM5 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | MOM5 | estimated_k | 3 | 6.66667 ± 7.23418 | 2 | 15 |
| DBSCAN | MOM5 | feature_delta_l1 | 3 | 0.310093 ± 0.0135775 | 0.297234 | 0.32429 |
| DBSCAN | MOM5 | full_mapped_accuracy | 3 | 0.180115 ± 0.0786697 | 0.108514 | 0.264329 |
| DBSCAN | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM5 | nmi | 3 | 0.399886 ± 0.483543 | 0.022654 | 0.944994 |
| DBSCAN | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | selected_epsilon_quantile | 3 | 0.566667 ± 0.321455 | 0.2 | 0.8 |
| DBSCAN | MOM5 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | selection_score | 3 | 0.114596 ± 0.011434 | 0.102353 | 0.124998 |
| DBSCAN | MOM5 | selection_training_cluster_count | 3 | 6.66667 ± 7.23418 | 2 | 15 |
| DBSCAN | MOM5 | selection_training_coverage | 3 | 0.694167 ± 0.2907 | 0.36 | 0.88875 |
| DBSCAN | MOM5 | selection_training_silhouette | 3 | 0.188205 ± 0.0832351 | 0.139655 | 0.284315 |
| DBSCAN | MOM5 | training_cluster_count | 3 | 6.66667 ± 7.23418 | 2 | 15 |
| DBSCAN | MOM5 | training_core_count | 3 | 453.333 ± 257.164 | 160 | 640 |
| DBSCAN | MOM5 | training_noise_count | 3 | 244.667 ± 232.56 | 89 | 512 |
| DBSCAN | MOM5 | training_noise_fraction | 3 | 0.305833 ± 0.2907 | 0.11125 | 0.64 |
| DBSCAN | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | NAIVE | abstentions | 3 | 796 ± 533.722 | 223 | 1279 |
| DBSCAN | NAIVE | acc | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | ari | 3 | 0.575633 ± 0.504995 | 0.000345456 | 0.945759 |
| DBSCAN | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | coverage | 3 | 0.55704 ± 0.297007 | 0.288258 | 0.875904 |
| DBSCAN | NAIVE | covered_acc | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | NAIVE | covered_mapped_accuracy | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | NAIVE | epsilon | 3 | 4.84696 ± 0.890462 | 4.11 | 5.8364 |
| DBSCAN | NAIVE | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | NAIVE | estimated_k | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | NAIVE | feature_delta_l1 | 3 | 0.0688934 ± 0.0119011 | 0.0581379 | 0.0816789 |
| DBSCAN | NAIVE | full_mapped_accuracy | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | NAIVE | nmi | 3 | 0.61817 ± 0.516528 | 0.0226156 | 0.943995 |
| DBSCAN | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | selected_epsilon_quantile | 3 | 0.466667 ± 0.305505 | 0.2 | 0.8 |
| DBSCAN | NAIVE | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | selection_score | 3 | 0.112179 ± 0.0103655 | 0.100294 | 0.119347 |
| DBSCAN | NAIVE | selection_training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | NAIVE | selection_training_coverage | 3 | 0.625 ± 0.263181 | 0.365 | 0.89125 |
| DBSCAN | NAIVE | selection_training_silhouette | 3 | 0.199204 ± 0.0709946 | 0.13391 | 0.274778 |
| DBSCAN | NAIVE | training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | NAIVE | training_core_count | 3 | 373.333 ± 244.404 | 160 | 640 |
| DBSCAN | NAIVE | training_noise_count | 3 | 300 ± 210.545 | 87 | 508 |
| DBSCAN | NAIVE | training_noise_fraction | 3 | 0.375 ± 0.263181 | 0.10875 | 0.635 |
| DBSCAN | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| DBSCAN | ORIGINAL | abstentions | 3 | 796 ± 533.722 | 223 | 1279 |
| DBSCAN | ORIGINAL | acc | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | ari | 3 | 0.575633 ± 0.504995 | 0.000345456 | 0.945759 |
| DBSCAN | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | coverage | 3 | 0.55704 ± 0.297007 | 0.288258 | 0.875904 |
| DBSCAN | ORIGINAL | covered_acc | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | ORIGINAL | covered_mapped_accuracy | 3 | 0.618645 ± 0.431965 | 0.123888 | 0.920849 |
| DBSCAN | ORIGINAL | epsilon | 3 | 4.84696 ± 0.890462 | 4.10999 | 5.8364 |
| DBSCAN | ORIGINAL | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | ORIGINAL | estimated_k | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | full_mapped_accuracy | 3 | 0.261733 ± 0.151397 | 0.108514 | 0.411241 |
| DBSCAN | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | nmi | 3 | 0.61817 ± 0.516528 | 0.0226156 | 0.943995 |
| DBSCAN | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | selected_epsilon_quantile | 3 | 0.466667 ± 0.305505 | 0.2 | 0.8 |
| DBSCAN | ORIGINAL | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | selection_score | 3 | 0.112173 ± 0.0103603 | 0.100293 | 0.119331 |
| DBSCAN | ORIGINAL | selection_training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | ORIGINAL | selection_training_coverage | 3 | 0.625 ± 0.263181 | 0.365 | 0.89125 |
| DBSCAN | ORIGINAL | selection_training_silhouette | 3 | 0.199196 ± 0.0710014 | 0.133891 | 0.274775 |
| DBSCAN | ORIGINAL | training_cluster_count | 3 | 10.3333 ± 6.65833 | 3 | 16 |
| DBSCAN | ORIGINAL | training_core_count | 3 | 373.333 ± 244.404 | 160 | 640 |
| DBSCAN | ORIGINAL | training_noise_count | 3 | 300 ± 210.545 | 87 | 508 |
| DBSCAN | ORIGINAL | training_noise_fraction | 3 | 0.375 ± 0.263181 | 0.10875 | 0.635 |
| DBSCAN | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| DBSCAN | LM10 | abstentions | 3 | 16.6667 ± 3.21455 | 13 | 19 |
| DBSCAN | LM10 | acc | 3 | 0.617284 ± 0.13007 | 0.481481 | 0.740741 |
| DBSCAN | LM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | LM10 | ari | 3 | 0.760633 ± 0.197669 | 0.5398 | 0.921026 |
| DBSCAN | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | coverage | 3 | 0.691358 ± 0.0595287 | 0.648148 | 0.759259 |
| DBSCAN | LM10 | covered_acc | 3 | 0.887637 ± 0.126348 | 0.742857 | 0.97561 |
| DBSCAN | LM10 | covered_mapped_accuracy | 3 | 0.887637 ± 0.126348 | 0.742857 | 0.97561 |
| DBSCAN | LM10 | epsilon | 3 | 2.50561 ± 0.0393214 | 2.46742 | 2.54597 |
| DBSCAN | LM10 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | LM10 | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM10 | feature_delta_l1 | 3 | 0.300039 ± 0.0733782 | 0.22077 | 0.365591 |
| DBSCAN | LM10 | full_mapped_accuracy | 3 | 0.617284 ± 0.13007 | 0.481481 | 0.740741 |
| DBSCAN | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM10 | nmi | 3 | 0.826502 ± 0.0994728 | 0.719391 | 0.915978 |
| DBSCAN | LM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM10 | selected_epsilon_quantile | 3 | 0.5 ± 0 | 0.5 | 0.5 |
| DBSCAN | LM10 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM10 | selection_score | 3 | 0.247436 ± 0.0281732 | 0.215599 | 0.269145 |
| DBSCAN | LM10 | selection_training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM10 | selection_training_coverage | 3 | 0.723118 ± 0.0397813 | 0.677419 | 0.75 |
| DBSCAN | LM10 | selection_training_silhouette | 3 | 0.341426 ± 0.0208944 | 0.318265 | 0.35886 |
| DBSCAN | LM10 | training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM10 | training_core_count | 3 | 61.6667 ± 0.57735 | 61 | 62 |
| DBSCAN | LM10 | training_noise_count | 3 | 34.3333 ± 4.93288 | 31 | 40 |
| DBSCAN | LM10 | training_noise_fraction | 3 | 0.276882 ± 0.0397813 | 0.25 | 0.322581 |
| DBSCAN | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | abstentions | 3 | 18.3333 ± 1.52753 | 17 | 20 |
| DBSCAN | LM5 | acc | 3 | 0.592593 ± 0.0807204 | 0.5 | 0.648148 |
| DBSCAN | LM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | LM5 | ari | 3 | 0.794825 ± 0.220749 | 0.561252 | 1 |
| DBSCAN | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | coverage | 3 | 0.660494 ± 0.0282875 | 0.62963 | 0.685185 |
| DBSCAN | LM5 | covered_acc | 3 | 0.898649 ± 0.13154 | 0.75 | 1 |
| DBSCAN | LM5 | covered_mapped_accuracy | 3 | 0.898649 ± 0.13154 | 0.75 | 1 |
| DBSCAN | LM5 | epsilon | 3 | 2.43785 ± 0.123522 | 2.30241 | 2.5443 |
| DBSCAN | LM5 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | LM5 | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM5 | feature_delta_l1 | 3 | 0.473799 ± 0.0730577 | 0.394667 | 0.538683 |
| DBSCAN | LM5 | full_mapped_accuracy | 3 | 0.592593 ± 0.0807204 | 0.5 | 0.648148 |
| DBSCAN | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | LM5 | nmi | 3 | 0.859128 ± 0.135095 | 0.730666 | 1 |
| DBSCAN | LM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | LM5 | selected_epsilon_quantile | 3 | 0.466667 ± 0.057735 | 0.4 | 0.5 |
| DBSCAN | LM5 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | LM5 | selection_score | 3 | 0.241667 ± 0.0223377 | 0.216216 | 0.258019 |
| DBSCAN | LM5 | selection_training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM5 | selection_training_coverage | 3 | 0.69086 ± 0.0486106 | 0.645161 | 0.741935 |
| DBSCAN | LM5 | selection_training_silhouette | 3 | 0.350625 ± 0.0367175 | 0.315421 | 0.388689 |
| DBSCAN | LM5 | training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | LM5 | training_core_count | 3 | 58 ± 6.9282 | 50 | 62 |
| DBSCAN | LM5 | training_noise_count | 3 | 38.3333 ± 6.02771 | 32 | 44 |
| DBSCAN | LM5 | training_noise_fraction | 3 | 0.30914 ± 0.0486106 | 0.258065 | 0.354839 |
| DBSCAN | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM10 | abstentions | 3 | 18.6667 ± 5.50757 | 13 | 24 |
| DBSCAN | MOM10 | acc | 3 | 0.512346 ± 0.0466039 | 0.462963 | 0.555556 |
| DBSCAN | MOM10 | active_feature_count | 3 | 8 ± 0 | 8 | 8 |
| DBSCAN | MOM10 | ari | 3 | 0.680839 ± 0.277658 | 0.494871 | 1 |
| DBSCAN | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | coverage | 3 | 0.654321 ± 0.101992 | 0.555556 | 0.759259 |
| DBSCAN | MOM10 | covered_acc | 3 | 0.799071 ± 0.174715 | 0.682927 | 1 |
| DBSCAN | MOM10 | covered_mapped_accuracy | 3 | 0.799071 ± 0.174715 | 0.682927 | 1 |
| DBSCAN | MOM10 | epsilon | 3 | 2.68383 ± 0.119852 | 2.5679 | 2.80726 |
| DBSCAN | MOM10 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | MOM10 | estimated_k | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM10 | feature_delta_l1 | 3 | 0.463774 ± 0.0336818 | 0.427783 | 0.494535 |
| DBSCAN | MOM10 | full_mapped_accuracy | 3 | 0.512346 ± 0.0466039 | 0.462963 | 0.555556 |
| DBSCAN | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM10 | nmi | 3 | 0.808945 ± 0.166078 | 0.699081 | 1 |
| DBSCAN | MOM10 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM10 | selected_epsilon_quantile | 3 | 0.5 ± 0.1 | 0.4 | 0.6 |
| DBSCAN | MOM10 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM10 | selection_score | 3 | 0.223757 ± 0.0209464 | 0.210159 | 0.247879 |
| DBSCAN | MOM10 | selection_training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM10 | selection_training_coverage | 3 | 0.69086 ± 0.0807795 | 0.612903 | 0.774194 |
| DBSCAN | MOM10 | selection_training_silhouette | 3 | 0.32489 ± 0.0210602 | 0.306585 | 0.347907 |
| DBSCAN | MOM10 | training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM10 | training_core_count | 3 | 62 ± 12 | 50 | 74 |
| DBSCAN | MOM10 | training_noise_count | 3 | 38.3333 ± 10.0167 | 28 | 48 |
| DBSCAN | MOM10 | training_noise_fraction | 3 | 0.30914 ± 0.0807795 | 0.225806 | 0.387097 |
| DBSCAN | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | abstentions | 3 | 16.6667 ± 1.1547 | 16 | 18 |
| DBSCAN | MOM5 | acc | 3 | 0.561728 ± 0.108509 | 0.481481 | 0.685185 |
| DBSCAN | MOM5 | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | MOM5 | ari | 3 | 0.670555 ± 0.221698 | 0.489377 | 0.917767 |
| DBSCAN | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | coverage | 3 | 0.691358 ± 0.0213833 | 0.666667 | 0.703704 |
| DBSCAN | MOM5 | covered_acc | 3 | 0.811891 ± 0.147721 | 0.684211 | 0.973684 |
| DBSCAN | MOM5 | covered_mapped_accuracy | 3 | 0.811891 ± 0.147721 | 0.684211 | 0.973684 |
| DBSCAN | MOM5 | epsilon | 3 | 2.53655 ± 0.0581258 | 2.47626 | 2.59224 |
| DBSCAN | MOM5 | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | MOM5 | estimated_k | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM5 | feature_delta_l1 | 3 | 0.552059 ± 0.0486056 | 0.509374 | 0.604961 |
| DBSCAN | MOM5 | full_mapped_accuracy | 3 | 0.561728 ± 0.108509 | 0.481481 | 0.685185 |
| DBSCAN | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | MOM5 | nmi | 3 | 0.785995 ± 0.112293 | 0.696113 | 0.911872 |
| DBSCAN | MOM5 | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | MOM5 | selected_epsilon_quantile | 3 | 0.5 ± 0 | 0.5 | 0.5 |
| DBSCAN | MOM5 | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | MOM5 | selection_score | 3 | 0.227955 ± 0.0183737 | 0.210794 | 0.247339 |
| DBSCAN | MOM5 | selection_training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM5 | selection_training_coverage | 3 | 0.717742 ± 0.0369563 | 0.677419 | 0.75 |
| DBSCAN | MOM5 | selection_training_silhouette | 3 | 0.317642 ± 0.0206749 | 0.300975 | 0.340778 |
| DBSCAN | MOM5 | training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | MOM5 | training_core_count | 3 | 61.6667 ± 0.57735 | 61 | 62 |
| DBSCAN | MOM5 | training_noise_count | 3 | 35 ± 4.58258 | 31 | 40 |
| DBSCAN | MOM5 | training_noise_fraction | 3 | 0.282258 ± 0.0369563 | 0.25 | 0.322581 |
| DBSCAN | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | abstentions | 3 | 16.3333 ± 2.08167 | 14 | 18 |
| DBSCAN | NAIVE | acc | 3 | 0.567901 ± 0.0855334 | 0.518519 | 0.666667 |
| DBSCAN | NAIVE | active_feature_count | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | NAIVE | ari | 3 | 0.717236 ± 0.167389 | 0.615934 | 0.910444 |
| DBSCAN | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | coverage | 3 | 0.697531 ± 0.0385494 | 0.666667 | 0.740741 |
| DBSCAN | NAIVE | covered_acc | 3 | 0.816917 ± 0.140632 | 0.7 | 0.972973 |
| DBSCAN | NAIVE | covered_mapped_accuracy | 3 | 0.816917 ± 0.140632 | 0.7 | 0.972973 |
| DBSCAN | NAIVE | epsilon | 3 | 2.48067 ± 0.018351 | 2.46127 | 2.49774 |
| DBSCAN | NAIVE | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | NAIVE | estimated_k | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | NAIVE | feature_delta_l1 | 3 | 0.533795 ± 0.0648847 | 0.469862 | 0.599592 |
| DBSCAN | NAIVE | full_mapped_accuracy | 3 | 0.567901 ± 0.0855334 | 0.518519 | 0.666667 |
| DBSCAN | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| DBSCAN | NAIVE | nmi | 3 | 0.782943 ± 0.114964 | 0.681091 | 0.907601 |
| DBSCAN | NAIVE | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | NAIVE | selected_epsilon_quantile | 3 | 0.5 ± 0 | 0.5 | 0.5 |
| DBSCAN | NAIVE | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | NAIVE | selection_score | 3 | 0.243244 ± 0.0213362 | 0.221362 | 0.263989 |
| DBSCAN | NAIVE | selection_training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | NAIVE | selection_training_coverage | 3 | 0.731183 ± 0.0335753 | 0.693548 | 0.758065 |
| DBSCAN | NAIVE | selection_training_silhouette | 3 | 0.332453 ± 0.0202914 | 0.319173 | 0.355811 |
| DBSCAN | NAIVE | training_cluster_count | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| DBSCAN | NAIVE | training_core_count | 3 | 62 ± 0 | 62 | 62 |
| DBSCAN | NAIVE | training_noise_count | 3 | 33.3333 ± 4.16333 | 30 | 38 |
| DBSCAN | NAIVE | training_noise_fraction | 3 | 0.268817 ± 0.0335753 | 0.241935 | 0.306452 |
| DBSCAN | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| DBSCAN | ORIGINAL | abstentions | 3 | 20.3333 ± 4.04145 | 18 | 25 |
| DBSCAN | ORIGINAL | acc | 3 | 0.567901 ± 0.0875151 | 0.5 | 0.666667 |
| DBSCAN | ORIGINAL | active_feature_count | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | ari | 3 | 0.846437 ± 0.265979 | 0.539311 | 1 |
| DBSCAN | ORIGINAL | comparison_eligible | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | coverage | 3 | 0.623457 ± 0.0748417 | 0.537037 | 0.666667 |
| DBSCAN | ORIGINAL | covered_acc | 3 | 0.916667 ± 0.144338 | 0.75 | 1 |
| DBSCAN | ORIGINAL | covered_mapped_accuracy | 3 | 0.916667 ± 0.144338 | 0.75 | 1 |
| DBSCAN | ORIGINAL | epsilon | 3 | 2.28714 ± 0.0558646 | 2.24295 | 2.34993 |
| DBSCAN | ORIGINAL | epsilon_candidate_count | 3 | 9 ± 0 | 9 | 9 |
| DBSCAN | ORIGINAL | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | ORIGINAL | feature_delta_l1 | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | full_mapped_accuracy | 3 | 0.567901 ± 0.0875151 | 0.5 | 0.666667 |
| DBSCAN | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | nmi | 3 | 0.905747 ± 0.163251 | 0.717241 | 1 |
| DBSCAN | ORIGINAL | report_eligible | 3 | 1 ± 0 | 1 | 1 |
| DBSCAN | ORIGINAL | selected_epsilon_quantile | 3 | 0.433333 ± 0.057735 | 0.4 | 0.5 |
| DBSCAN | ORIGINAL | selection_fallback | 3 | 0 ± 0 | 0 | 0 |
| DBSCAN | ORIGINAL | selection_score | 3 | 0.251612 ± 0.0130037 | 0.238014 | 0.263926 |
| DBSCAN | ORIGINAL | selection_training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | ORIGINAL | selection_training_coverage | 3 | 0.674731 ± 0.0381114 | 0.645161 | 0.717742 |
| DBSCAN | ORIGINAL | selection_training_silhouette | 3 | 0.374238 ± 0.0370837 | 0.331615 | 0.399107 |
| DBSCAN | ORIGINAL | training_cluster_count | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| DBSCAN | ORIGINAL | training_core_count | 3 | 54 ± 6.9282 | 50 | 62 |
| DBSCAN | ORIGINAL | training_noise_count | 3 | 40.3333 ± 4.72582 | 35 | 44 |
| DBSCAN | ORIGINAL | training_noise_fraction | 3 | 0.325269 ± 0.0381114 | 0.282258 | 0.354839 |
| DBSCAN | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- This separately versioned follow-up responds to the q90 v1 one-cluster collapse; all v1 artifacts remain unchanged.
- For each variant and split, epsilon is selected on training features only by maximizing non-noise silhouette times training coverage over nine fixed k-distance quantiles; target labels are never available to selection.
- sklearn DBSCAN is unchanged. The held-out nearest-core assignment is an explicit extension: nearest training core within epsilon, else abstain -1.
- Held-out labels are evaluator-only. Coverage, full/covered mapped accuracy, ARI/NMI, training cluster diagnostics, and selection diagnostics are recorded.
- Static batch evaluation has prequential status not_applicable; no causal streaming claim is made.
- Limitation: Only Wine and Optdigits with three split seeds; this is exploratory and not confirmatory.
- Limitation: Training silhouette multiplied by coverage is one label-free tuning criterion and may prefer partitions that do not match semantic classes.
- Limitation: The nearest-core prediction extension is not part of sklearn DBSCAN and may differ from other inductive extensions.
- Limitation: The generic L-moment feature map is an augmentation, not a core replacement; the method remains Euclidean density connectivity.
- Limitation: No variable-density benchmark, larger dataset, or external DBSCAN implementation comparison is included.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 3 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/dbscan_realdata_v2/protocol_runs.json`
- Raw SHA-256: `eafbff05215d643e91a8cc3a456886eff47a6bfd6409785532d4fbfe794b47b0`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `6287ef446319692df969b57c9677632c10e18cb85ebed787062eb36eb810e203`).
