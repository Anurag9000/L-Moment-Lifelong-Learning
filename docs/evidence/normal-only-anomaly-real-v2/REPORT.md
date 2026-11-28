# Cross-family protocol v2 — exploratory pilot

Executed on Kakarot from source commit `e905c0cb1581fdb1d49055406b036cbd31ea9a2e`.
Adapter/statistics source SHA-256: `369d8027b915b6d789ec3d9463080468aa43f8913659e1ef7f26ad84c6079391`.
Execution resources: CPU (GPU used: False).
The run contains **144 unique variant run IDs** across 2 datasets, 4 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

## Execution quality flags

- Estimator non-convergence flags by method: none.
- Warning-bearing observations by method: EllipticEnvelope: 18.
- EllipticEnvelope warning: `The covariance matrix associated to your dataset is not full rank`.

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| EllipticEnvelope | LM10 | average_precision | 3 | 0.114034 ± 0.0110283 | 0.103642 | 0.125604 |
| EllipticEnvelope | LM10 | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | LM10 | roc_auc | 3 | 0.612589 ± 0.0426758 | 0.571177 | 0.656425 |
| EllipticEnvelope | LM10 | warning_count | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM5 | average_precision | 3 | 0.116023 ± 0.00888273 | 0.106696 | 0.124383 |
| EllipticEnvelope | LM5 | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | LM5 | roc_auc | 3 | 0.620884 ± 0.033211 | 0.585515 | 0.651404 |
| EllipticEnvelope | LM5 | warning_count | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM10 | average_precision | 3 | 0.120949 ± 0.00718008 | 0.112913 | 0.126733 |
| EllipticEnvelope | MOM10 | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | MOM10 | roc_auc | 3 | 0.639216 ± 0.0256145 | 0.610361 | 0.659267 |
| EllipticEnvelope | MOM10 | warning_count | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM5 | average_precision | 3 | 0.120284 ± 0.0103433 | 0.110608 | 0.131186 |
| EllipticEnvelope | MOM5 | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | MOM5 | roc_auc | 3 | 0.636641 ± 0.0346912 | 0.603032 | 0.672322 |
| EllipticEnvelope | MOM5 | warning_count | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | NAIVE | average_precision | 3 | 0.120416 ± 0.009085 | 0.110864 | 0.128948 |
| EllipticEnvelope | NAIVE | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | NAIVE | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | NAIVE | roc_auc | 3 | 0.635867 ± 0.0317114 | 0.602043 | 0.664927 |
| EllipticEnvelope | NAIVE | warning_count | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | ORIGINAL | average_precision | 3 | 0.124717 ± 0.00986083 | 0.115367 | 0.135019 |
| EllipticEnvelope | ORIGINAL | covariance_full_rank_warning | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | ORIGINAL | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| EllipticEnvelope | ORIGINAL | roc_auc | 3 | 0.653073 ± 0.0326872 | 0.621184 | 0.686504 |
| EllipticEnvelope | ORIGINAL | warning_count | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | LM10 | average_precision | 3 | 0.17712 ± 0.0217981 | 0.152847 | 0.195025 |
| IsolationForest | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | LM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | LM10 | roc_auc | 3 | 0.760264 ± 0.0326738 | 0.723605 | 0.786319 |
| IsolationForest | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM5 | average_precision | 3 | 0.193414 ± 0.0162597 | 0.174712 | 0.204194 |
| IsolationForest | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | LM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | LM5 | roc_auc | 3 | 0.779898 ± 0.0220962 | 0.755772 | 0.799151 |
| IsolationForest | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM10 | average_precision | 3 | 0.168683 ± 0.030127 | 0.133897 | 0.186345 |
| IsolationForest | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | MOM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.740306 ± 0.0540118 | 0.678262 | 0.776822 |
| IsolationForest | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM5 | average_precision | 3 | 0.200994 ± 0.0229689 | 0.180684 | 0.225921 |
| IsolationForest | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | MOM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.786945 ± 0.0267471 | 0.765294 | 0.816845 |
| IsolationForest | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | NAIVE | average_precision | 3 | 0.203061 ± 0.00973071 | 0.192 | 0.210305 |
| IsolationForest | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | NAIVE | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.795205 ± 0.00983388 | 0.784022 | 0.802503 |
| IsolationForest | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | ORIGINAL | average_precision | 3 | 0.217708 ± 0.0127563 | 0.204298 | 0.22969 |
| IsolationForest | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | ORIGINAL | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| IsolationForest | ORIGINAL | roc_auc | 3 | 0.793046 ± 0.0138902 | 0.777089 | 0.802423 |
| IsolationForest | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM10 | average_precision | 3 | 0.293719 ± 0.025411 | 0.269188 | 0.319927 |
| LocalOutlierFactor | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | LM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | LM10 | roc_auc | 3 | 0.883184 ± 0.0148672 | 0.867941 | 0.897645 |
| LocalOutlierFactor | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM5 | average_precision | 3 | 0.293719 ± 0.025411 | 0.269188 | 0.319927 |
| LocalOutlierFactor | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | LM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | LM5 | roc_auc | 3 | 0.883184 ± 0.0148672 | 0.867941 | 0.897645 |
| LocalOutlierFactor | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM10 | average_precision | 3 | 0.313221 ± 0.0276527 | 0.292995 | 0.344731 |
| LocalOutlierFactor | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | MOM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | MOM10 | roc_auc | 3 | 0.893622 ± 0.0136241 | 0.882949 | 0.908967 |
| LocalOutlierFactor | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM5 | average_precision | 3 | 0.292946 ± 0.0255982 | 0.268773 | 0.319764 |
| LocalOutlierFactor | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | MOM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | MOM5 | roc_auc | 3 | 0.882806 ± 0.0148987 | 0.867771 | 0.897565 |
| LocalOutlierFactor | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | NAIVE | average_precision | 3 | 0.291343 ± 0.0269954 | 0.266265 | 0.319916 |
| LocalOutlierFactor | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | NAIVE | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | NAIVE | roc_auc | 3 | 0.881804 ± 0.0157477 | 0.866144 | 0.897638 |
| LocalOutlierFactor | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | ORIGINAL | average_precision | 3 | 0.293768 ± 0.0254183 | 0.269251 | 0.320001 |
| LocalOutlierFactor | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | ORIGINAL | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| LocalOutlierFactor | ORIGINAL | roc_auc | 3 | 0.88321 ± 0.0148596 | 0.867983 | 0.897672 |
| LocalOutlierFactor | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM10 | average_precision | 3 | 0.0994642 ± 0.00927278 | 0.0928595 | 0.110065 |
| OneClassSVM | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | LM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | LM10 | roc_auc | 3 | 0.539514 ± 0.0379314 | 0.512634 | 0.582902 |
| OneClassSVM | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM5 | average_precision | 3 | 0.100269 ± 0.00906118 | 0.0937101 | 0.110608 |
| OneClassSVM | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | LM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | LM5 | roc_auc | 3 | 0.543275 ± 0.0363153 | 0.516979 | 0.58471 |
| OneClassSVM | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM10 | average_precision | 3 | 0.0901358 ± 0.00950977 | 0.081039 | 0.100011 |
| OneClassSVM | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | MOM10 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | MOM10 | roc_auc | 3 | 0.480089 ± 0.0473785 | 0.432452 | 0.527205 |
| OneClassSVM | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM5 | average_precision | 3 | 0.0957143 ± 0.00967516 | 0.0887688 | 0.106765 |
| OneClassSVM | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | MOM5 | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | MOM5 | roc_auc | 3 | 0.515844 ± 0.0415551 | 0.485464 | 0.5632 |
| OneClassSVM | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | NAIVE | average_precision | 3 | 0.10024 ± 0.00910758 | 0.0936573 | 0.110634 |
| OneClassSVM | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | NAIVE | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | NAIVE | roc_auc | 3 | 0.543284 ± 0.036419 | 0.516899 | 0.584835 |
| OneClassSVM | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | ORIGINAL | average_precision | 3 | 0.10105 ± 0.00891016 | 0.0942866 | 0.111146 |
| OneClassSVM | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | ORIGINAL | normal_training_count | 3 | 713.333 ± 2.88675 | 710 | 715 |
| OneClassSVM | ORIGINAL | roc_auc | 3 | 0.546855 ± 0.0350398 | 0.519921 | 0.58647 |
| OneClassSVM | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| EllipticEnvelope | LM10 | average_precision | 3 | 0.682772 ± 0.0103881 | 0.675029 | 0.694578 |
| EllipticEnvelope | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | LM10 | roc_auc | 3 | 0.920228 ± 0.000986924 | 0.919658 | 0.921368 |
| EllipticEnvelope | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | LM5 | average_precision | 3 | 0.694121 ± 0.0361238 | 0.664915 | 0.734516 |
| EllipticEnvelope | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | LM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | LM5 | roc_auc | 3 | 0.907692 ± 0.0222222 | 0.894017 | 0.933333 |
| EllipticEnvelope | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | MOM10 | average_precision | 3 | 0.703623 ± 0.040403 | 0.661384 | 0.741897 |
| EllipticEnvelope | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | MOM10 | roc_auc | 3 | 0.918519 ± 0.0120064 | 0.905983 | 0.929915 |
| EllipticEnvelope | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | MOM5 | average_precision | 3 | 0.756784 ± 0.0422911 | 0.727249 | 0.805231 |
| EllipticEnvelope | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | MOM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | MOM5 | roc_auc | 3 | 0.929915 ± 0.00783346 | 0.923077 | 0.938462 |
| EllipticEnvelope | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | NAIVE | average_precision | 3 | 0.69892 ± 0.0511094 | 0.641462 | 0.739315 |
| EllipticEnvelope | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | NAIVE | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | NAIVE | roc_auc | 3 | 0.91567 ± 0.0145383 | 0.900855 | 0.929915 |
| EllipticEnvelope | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | ORIGINAL | average_precision | 3 | 0.913238 ± 0.059164 | 0.85394 | 0.972267 |
| EllipticEnvelope | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| EllipticEnvelope | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| EllipticEnvelope | ORIGINAL | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| EllipticEnvelope | ORIGINAL | roc_auc | 3 | 0.974929 ± 0.0175439 | 0.955556 | 0.989744 |
| EllipticEnvelope | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM10 | average_precision | 3 | 0.779692 ± 0.0864855 | 0.690298 | 0.862941 |
| IsolationForest | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | LM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | LM10 | roc_auc | 3 | 0.94245 ± 0.0167777 | 0.923077 | 0.952137 |
| IsolationForest | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM5 | average_precision | 3 | 0.888917 ± 0.0547877 | 0.82704 | 0.931262 |
| IsolationForest | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | LM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | LM5 | roc_auc | 3 | 0.966952 ± 0.00986924 | 0.955556 | 0.97265 |
| IsolationForest | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM10 | average_precision | 3 | 0.790108 ± 0.0720643 | 0.714867 | 0.858508 |
| IsolationForest | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | MOM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | MOM10 | roc_auc | 3 | 0.941311 ± 0.0232084 | 0.91453 | 0.955556 |
| IsolationForest | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM5 | average_precision | 3 | 0.91998 ± 0.065285 | 0.852921 | 0.983333 |
| IsolationForest | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | MOM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | MOM5 | roc_auc | 3 | 0.976068 ± 0.0153846 | 0.960684 | 0.991453 |
| IsolationForest | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | NAIVE | average_precision | 3 | 0.844435 ± 0.0341346 | 0.807908 | 0.875525 |
| IsolationForest | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | NAIVE | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | NAIVE | roc_auc | 3 | 0.959544 ± 0.0086038 | 0.950427 | 0.967521 |
| IsolationForest | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | ORIGINAL | average_precision | 3 | 0.979284 ± 0.0268403 | 0.948962 | 1 |
| IsolationForest | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| IsolationForest | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| IsolationForest | ORIGINAL | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| IsolationForest | ORIGINAL | roc_auc | 3 | 0.991453 ± 0.0106752 | 0.979487 | 1 |
| IsolationForest | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM10 | average_precision | 3 | 0.701926 ± 0.0347258 | 0.664595 | 0.733267 |
| LocalOutlierFactor | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | LM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | LM10 | roc_auc | 3 | 0.919088 ± 0.00261115 | 0.916239 | 0.921368 |
| LocalOutlierFactor | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM5 | average_precision | 3 | 0.746847 ± 0.0113763 | 0.73399 | 0.755609 |
| LocalOutlierFactor | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | LM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | LM5 | roc_auc | 3 | 0.928775 ± 0.0143359 | 0.919658 | 0.945299 |
| LocalOutlierFactor | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM10 | average_precision | 3 | 0.746327 ± 0.0349486 | 0.706378 | 0.771248 |
| LocalOutlierFactor | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | MOM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | MOM10 | roc_auc | 3 | 0.927635 ± 0.00972007 | 0.919658 | 0.938462 |
| LocalOutlierFactor | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM5 | average_precision | 3 | 0.72796 ± 0.0358495 | 0.686658 | 0.751027 |
| LocalOutlierFactor | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | MOM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | MOM5 | roc_auc | 3 | 0.927066 ± 0.0035584 | 0.923077 | 0.929915 |
| LocalOutlierFactor | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | NAIVE | average_precision | 3 | 0.719055 ± 0.0332826 | 0.680978 | 0.742606 |
| LocalOutlierFactor | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | NAIVE | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | NAIVE | roc_auc | 3 | 0.923647 ± 0.0035584 | 0.919658 | 0.926496 |
| LocalOutlierFactor | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | ORIGINAL | average_precision | 3 | 0.870791 ± 0.0564381 | 0.819695 | 0.93137 |
| LocalOutlierFactor | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| LocalOutlierFactor | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| LocalOutlierFactor | ORIGINAL | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| LocalOutlierFactor | ORIGINAL | roc_auc | 3 | 0.950997 ± 0.0188293 | 0.938462 | 0.97265 |
| LocalOutlierFactor | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM10 | average_precision | 3 | 0.716767 ± 0.0394625 | 0.678756 | 0.757536 |
| OneClassSVM | LM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | LM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | LM10 | roc_auc | 3 | 0.924786 ± 0.00296077 | 0.923077 | 0.928205 |
| OneClassSVM | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM5 | average_precision | 3 | 0.764536 ± 0.0253417 | 0.746041 | 0.793422 |
| OneClassSVM | LM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | LM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | LM5 | roc_auc | 3 | 0.928775 ± 0.00522231 | 0.923077 | 0.933333 |
| OneClassSVM | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM10 | average_precision | 3 | 0.755584 ± 0.0180982 | 0.73664 | 0.772698 |
| OneClassSVM | MOM10 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | MOM10 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | MOM10 | roc_auc | 3 | 0.926496 ± 0.00616334 | 0.919658 | 0.931624 |
| OneClassSVM | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM5 | average_precision | 3 | 0.750398 ± 0.0485452 | 0.698655 | 0.794942 |
| OneClassSVM | MOM5 | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | MOM5 | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | MOM5 | roc_auc | 3 | 0.927635 ± 0.0035584 | 0.924786 | 0.931624 |
| OneClassSVM | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | NAIVE | average_precision | 3 | 0.727709 ± 0.0445241 | 0.676375 | 0.755837 |
| OneClassSVM | NAIVE | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | NAIVE | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | NAIVE | roc_auc | 3 | 0.924786 ± 0.0090453 | 0.917949 | 0.935043 |
| OneClassSVM | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | ORIGINAL | average_precision | 3 | 0.871072 ± 0.0513057 | 0.836722 | 0.930048 |
| OneClassSVM | ORIGINAL | covariance_full_rank_warning | 3 | 0 ± 0 | 0 | 0 |
| OneClassSVM | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| OneClassSVM | ORIGINAL | normal_training_count | 3 | 91 ± 0 | 91 | 91 |
| OneClassSVM | ORIGINAL | roc_auc | 3 | 0.955556 ± 0.0123267 | 0.945299 | 0.969231 |
| OneClassSVM | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |

## Protocol and caveats

- Train target labels are used only by the predeclared dataset protocol to select the inlier class; the detector receives feature arrays only and is fitted exclusively on non-anomaly training rows.
- The held-out evaluator marks the predeclared anomaly class and computes ROC AUC and average precision; the anomaly prevalence is dataset- and split-specific.
- No threshold is tuned on the held-out evaluation set; ROC AUC and average precision are threshold-free ranking metrics.
- LM5/LM10/MOM5/MOM10/NAIVE features and scaling are fitted only on normal training features, then applied to all test examples.
- The earlier real-data protocol v2 anomaly records fit on mixed-class training features; they are retained as contaminated-training anomaly-screening pilots and are not one-class novelty-detection evidence.
- Limitation: Only Wine and Optdigits with three seeds are covered; the anomaly class is a predeclared dataset class, not a naturally occurring anomaly label.
- Limitation: No hyperparameter search, matched false-positive calibration, or confirmatory inference was performed.
- Limitation: Generic higher-order feature augmentation is not a canonical adaptation of these published estimators.
- Limitation: Optdigits uses a target-independent 800-row subset from the official training partition; the normal-only subset is selected from that subset.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/normal_only_anomaly_real_v2/protocol_runs.json`
- Raw SHA-256: `8d092d7b6c11a763699dd0640a79725bb21aed9099362b3f0f792524687a1d8e`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `aba2c5ad88a067a457587623b44499199f2535b8c96f447435853c67c369e8b7`).
