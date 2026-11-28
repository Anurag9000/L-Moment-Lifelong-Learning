# Cross-family LM benchmark protocol v2 — synthetic pilot

## Run scope and provenance

Executed on Kakarot from source commit `719ec995b3d4a5975205d3f5424f52d538170ae0`.
The adapter/statistics source SHA-256 is `368b867d5ddc723e6f6bf943a23090a4be30878f6dc49c2fc080f73db794e82f`.
The pilot contains **144 unique variant run IDs** across 8 methods and 3 seeds (0, 1, 2). All 144 observations completed with finite, serializable metrics and output hashes.
Learners receive features or the generated stream; held-out class labels and change-point annotations are passed only to scoring callbacks. The change detector processes windows in increasing endpoint order, and each score uses only samples at or before that endpoint. The protocol does not sandbox a learner from later elements of the recorded sequence array.

Every method has an unmodified named ORIGINAL reference. LM5, LM10, MOM5, MOM10, and NAIVE use the declared method-specific augmentation, wrapper, or detector variant. These are explicit benchmark interventions, not claims of canonical algorithm variants. Configurations are fixed across variants within each method; the representation or statistic is the intervention. No hyperparameter tuning was performed.

| Family | Method | Reference implementation |
|---|---|---|
| classical_clustering | KMeans | `sklearn.cluster.KMeans` |
| representation | PCA | `sklearn.decomposition.PCA` |
| representation | FastICA | `sklearn.decomposition.FastICA` |
| anomaly_detection | IsolationForest | `sklearn.ensemble.IsolationForest` |
| anomaly_detection | LocalOutlierFactor | `sklearn.neighbors.LocalOutlierFactor(novelty=True)` |
| change_detection | window_statistic_shift | `declared rolling-window reference detector` |
| density_estimation | KernelDensity | `sklearn.neighbors.KernelDensity(kernel='gaussian')` |
| small_deep_learning | MLPRegressor_autoencoder | `sklearn.neural_network.MLPRegressor` |

## Aggregate observations

Values are mean ± sample SD over three seeds; min/max and sample counts are in [`summary.csv`](summary.csv). Lower is better for reconstruction MSE, detection delay, and false-alarm rate. Higher is better for ARI, ROC AUC, average precision, coverage, detection rate, and held-out mean log-density. Bandwidth and iteration counts describe the fitted runs.

### classical_clustering — KMeans

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | ari | 3 | 0.165638 ± 0.286832 | 0 | 0.496842 |
| LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| LM5 | ari | 3 | 1 ± 0 | 1 | 1 |
| LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MOM10 | ari | 3 | 2.35078e-05 ± 4.07167e-05 | 0 | 7.05235e-05 |
| MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MOM5 | ari | 3 | 0.516277 ± 0.150663 | 0.34249 | 0.610106 |
| MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| NAIVE | ari | 3 | 0.404461 ± 0.161033 | 0.28362 | 0.587273 |
| NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| ORIGINAL | ari | 3 | 1 ± 0 | 1 | 1 |
| ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |

### representation — PCA

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | reconstruction_mse | 3 | 14.7369 ± 5.14346 | 8.96117 | 18.8231 |
| LM5 | reconstruction_mse | 3 | 2.00922 ± 0.143627 | 1.88132 | 2.1646 |
| MOM10 | reconstruction_mse | 3 | 22.462 ± 0.305551 | 22.1093 | 22.6446 |
| MOM5 | reconstruction_mse | 3 | 10.2092 ± 1.55672 | 8.41885 | 11.2436 |
| NAIVE | reconstruction_mse | 3 | 10.8699 ± 1.1692 | 9.54906 | 11.7722 |
| ORIGINAL | reconstruction_mse | 3 | 2.00561 ± 0.145186 | 1.87939 | 2.16427 |

### representation — FastICA

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | reconstruction_mse | 3 | 14.7369 ± 5.14346 | 8.96117 | 18.8231 |
| LM5 | reconstruction_mse | 3 | 2.00922 ± 0.143627 | 1.88132 | 2.1646 |
| MOM10 | reconstruction_mse | 3 | 22.462 ± 0.305551 | 22.1093 | 22.6446 |
| MOM5 | reconstruction_mse | 3 | 10.2092 ± 1.55672 | 8.41885 | 11.2436 |
| NAIVE | reconstruction_mse | 3 | 10.8699 ± 1.1692 | 9.54906 | 11.7722 |
| ORIGINAL | reconstruction_mse | 3 | 2.00561 ± 0.145186 | 1.87939 | 2.16427 |

### anomaly_detection — IsolationForest

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | average_precision | 3 | 0.99014 ± 0.00640856 | 0.983732 | 0.996549 |
| LM10 | roc_auc | 3 | 0.998212 ± 0.00135126 | 0.996775 | 0.999456 |
| LM5 | average_precision | 3 | 0.99528 ± 0.00220486 | 0.993065 | 0.997475 |
| LM5 | roc_auc | 3 | 0.999255 ± 0.000360883 | 0.998913 | 0.999632 |
| MOM10 | average_precision | 3 | 0.992805 ± 0.00380924 | 0.990316 | 0.99719 |
| MOM10 | roc_auc | 3 | 0.998808 ± 0.000662761 | 0.998332 | 0.999565 |
| MOM5 | average_precision | 3 | 0.993924 ± 0.00367281 | 0.989766 | 0.996724 |
| MOM5 | roc_auc | 3 | 0.99899 ± 0.000679615 | 0.99822 | 0.999509 |
| NAIVE | average_precision | 3 | 0.993232 ± 0.00308344 | 0.989811 | 0.995798 |
| NAIVE | roc_auc | 3 | 0.998862 ± 0.000579589 | 0.99822 | 0.999348 |
| ORIGINAL | average_precision | 3 | 0.992771 ± 0.00858009 | 0.983289 | 1 |
| ORIGINAL | roc_auc | 3 | 0.99856 ± 0.00187417 | 0.996441 | 1 |

### anomaly_detection — LocalOutlierFactor

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | average_precision | 3 | 0.972184 ± 0.0163117 | 0.953377 | 0.982482 |
| LM10 | roc_auc | 3 | 0.994882 ± 0.00253115 | 0.992026 | 0.996846 |
| LM5 | average_precision | 3 | 0.990432 ± 0.00465809 | 0.986738 | 0.995665 |
| LM5 | roc_auc | 3 | 0.99826 ± 0.00095692 | 0.997546 | 0.999348 |
| MOM10 | average_precision | 3 | 0.935514 ± 0.0447638 | 0.883951 | 0.964419 |
| MOM10 | roc_auc | 3 | 0.987745 ± 0.00645031 | 0.981229 | 0.994128 |
| MOM5 | average_precision | 3 | 0.970267 ± 0.0174488 | 0.950399 | 0.983102 |
| MOM5 | roc_auc | 3 | 0.994692 ± 0.00268246 | 0.992026 | 0.99739 |
| NAIVE | average_precision | 3 | 0.965345 ± 0.0210298 | 0.941244 | 0.979966 |
| NAIVE | roc_auc | 3 | 0.993851 ± 0.00272223 | 0.990921 | 0.996303 |
| ORIGINAL | average_precision | 3 | 0.994353 ± 0.00483594 | 0.988782 | 0.997475 |
| ORIGINAL | roc_auc | 3 | 0.999066 ± 0.00083308 | 0.998109 | 0.999632 |

### change_detection — window_statistic_shift

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | detected | 3 | 1 ± 0 | 1 | 1 |
| LM10 | detection_delay | 3 | 18.6667 ± 12.2202 | 8 | 32 |
| LM10 | stable_false_alarm_rate | 3 | 0.185185 ± 0.169725 | 0 | 0.333333 |
| LM10 | stable_false_alarms | 3 | 1.66667 ± 1.52753 | 0 | 3 |
| LM5 | detected | 3 | 1 ± 0 | 1 | 1 |
| LM5 | detection_delay | 3 | 18.6667 ± 12.2202 | 8 | 32 |
| LM5 | stable_false_alarm_rate | 3 | 0.148148 ± 0.169725 | 0 | 0.333333 |
| LM5 | stable_false_alarms | 3 | 1.33333 ± 1.52753 | 0 | 3 |
| MOM10 | detected | 3 | 1 ± 0 | 1 | 1 |
| MOM10 | detection_delay | 3 | 90.6667 ± 64.6632 | 16 | 128 |
| MOM10 | stable_false_alarm_rate | 3 | 0.0740741 ± 0.1283 | 0 | 0.222222 |
| MOM10 | stable_false_alarms | 3 | 0.666667 ± 1.1547 | 0 | 2 |
| MOM5 | detected | 3 | 1 ± 0 | 1 | 1 |
| MOM5 | detection_delay | 3 | 40 ± 21.166 | 16 | 56 |
| MOM5 | stable_false_alarm_rate | 3 | 0.0740741 ± 0.1283 | 0 | 0.222222 |
| MOM5 | stable_false_alarms | 3 | 0.666667 ± 1.1547 | 0 | 2 |
| NAIVE | detected | 3 | 1 ± 0 | 1 | 1 |
| NAIVE | detection_delay | 3 | 16 ± 8 | 8 | 24 |
| NAIVE | stable_false_alarm_rate | 3 | 0.37037 ± 0.33945 | 0 | 0.666667 |
| NAIVE | stable_false_alarms | 3 | 3.33333 ± 3.05505 | 0 | 6 |
| ORIGINAL | detected | 3 | 1 ± 0 | 1 | 1 |
| ORIGINAL | detection_delay | 3 | 18.6667 ± 12.2202 | 8 | 32 |
| ORIGINAL | stable_false_alarm_rate | 3 | 0.222222 ± 0.19245 | 0 | 0.333333 |
| ORIGINAL | stable_false_alarms | 3 | 2 ± 1.73205 | 0 | 3 |

### density_estimation — KernelDensity

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | bandwidth | 3 | 0.273412 ± 0.00654724 | 0.266317 | 0.279221 |
| LM10 | heldout_mean_log_density | 3 | -1.46043 ± 0.031232 | -1.49057 | -1.42821 |
| LM5 | bandwidth | 3 | 0.268922 ± 0.00718982 | 0.260991 | 0.275014 |
| LM5 | heldout_mean_log_density | 3 | -1.4599 ± 0.0313235 | -1.49013 | -1.42759 |
| MOM10 | bandwidth | 3 | 0.873149 ± 0.0184624 | 0.855909 | 0.892629 |
| MOM10 | heldout_mean_log_density | 3 | -1.62644 ± 0.018233 | -1.64746 | -1.61482 |
| MOM5 | bandwidth | 3 | 0.873149 ± 0.0184624 | 0.855909 | 0.892629 |
| MOM5 | heldout_mean_log_density | 3 | -1.62644 ± 0.018233 | -1.64746 | -1.61482 |
| NAIVE | bandwidth | 3 | 0.356678 ± 0.00754184 | 0.349636 | 0.364636 |
| NAIVE | heldout_mean_log_density | 3 | -1.47399 ± 0.0289372 | -1.50272 | -1.44485 |
| ORIGINAL | bandwidth | 3 | 0.436574 ± 0.00923122 | 0.427954 | 0.446315 |
| ORIGINAL | heldout_mean_log_density | 3 | -1.49254 ± 0.0263081 | -1.51969 | -1.46717 |

### small_deep_learning — MLPRegressor_autoencoder

| Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---:|---:|---:|---:|
| LM10 | iterations | 3 | 18.3333 ± 1.1547 | 17 | 19 |
| LM10 | reconstruction_mse | 3 | 33.5939 ± 6.50715 | 27.0628 | 40.0768 |
| LM5 | iterations | 3 | 69.6667 ± 35.019 | 47 | 110 |
| LM5 | reconstruction_mse | 3 | 3.18349 ± 1.43445 | 1.70633 | 4.57104 |
| MOM10 | iterations | 3 | 36.3333 ± 16.773 | 17 | 47 |
| MOM10 | reconstruction_mse | 3 | 1355.01 ± 951.889 | 501.12 | 2381.33 |
| MOM5 | iterations | 3 | 57.3333 ± 54.8574 | 18 | 120 |
| MOM5 | reconstruction_mse | 3 | 17.7944 ± 16.0278 | 5.65303 | 35.9618 |
| NAIVE | iterations | 3 | 120 ± 0 | 120 | 120 |
| NAIVE | reconstruction_mse | 3 | 6.9723 ± 2.41796 | 5.19122 | 9.72492 |
| ORIGINAL | iterations | 3 | 120 ± 0 | 120 | 120 |
| ORIGINAL | reconstruction_mse | 3 | 1.6941 ± 0.391472 | 1.24207 | 1.92024 |

## Interpretation and limitations

- KMeans ORIGINAL and LM5 tie at ARI 1.0 on these easy generated blobs; LM10 and the moment controls are substantially worse. This is not evidence of a general gain.
- PCA and FastICA produce the same reconstruction values on this generated task; the result is task-specific and does not imply general equivalence.
- Isolation Forest is near ceiling. LOF variants mostly reduce AUC/AP relative to ORIGINAL. Small differences at ceiling are weak evidence.
- The change detector has high false-alarm rates on overlapping windows; its threshold is the maximum of a small calibration segment. These results do not establish useful online error control.
- KDE is evaluated on one generated mixture with fixed bandwidth rules and no validation-set tuning. Its scores are not general density-estimation evidence.
- The MLP autoencoder used the same fixed architecture and 120-iteration budget. Convergence warnings occurred and some ORIGINAL/NAIVE runs hit the iteration cap; treat these reconstruction results as underfit exploratory outcomes.
- MOM10 and other high-order power features can be numerically unstable. Their poor scores are retained as negative control outcomes, not repaired after seeing the test metrics.
- Data are synthetic; there are only three seeds per method, no external datasets, no tuning-budget comparison, and no independent reproduction. No claim of broad LM5/LM10 superiority, novelty, or cross-domain generalization follows.
- This pilot does not complete the 60-method catalog, the 45-family minimum research census, the 141-entry plan, or the larger open-ended method inventory.

## Files and hashes

- Raw protocol records: [`results/cross_family_lm_v4/protocol_pilot.json`](../../../results/cross_family_lm_v4/protocol_pilot.json)
- Raw result SHA-256: `1b24df7aa01451a3fe3566263d75a8643febb75b68244fdaebbaa16fbbc4c353`
- Per-run provenance includes stable IDs, config/data/evaluator/output hashes, applicability, mechanism activation, source revision, and adapter source hash.
- Environment versions and platform are recorded in the raw JSON.
- Summary generator: `scripts/summarize_cross_family_protocol.py` (SHA-256 `3c38e9d1f7172bfc865e2b8316eb13db49041cfd82d9542d8743121ee6eb8964`).
- This is a synthetic pilot execution, not a real-data smoke test or confirmatory experiment.
