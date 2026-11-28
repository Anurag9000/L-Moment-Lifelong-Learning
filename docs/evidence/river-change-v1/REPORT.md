# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `f3e0c66d180d10c5ace9e64d32ca65f3b96f3a0d`.
Adapter/statistics source SHA-256: `d5ce61a17f41a9f42a2b2125635673c646bd79736b6657125235be377041d034`.
Execution resources: CPU (GPU used: False).
The run contains **36 unique variant run IDs** across 1 datasets, 2 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Controlled Synthetic Stream provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| synthetic_equal_mean_variance_shape_shift | 1792 × 1 | seeded Gaussian reference, stationary Gaussian windows, and standardized Gamma(shape=2) shift windows | [source record](https://numpy.org/doc/stable/reference/random/generator.html) | [documentation](https://numpy.org/doc/stable/reference/random/generator.html) |

Each seed uses a frozen reference window, then disjoint evaluation blocks. After the evaluator-only boundary, the source changes from N(0,1) to a population-standardized Gamma(shape=2) distribution with equal population mean and variance but different shape. Detector inputs are generated sequential block scores against the frozen reference; detector updates are sequential and do not receive the change boundary.

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### Change-detection outcomes

Detection rate is the mean of the per-seed detected flag. Delay is averaged only over detected seeds; false alarms count alarms before the evaluator-only change boundary.

| Method | Variant | Detection rate | Delay among detections (blocks) | Stable false alarms |
|---|---|---:|---:|---:|
| PageHinkley | LM10 | 0 | NA | 0 |
| PageHinkley | LM5 | 0 | NA | 0 |
| PageHinkley | MOM10 | 1 | 6 | 2.66667 |
| PageHinkley | MOM5 | 1 | 4 | 2 |
| PageHinkley | NAIVE | 0 | NA | 0 |
| PageHinkley | ORIGINAL | 0.333333 | 12 | 0 |
| ADWIN | LM10 | 0 | NA | 0 |
| ADWIN | LM5 | 0 | NA | 0 |
| ADWIN | MOM10 | 0 | NA | 0 |
| ADWIN | MOM5 | 0 | NA | 0 |
| ADWIN | NAIVE | 0 | NA | 0 |
| ADWIN | ORIGINAL | 0 | NA | 0 |

### synthetic_equal_mean_variance_shape_shift

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| ADWIN | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | LM10 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | LM10 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | LM5 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | LM5 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM10 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM10 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM5 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM5 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | NAIVE | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | NAIVE | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | detected | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| ADWIN | ORIGINAL | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| ADWIN | ORIGINAL | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | detected | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM10 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| PageHinkley | LM10 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| PageHinkley | LM10 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM10 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | detected | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM5 | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| PageHinkley | LM5 | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| PageHinkley | LM5 | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | LM5 | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | detected | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | detection_delay_blocks | 3 | 6 ± 3.60555 | 2 | 9 |
| PageHinkley | MOM10 | first_false_alarm_block | 3 | 8 ± 1.73205 | 7 | 10 |
| PageHinkley | MOM10 | stable_false_alarm_rate | 3 | 0.111111 ± 0.0240563 | 0.0833333 | 0.125 |
| PageHinkley | MOM10 | stable_false_alarms | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| PageHinkley | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | detected | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | detection_delay_blocks | 3 | 4 ± 2 | 2 | 6 |
| PageHinkley | MOM5 | first_false_alarm_block | 3 | 8 ± 1.73205 | 7 | 10 |
| PageHinkley | MOM5 | stable_false_alarm_rate | 3 | 0.0833333 ± 0 | 0.0833333 | 0.0833333 |
| PageHinkley | MOM5 | stable_false_alarms | 3 | 2 ± 0 | 2 | 2 |
| PageHinkley | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | detected | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | NAIVE | detection_delay_blocks | 0 | NA ± 0 | NA | NA |
| PageHinkley | NAIVE | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| PageHinkley | NAIVE | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | NAIVE | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | detected | 3 | 0.333333 ± 0.57735 | 0 | 1 |
| PageHinkley | ORIGINAL | detection_delay_blocks | 1 | 12 ± 0 | 12 | 12 |
| PageHinkley | ORIGINAL | first_false_alarm_block | 0 | NA ± 0 | NA | NA |
| PageHinkley | ORIGINAL | stable_false_alarm_rate | 3 | 0 ± 0 | 0 | 0 |
| PageHinkley | ORIGINAL | stable_false_alarms | 3 | 0 ± 0 | 0 | 0 |

## Protocol and caveats

- The named River Page-Hinkley and ADWIN detector implementations are unchanged; LM5/LM10 alter only the causal scalar score supplied to the detector.
- ORIGINAL uses a standardized rolling mean discrepancy. LM5/LM10 use differences in unbiased sample L-moments; MOM5/MOM10 use ordinary standardized central power moments; NAIVE uses fixed quantile discrepancies.
- The shift boundary is evaluator-only. The detector receives reference and chronological blocks, never a change label or boundary index.
- Page-Hinkley and ADWIN parameters are fixed a priori and are not tuned on evaluation streams. False alarms and detection delay are both reported.
- Limitation: Controlled synthetic shift only; not a real time-series validation.
- Limitation: Only one equal-mean/equal-variance skew shift and three seeds are covered.
- Limitation: Detector parameters are fixed rather than independently calibrated to matched false-alarm rates.
- Limitation: No downstream task utility or adaptation benefit is measured.
- No result here is a publication-grade or confirmatory claim. The controlled synthetic stream scope is limited, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/river_change_v1/protocol_runs.json`
- Raw SHA-256: `09f8ec4bf63d7f7cbde9dece9bb0eb657bf6232db4bd191886714d98c76f36cb`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `4ec0148338fa3aee9f0874050e599613a8370ccde0057bd4c2c37cc61677df25`).
