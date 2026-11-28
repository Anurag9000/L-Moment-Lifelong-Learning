# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `af96f4d1c363a2a3232c7748156fcaaaf70778ff`.
Adapter/statistics source SHA-256: `a68b9bce726de1c4d7a66b75a70e33e462bceb7bad07fb40719597678c7204fa`.
Execution resources: CPU (GPU used: False).
The run contains **24 unique variant run IDs** across 2 datasets, 2 methods, and 1 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| ambient_temperature_system_failure | 7267 × 1 | Numenta Anomaly Benchmark realKnownCause series, pinned to repository commit ea702d75cc2258d9d7dd35ca8e5e2539d71f3140 | [source record](https://github.com/Numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/ambient_temperature_system_failure.csv) | [documentation](https://github.com/Numenta/NAB#corpus) |
| machine_temperature_system_failure | 22695 × 1 | Numenta Anomaly Benchmark realKnownCause series, pinned to repository commit ea702d75cc2258d9d7dd35ca8e5e2539d71f3140 | [source record](https://github.com/Numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/machine_temperature_system_failure.csv) | [documentation](https://github.com/Numenta/NAB#corpus) |

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Results

Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### Labeled event-window detection

An event is detected when an alarm timestamp falls inside its evaluator-only NAB window. Delay is measured from the official window start; false alarms are counted outside every event window. Calibration alarms are reported separately and use only the normal pre-event prefix.

| Dataset | Method | Variant | Event recall | Mean delay (min) | False alarms / 1000 blocks | Calibration false-alarm rate | Calibration parameter |
|---|---|---|---:|---:|---:|---:|---:|
| ambient_temperature_system_failure | PageHinkley | LM10 | 0.5 | 11700 | 9.47867 | 0.0123457 | 8 |
| ambient_temperature_system_failure | PageHinkley | LM5 | 0.5 | 11700 | 9.47867 | 0.0123457 | 8 |
| ambient_temperature_system_failure | PageHinkley | MOM10 | 1 | 10800 | 37.9147 | 0.0123457 | 10240 |
| ambient_temperature_system_failure | PageHinkley | MOM5 | 1 | 11520 | 18.9573 | 0.0123457 | 160 |
| ambient_temperature_system_failure | PageHinkley | NAIVE | 0.5 | 11700 | 9.47867 | 0.0123457 | 8 |
| ambient_temperature_system_failure | PageHinkley | ORIGINAL | 0.5 | 10260 | 9.47867 | 0.0123457 | 20 |
| ambient_temperature_system_failure | ADWIN | LM10 | 0 | NA | 4.73934 | 0.0123457 | 0.005 |
| ambient_temperature_system_failure | ADWIN | LM5 | 0 | NA | 4.73934 | 0.0123457 | 0.005 |
| ambient_temperature_system_failure | ADWIN | MOM10 | 0 | NA | 0 | 0.0123457 | 0.001 |
| ambient_temperature_system_failure | ADWIN | MOM5 | 0 | NA | 0 | 0.0123457 | 0.001 |
| ambient_temperature_system_failure | ADWIN | NAIVE | 0 | NA | 4.73934 | 0.0123457 | 0.005 |
| ambient_temperature_system_failure | ADWIN | ORIGINAL | 0 | NA | 4.73934 | 0.0123457 | 0.001 |
| machine_temperature_system_failure | PageHinkley | LM10 | 1 | 277.5 | 21.3964 | 0.0217391 | 8 |
| machine_temperature_system_failure | PageHinkley | LM5 | 1 | 277.5 | 21.3964 | 0.0217391 | 8 |
| machine_temperature_system_failure | PageHinkley | MOM10 | 1 | 457.5 | 13.5135 | 0.0217391 | 1e+07 |
| machine_temperature_system_failure | PageHinkley | MOM5 | 1 | 667.5 | 24.7748 | 0.0217391 | 640 |
| machine_temperature_system_failure | PageHinkley | NAIVE | 1 | 487.5 | 20.2703 | 0.0217391 | 8 |
| machine_temperature_system_failure | PageHinkley | ORIGINAL | 1 | 277.5 | 21.3964 | 0.0217391 | 20 |
| machine_temperature_system_failure | ADWIN | LM10 | 0.5 | 952.5 | 4.5045 | 0 | 0.001 |
| machine_temperature_system_failure | ADWIN | LM5 | 0.5 | 952.5 | 4.5045 | 0 | 0.001 |
| machine_temperature_system_failure | ADWIN | MOM10 | 0.25 | 2555 | 0 | 0 | 0.001 |
| machine_temperature_system_failure | ADWIN | MOM5 | 0.75 | 1066.67 | 2.25225 | 0 | 0.001 |
| machine_temperature_system_failure | ADWIN | NAIVE | 0.5 | 1372.5 | 3.37838 | 0 | 0.001 |
| machine_temperature_system_failure | ADWIN | ORIGINAL | 0.75 | 1088.33 | 7.88288 | 0 | 0.001 |

### ambient_temperature_system_failure

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| ADWIN | LM10 | alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | LM10 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | LM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | calibration_selected_parameter | 1 | 0.005 ± 0 | 0.005 | 0.005 |
| ADWIN | LM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | LM10 | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | LM10 | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | false_alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | false_alarms_per_1000_evaluation_blocks | 1 | 4.73934 ± 0 | 4.73934 | 4.73934 |
| ADWIN | LM10 | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM10 | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM10 | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | LM5 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | LM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | calibration_selected_parameter | 1 | 0.005 ± 0 | 0.005 | 0.005 |
| ADWIN | LM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | LM5 | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | LM5 | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | false_alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | false_alarms_per_1000_evaluation_blocks | 1 | 4.73934 ± 0 | 4.73934 | 4.73934 |
| ADWIN | LM5 | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM5 | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM5 | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | LM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | alarm_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | MOM10 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | MOM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | MOM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | MOM10 | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | MOM10 | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | false_alarm_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | false_alarms_per_1000_evaluation_blocks | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM10 | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM10 | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | alarm_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | MOM5 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | MOM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | MOM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | MOM5 | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | MOM5 | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | false_alarm_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | false_alarms_per_1000_evaluation_blocks | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM5 | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM5 | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | MOM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | NAIVE | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | NAIVE | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | calibration_selected_parameter | 1 | 0.005 ± 0 | 0.005 | 0.005 |
| ADWIN | NAIVE | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | NAIVE | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | NAIVE | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | false_alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | false_alarms_per_1000_evaluation_blocks | 1 | 4.73934 ± 0 | 4.73934 | 4.73934 |
| ADWIN | NAIVE | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | NAIVE | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | NAIVE | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | NAIVE | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| ADWIN | ORIGINAL | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| ADWIN | ORIGINAL | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | ORIGINAL | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | detected_event_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| ADWIN | ORIGINAL | event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | ORIGINAL | event_recall | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | false_alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | false_alarms_per_1000_evaluation_blocks | 1 | 4.73934 ± 0 | 4.73934 | 4.73934 |
| ADWIN | ORIGINAL | mean_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | ORIGINAL | mean_offset_from_label_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | ORIGINAL | median_delay_from_window_start_minutes | 0 | NA ± 0 | NA | NA |
| ADWIN | ORIGINAL | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | alarm_count | 1 | 3 ± 0 | 3 | 3 |
| PageHinkley | LM10 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | LM10 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | LM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | LM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | detected_event_count | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | LM10 | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | LM10 | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| PageHinkley | LM10 | false_alarm_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | LM10 | false_alarms_per_1000_evaluation_blocks | 1 | 9.47867 ± 0 | 9.47867 | 9.47867 |
| PageHinkley | LM10 | mean_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | LM10 | mean_offset_from_label_minutes | 1 | 840 ± 0 | 840 | 840 |
| PageHinkley | LM10 | median_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | LM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | alarm_count | 1 | 3 ± 0 | 3 | 3 |
| PageHinkley | LM5 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | LM5 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | LM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | LM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | detected_event_count | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | LM5 | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | LM5 | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| PageHinkley | LM5 | false_alarm_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | LM5 | false_alarms_per_1000_evaluation_blocks | 1 | 9.47867 ± 0 | 9.47867 | 9.47867 |
| PageHinkley | LM5 | mean_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | LM5 | mean_offset_from_label_minutes | 1 | 840 ± 0 | 840 | 840 |
| PageHinkley | LM5 | median_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | LM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | alarm_count | 1 | 11 ± 0 | 11 | 11 |
| PageHinkley | MOM10 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | MOM10 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | MOM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | calibration_selected_parameter | 1 | 10240 ± 0 | 10240 | 10240 |
| PageHinkley | MOM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | detected_event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | MOM10 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | MOM10 | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | MOM10 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | false_alarm_count | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | MOM10 | false_alarms_per_1000_evaluation_blocks | 1 | 37.9147 ± 0 | 37.9147 | 37.9147 |
| PageHinkley | MOM10 | mean_delay_from_window_start_minutes | 1 | 10800 ± 0 | 10800 | 10800 |
| PageHinkley | MOM10 | mean_offset_from_label_minutes | 1 | -5250 ± 0 | -5250 | -5250 |
| PageHinkley | MOM10 | median_delay_from_window_start_minutes | 1 | 10800 ± 0 | 10800 | 10800 |
| PageHinkley | MOM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | alarm_count | 1 | 7 ± 0 | 7 | 7 |
| PageHinkley | MOM5 | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | MOM5 | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | MOM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | calibration_selected_parameter | 1 | 160 ± 0 | 160 | 160 |
| PageHinkley | MOM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | detected_event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | MOM5 | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | MOM5 | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | MOM5 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | false_alarm_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | MOM5 | false_alarms_per_1000_evaluation_blocks | 1 | 18.9573 ± 0 | 18.9573 | 18.9573 |
| PageHinkley | MOM5 | mean_delay_from_window_start_minutes | 1 | 11520 ± 0 | 11520 | 11520 |
| PageHinkley | MOM5 | mean_offset_from_label_minutes | 1 | -4530 ± 0 | -4530 | -4530 |
| PageHinkley | MOM5 | median_delay_from_window_start_minutes | 1 | 11520 ± 0 | 11520 | 11520 |
| PageHinkley | MOM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | alarm_count | 1 | 3 ± 0 | 3 | 3 |
| PageHinkley | NAIVE | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | NAIVE | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | NAIVE | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | NAIVE | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | detected_event_count | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | NAIVE | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | NAIVE | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| PageHinkley | NAIVE | false_alarm_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | NAIVE | false_alarms_per_1000_evaluation_blocks | 1 | 9.47867 ± 0 | 9.47867 | 9.47867 |
| PageHinkley | NAIVE | mean_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | NAIVE | mean_offset_from_label_minutes | 1 | 840 ± 0 | 840 | 840 |
| PageHinkley | NAIVE | median_delay_from_window_start_minutes | 1 | 11700 ± 0 | 11700 | 11700 |
| PageHinkley | NAIVE | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | alarm_count | 1 | 3 ± 0 | 3 | 3 |
| PageHinkley | ORIGINAL | calibration_block_count | 1 | 81 ± 0 | 81 | 81 |
| PageHinkley | ORIGINAL | calibration_false_alarm_rate | 1 | 0.0123457 ± 0 | 0.0123457 | 0.0123457 |
| PageHinkley | ORIGINAL | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | calibration_selected_parameter | 1 | 20 ± 0 | 20 | 20 |
| PageHinkley | ORIGINAL | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | detected_event_count | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | evaluation_block_count | 1 | 211 ± 0 | 211 | 211 |
| PageHinkley | ORIGINAL | event_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | ORIGINAL | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| PageHinkley | ORIGINAL | false_alarm_count | 1 | 2 ± 0 | 2 | 2 |
| PageHinkley | ORIGINAL | false_alarms_per_1000_evaluation_blocks | 1 | 9.47867 ± 0 | 9.47867 | 9.47867 |
| PageHinkley | ORIGINAL | mean_delay_from_window_start_minutes | 1 | 10260 ± 0 | 10260 | 10260 |
| PageHinkley | ORIGINAL | mean_offset_from_label_minutes | 1 | -600 ± 0 | -600 | -600 |
| PageHinkley | ORIGINAL | median_delay_from_window_start_minutes | 1 | 10260 ± 0 | 10260 | 10260 |
| PageHinkley | ORIGINAL | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |

### machine_temperature_system_failure

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| ADWIN | LM10 | alarm_count | 1 | 6 ± 0 | 6 | 6 |
| ADWIN | LM10 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | LM10 | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM10 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | LM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM10 | detected_event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | LM10 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | LM10 | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | LM10 | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| ADWIN | LM10 | false_alarm_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | LM10 | false_alarms_per_1000_evaluation_blocks | 1 | 4.5045 ± 0 | 4.5045 | 4.5045 |
| ADWIN | LM10 | mean_delay_from_window_start_minutes | 1 | 952.5 ± 0 | 952.5 | 952.5 |
| ADWIN | LM10 | mean_offset_from_label_minutes | 1 | -462.5 ± 0 | -462.5 | -462.5 |
| ADWIN | LM10 | median_delay_from_window_start_minutes | 1 | 952.5 ± 0 | 952.5 | 952.5 |
| ADWIN | LM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | alarm_count | 1 | 6 ± 0 | 6 | 6 |
| ADWIN | LM5 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | LM5 | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | LM5 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | LM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | LM5 | detected_event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | LM5 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | LM5 | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | LM5 | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| ADWIN | LM5 | false_alarm_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | LM5 | false_alarms_per_1000_evaluation_blocks | 1 | 4.5045 ± 0 | 4.5045 | 4.5045 |
| ADWIN | LM5 | mean_delay_from_window_start_minutes | 1 | 952.5 ± 0 | 952.5 | 952.5 |
| ADWIN | LM5 | mean_offset_from_label_minutes | 1 | -462.5 ± 0 | -462.5 | -462.5 |
| ADWIN | LM5 | median_delay_from_window_start_minutes | 1 | 952.5 ± 0 | 952.5 | 952.5 |
| ADWIN | LM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | alarm_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | MOM10 | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | MOM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | detected_event_count | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM10 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | MOM10 | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | MOM10 | event_recall | 1 | 0.25 ± 0 | 0.25 | 0.25 |
| ADWIN | MOM10 | false_alarm_count | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | false_alarms_per_1000_evaluation_blocks | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM10 | mean_delay_from_window_start_minutes | 1 | 2555 ± 0 | 2555 | 2555 |
| ADWIN | MOM10 | mean_offset_from_label_minutes | 1 | 1140 ± 0 | 1140 | 1140 |
| ADWIN | MOM10 | median_delay_from_window_start_minutes | 1 | 2555 ± 0 | 2555 | 2555 |
| ADWIN | MOM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | alarm_count | 1 | 5 ± 0 | 5 | 5 |
| ADWIN | MOM5 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | MOM5 | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | MOM5 | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | MOM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | MOM5 | detected_event_count | 1 | 3 ± 0 | 3 | 3 |
| ADWIN | MOM5 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | MOM5 | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | MOM5 | event_recall | 1 | 0.75 ± 0 | 0.75 | 0.75 |
| ADWIN | MOM5 | false_alarm_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | MOM5 | false_alarms_per_1000_evaluation_blocks | 1 | 2.25225 ± 0 | 2.25225 | 2.25225 |
| ADWIN | MOM5 | mean_delay_from_window_start_minutes | 1 | 1066.67 ± 0 | 1066.67 | 1066.67 |
| ADWIN | MOM5 | mean_offset_from_label_minutes | 1 | -348.333 ± 0 | -348.333 | -348.333 |
| ADWIN | MOM5 | median_delay_from_window_start_minutes | 1 | 1115 ± 0 | 1115 | 1115 |
| ADWIN | MOM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | alarm_count | 1 | 5 ± 0 | 5 | 5 |
| ADWIN | NAIVE | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | NAIVE | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | NAIVE | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | NAIVE | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | NAIVE | detected_event_count | 1 | 2 ± 0 | 2 | 2 |
| ADWIN | NAIVE | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | NAIVE | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | NAIVE | event_recall | 1 | 0.5 ± 0 | 0.5 | 0.5 |
| ADWIN | NAIVE | false_alarm_count | 1 | 3 ± 0 | 3 | 3 |
| ADWIN | NAIVE | false_alarms_per_1000_evaluation_blocks | 1 | 3.37838 ± 0 | 3.37838 | 3.37838 |
| ADWIN | NAIVE | mean_delay_from_window_start_minutes | 1 | 1372.5 ± 0 | 1372.5 | 1372.5 |
| ADWIN | NAIVE | mean_offset_from_label_minutes | 1 | -42.5 ± 0 | -42.5 | -42.5 |
| ADWIN | NAIVE | median_delay_from_window_start_minutes | 1 | 1372.5 ± 0 | 1372.5 | 1372.5 |
| ADWIN | NAIVE | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | alarm_count | 1 | 10 ± 0 | 10 | 10 |
| ADWIN | ORIGINAL | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| ADWIN | ORIGINAL | calibration_false_alarm_rate | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | calibration_false_alarms | 1 | 0 ± 0 | 0 | 0 |
| ADWIN | ORIGINAL | calibration_selected_parameter | 1 | 0.001 ± 0 | 0.001 | 0.001 |
| ADWIN | ORIGINAL | coverage | 1 | 1 ± 0 | 1 | 1 |
| ADWIN | ORIGINAL | detected_event_count | 1 | 3 ± 0 | 3 | 3 |
| ADWIN | ORIGINAL | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| ADWIN | ORIGINAL | event_count | 1 | 4 ± 0 | 4 | 4 |
| ADWIN | ORIGINAL | event_recall | 1 | 0.75 ± 0 | 0.75 | 0.75 |
| ADWIN | ORIGINAL | false_alarm_count | 1 | 7 ± 0 | 7 | 7 |
| ADWIN | ORIGINAL | false_alarms_per_1000_evaluation_blocks | 1 | 7.88288 ± 0 | 7.88288 | 7.88288 |
| ADWIN | ORIGINAL | mean_delay_from_window_start_minutes | 1 | 1088.33 ± 0 | 1088.33 | 1088.33 |
| ADWIN | ORIGINAL | mean_offset_from_label_minutes | 1 | -326.667 ± 0 | -326.667 | -326.667 |
| ADWIN | ORIGINAL | median_delay_from_window_start_minutes | 1 | 910 ± 0 | 910 | 910 |
| ADWIN | ORIGINAL | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | alarm_count | 1 | 25 ± 0 | 25 | 25 |
| PageHinkley | LM10 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | LM10 | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | LM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | LM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | LM10 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | LM10 | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | LM10 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM10 | false_alarm_count | 1 | 19 ± 0 | 19 | 19 |
| PageHinkley | LM10 | false_alarms_per_1000_evaluation_blocks | 1 | 21.3964 ± 0 | 21.3964 | 21.3964 |
| PageHinkley | LM10 | mean_delay_from_window_start_minutes | 1 | 277.5 ± 0 | 277.5 | 277.5 |
| PageHinkley | LM10 | mean_offset_from_label_minutes | 1 | -1137.5 ± 0 | -1137.5 | -1137.5 |
| PageHinkley | LM10 | median_delay_from_window_start_minutes | 1 | 157.5 ± 0 | 157.5 | 157.5 |
| PageHinkley | LM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | alarm_count | 1 | 25 ± 0 | 25 | 25 |
| PageHinkley | LM5 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | LM5 | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | LM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | LM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | LM5 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | LM5 | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | LM5 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | LM5 | false_alarm_count | 1 | 19 ± 0 | 19 | 19 |
| PageHinkley | LM5 | false_alarms_per_1000_evaluation_blocks | 1 | 21.3964 ± 0 | 21.3964 | 21.3964 |
| PageHinkley | LM5 | mean_delay_from_window_start_minutes | 1 | 277.5 ± 0 | 277.5 | 277.5 |
| PageHinkley | LM5 | mean_offset_from_label_minutes | 1 | -1137.5 ± 0 | -1137.5 | -1137.5 |
| PageHinkley | LM5 | median_delay_from_window_start_minutes | 1 | 157.5 ± 0 | 157.5 | 157.5 |
| PageHinkley | LM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | alarm_count | 1 | 21 ± 0 | 21 | 21 |
| PageHinkley | MOM10 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | MOM10 | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | MOM10 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | calibration_selected_parameter | 1 | 1e+07 ± 0 | 1e+07 | 1e+07 |
| PageHinkley | MOM10 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | MOM10 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | MOM10 | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | MOM10 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM10 | false_alarm_count | 1 | 12 ± 0 | 12 | 12 |
| PageHinkley | MOM10 | false_alarms_per_1000_evaluation_blocks | 1 | 13.5135 ± 0 | 13.5135 | 13.5135 |
| PageHinkley | MOM10 | mean_delay_from_window_start_minutes | 1 | 457.5 ± 0 | 457.5 | 457.5 |
| PageHinkley | MOM10 | mean_offset_from_label_minutes | 1 | -957.5 ± 0 | -957.5 | -957.5 |
| PageHinkley | MOM10 | median_delay_from_window_start_minutes | 1 | 502.5 ± 0 | 502.5 | 502.5 |
| PageHinkley | MOM10 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | alarm_count | 1 | 30 ± 0 | 30 | 30 |
| PageHinkley | MOM5 | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | MOM5 | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | MOM5 | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | calibration_selected_parameter | 1 | 640 ± 0 | 640 | 640 |
| PageHinkley | MOM5 | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | MOM5 | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | MOM5 | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | MOM5 | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | MOM5 | false_alarm_count | 1 | 22 ± 0 | 22 | 22 |
| PageHinkley | MOM5 | false_alarms_per_1000_evaluation_blocks | 1 | 24.7748 ± 0 | 24.7748 | 24.7748 |
| PageHinkley | MOM5 | mean_delay_from_window_start_minutes | 1 | 667.5 ± 0 | 667.5 | 667.5 |
| PageHinkley | MOM5 | mean_offset_from_label_minutes | 1 | -747.5 ± 0 | -747.5 | -747.5 |
| PageHinkley | MOM5 | median_delay_from_window_start_minutes | 1 | 757.5 ± 0 | 757.5 | 757.5 |
| PageHinkley | MOM5 | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | alarm_count | 1 | 23 ± 0 | 23 | 23 |
| PageHinkley | NAIVE | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | NAIVE | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | NAIVE | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | calibration_selected_parameter | 1 | 8 ± 0 | 8 | 8 |
| PageHinkley | NAIVE | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | NAIVE | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | NAIVE | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | NAIVE | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | NAIVE | false_alarm_count | 1 | 18 ± 0 | 18 | 18 |
| PageHinkley | NAIVE | false_alarms_per_1000_evaluation_blocks | 1 | 20.2703 ± 0 | 20.2703 | 20.2703 |
| PageHinkley | NAIVE | mean_delay_from_window_start_minutes | 1 | 487.5 ± 0 | 487.5 | 487.5 |
| PageHinkley | NAIVE | mean_offset_from_label_minutes | 1 | -927.5 ± 0 | -927.5 | -927.5 |
| PageHinkley | NAIVE | median_delay_from_window_start_minutes | 1 | 502.5 ± 0 | 502.5 | 502.5 |
| PageHinkley | NAIVE | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | alarm_count | 1 | 25 ± 0 | 25 | 25 |
| PageHinkley | ORIGINAL | calibration_block_count | 1 | 46 ± 0 | 46 | 46 |
| PageHinkley | ORIGINAL | calibration_false_alarm_rate | 1 | 0.0217391 ± 0 | 0.0217391 | 0.0217391 |
| PageHinkley | ORIGINAL | calibration_false_alarms | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | calibration_selected_parameter | 1 | 20 ± 0 | 20 | 20 |
| PageHinkley | ORIGINAL | coverage | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | detected_event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | ORIGINAL | evaluation_block_count | 1 | 888 ± 0 | 888 | 888 |
| PageHinkley | ORIGINAL | event_count | 1 | 4 ± 0 | 4 | 4 |
| PageHinkley | ORIGINAL | event_recall | 1 | 1 ± 0 | 1 | 1 |
| PageHinkley | ORIGINAL | false_alarm_count | 1 | 19 ± 0 | 19 | 19 |
| PageHinkley | ORIGINAL | false_alarms_per_1000_evaluation_blocks | 1 | 21.3964 ± 0 | 21.3964 | 21.3964 |
| PageHinkley | ORIGINAL | mean_delay_from_window_start_minutes | 1 | 277.5 ± 0 | 277.5 | 277.5 |
| PageHinkley | ORIGINAL | mean_offset_from_label_minutes | 1 | -1137.5 ± 0 | -1137.5 | -1137.5 |
| PageHinkley | ORIGINAL | median_delay_from_window_start_minutes | 1 | 157.5 ± 0 | 157.5 | 157.5 |
| PageHinkley | ORIGINAL | threshold_calibration_comparable | 1 | 1 ± 0 | 1 | 1 |

## Protocol and caveats

- The official NAB combined anomaly windows are evaluator-only. NAB labels are anomalous periods, not guaranteed change-point annotations.
- Each detector sees a chronological stream of scalar block-discrepancy scores. The River detector implementation is unchanged; LM5/LM10 replace only the score function.
- The first 256 raw values form a frozen reference. A 60% prefix of the pre-first-event score blocks calibrates each variant/method parameter; evaluation starts after that prefix, with the detector reset.
- Each calibration chooses the most sensitive feasible value on a fixed candidate grid with no more than one calibration alarm. The Page-Hinkley grid extends to 1e9 to accommodate the raw scale of high-order moment controls. No labeled evaluation outcomes tune the threshold.
- Event recall, delay from NAB window start, offset from the annotated point, false alarms per 1000 evaluation blocks, and calibration false alarms are reported. No predictive task utility is measured.
- The pipeline is deterministic; the single seed field is an ID required by the run ledger, not a random-seed replication.
- Limitation: Only two NAB realKnownCause series and six annotated events are included; series remain narrow and domain-specific.
- Limitation: NAB anomaly windows may represent unusual behavior rather than distribution change; this is not a causal process-change ground truth.
- Limitation: The machine-temperature source has one out-of-order timestamp; source row order is preserved for causal processing and the timestamp irregularity is recorded.
- Limitation: One chronological calibration/evaluation split per series; no independent temporal fold or stochastic seed replication.
- Limitation: Threshold calibration has a finite candidate grid and an allowance of one false alarm; equal calibration false-alarm rates are not guaranteed.
- Limitation: High-order block L-moments are noisy at block size 24; results do not establish LM10 superiority.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited; the run matrix contains 1 ledger seed ID(s), which may not represent independent stochastic replications.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/nab_real_series_v1/protocol_runs.json`
- Raw SHA-256: `a7d44abb27c48360784726e123653b0c91da5514717dd1774f9a9f932bf8c0e5`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `03dbc953515772db9fd982f8094d531639175f5055c3a69ef8748d1f63cf0e88`).
