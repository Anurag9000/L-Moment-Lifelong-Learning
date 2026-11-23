# Independent STL-10 tuning: L-moments vs ordinary statistics

## Search and evaluation protocol

- Dataset: STL-10; frozen DINOv2 ViT-B/14 (`facebook/dinov2-base`), revision `fed69336d31be0ed1883be4cd5ea0456fa3fdbac`.
- Seed: 0. Candidate screening used 100 train images per class; selected configurations were confirmed on 400 train and 100 validation images per class.
- Both independent searches used the same normalized base protocol, requested CUDA, downstream batch size 64, and a maximum of 30 coordinate-refinement rounds. Cached-feature statistical tracks can perform their core computation on CPU even when CUDA is requested.
- CUDA use is reported from each result's `resource_usage.cuda_peak_allocated_bytes`; a zero value means no CUDA tensor allocation was observed for that run. Candidate allocation counts include completed L-moment screening and refinement runs.
- Ordinary-statistics tuning: source `17116038e29da3d63f1000173ded74663c609728`; 1,618 candidate configurations (1,612 completed, 6 failed), with 26 selected settings, confirmations, and final rows, recorded in baseline campaign commit `bbb0c38f`.
- L-moment tuning: source `d66bcdf603ab94ceaed1cc88ffe448c794ff2b9f`; 1616 completed candidates and 6 failed candidates across 26 tracks; 67 refinement-round records; 26 selected settings confirmed on the full validation data.
- Each selected configuration received one held-out test evaluation. All 26 baseline and L-moment split-manifest SHA-256 values match.

## Held-out test comparison

Scores use each track's registered objective. Higher is better. The ratio is L-moment score divided by ordinary-statistics score; 1.0 means parity. Ratios are omitted when the baseline score is nonpositive. Objectives differ by track, so scores, deltas, and ratios should not be averaged across tracks.

| Track | Objective | Ordinary statistics | L-moments | L-moments − baseline | L / baseline | Winner | L candidates | L candidates with CUDA allocation | Refinement rounds | Test CUDA peak MiB (ordinary / L) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| O-E01 | separation_ratio | 19.096367 | 308.372108 | +289.275741 | 16.1482x | lmoment | 26 | 0/26 | 1 | 0.0 / 0.0 |
| O-E02 | scoring.ari | 0.734229 | 1.000000 | +0.265771 | 1.3620x | lmoment | 49 | 0/49 | 1 | 0.0 / 0.0 |
| O-E03 | accuracy | 0.816125 | 0.816125 | +0.000000 | 1.0000x | tie | 56 | 56/56 | 2 | 41.6 / 41.6 |
| O-E04 | balanced old/new accuracy | 0.987232 | 0.987232 | +0.000000 | 1.0000x | tie | 75 | 75/75 | 3 | 19.5 / 19.5 |
| O-E05 | scoring.ari | 0.472405 | 0.579054 | +0.106649 | 1.2258x | lmoment | 33 | 0/33 | 1 | 0.0 / 0.0 |
| O-E06 | scoring_ari | 0.325983 | 0.325983 | +0.000000 | 1.0000x | tie | 56 | 0/56 | 1 | 0.0 / 0.0 |
| O-E07 | corruption_accuracy | 0.459250 | 0.457750 | -0.001500 | 0.9967x | ordinary_statistics_baseline | 26 | 0/26 | 1 | 0.0 / 0.0 |
| O-E08 | hierarchy_cluster_ari | 0.047239 | 0.049120 | +0.001881 | 1.0398x | lmoment | 18 | 0/18 | 1 | 0.0 / 0.0 |
| O-E09 | validation test_accuracy | 0.986000 | 0.985625 | -0.000375 | 0.9996x | ordinary_statistics_baseline | 47 | 0/47 | 2 | 0.0 / 0.0 |
| O-E10 | balanced old/new accuracy | 0.992750 | 0.991250 | -0.001500 | 0.9985x | ordinary_statistics_baseline | 63 | 63/63 | 2 | 41.7 / 41.7 |
| O-E11 | validation test_accuracy | 0.983250 | 0.982500 | -0.000750 | 0.9992x | ordinary_statistics_baseline | 83 | 83/83 | 3 | 33.7 / 33.7 |
| O-E12 | validation accuracy | 0.970250 | 0.988375 | +0.018125 | 1.0187x | lmoment | 84 | 84/84 | 1 | 54.6 / 54.6 |
| O-E13 | validation linear_probe_accuracy | 0.991125 | 0.991750 | +0.000625 | 1.0006x | lmoment | 46 | 46/46 | 1 | 46.2 / 46.2 |
| O-E14 | accuracy | 0.830125 | 0.712000 | -0.118125 | 0.8577x | ordinary_statistics_baseline | 148 | 148/148 | 2 | 44.5 / 44.5 |
| A-E01 | validation scoring-half accuracy | 0.986000 | 0.985625 | -0.000375 | 0.9996x | ordinary_statistics_baseline | 47 | 0/47 | 2 | 0.0 / 0.0 |
| A-E02 | validation scoring-half ari_covered_x_coverage | 0.238382 | 0.464946 | +0.226564 | 1.9504x | lmoment | 58 | 0/58 | 1 | 0.0 / 0.0 |
| A-E03-GCD | balanced old/novel accuracy | 0.862125 | 0.951375 | +0.089250 | 1.1035x | lmoment | 145 | 145/145 | 3 | 17.4 / 17.4 |
| A-E04 | balanced old/novel accuracy | 0.978125 | 0.978125 | +0.000000 | 1.0000x | tie | 94 | 94/94 | 1 | 18.2 / 18.2 |
| A-E05 | validation scoring-half ari_covered_x_coverage | 0.408480 | 0.491899 | +0.083420 | 1.2042x | lmoment | 73 | 0/73 | 2 | 0.0 / 0.0 |
| A-E06 | scoring_ari | 0.325983 | 0.325983 | +0.000000 | 1.0000x | tie | 48 | 0/48 | 1 | 0.0 / 0.0 |
| A-E07 | known_class_corruption_accuracy | 0.508000 | 0.505250 | -0.002750 | 0.9946x | ordinary_statistics_baseline | 53 | 0/53 | 2 | 0.0 / 0.0 |
| A-E08 | validation scoring-half ari_covered | 0.718791 | 0.718791 | +0.000000 | 1.0000x | tie | 26 | 0/26 | 1 | 0.0 / 0.0 |
| A-E09 | validation test_accuracy | 0.986125 | 0.985625 | -0.000500 | 0.9995x | ordinary_statistics_baseline | 47 | 0/47 | 2 | 0.0 / 0.0 |
| A-E10 | validation full_test_accuracy | 0.991125 | 0.992125 | +0.001000 | 1.0010x | lmoment | 64 | 64/64 | 1 | 22.1 / 24.1 |
| A-E11 | shift_alarm with stationary no-op | 1.000000 | 1.000000 | +0.000000 | 1.0000x | tie | 38 | 38/38 | 1 | 18.0 / 18.0 |
| A-E03-NCD | sessions[-1].novel_accuracy | 0.990750 | 0.990750 | +0.000000 | 1.0000x | tie | 113 | 113/113 | 2 | 18.4 / 18.4 |

## Result summary

- Higher held-out objective: L-moments 10 tracks; ordinary statistics 8 tracks; ties 8.
- On the direct GCD track A-E03-GCD, balanced old/novel accuracy is 0.951375 vs 0.862125 (difference +0.089250; ratio 1.1035x). On A-E03-NCD, final-session novel accuracy is 0.990750 for both methods (1.0000x). A-E04 balanced old/novel accuracy also ties at 0.978125. Thus the direct GCD result favors L-moments in this seed, while NCD shows no gain.
- Discovery-oriented clustering objectives also vary by track: L-moments improve O-E02 scoring ARI (1.000000 vs 0.734229; 1.3620x), A-E02 covered-ARI-times-coverage (0.464946 vs 0.238382; 1.9504x), and A-E05 covered-ARI-times-coverage (0.491899 vs 0.408480; 1.2042x). These are distinct registered metrics, so the ratios describe only within-track score scaling, not a pooled effect.
- This is a single-seed result on one dataset and a finite validation search. The selected settings are the best observed within the declared search budget, not global hyperparameter optima.
- The independently tuned baseline's historical search report is in repository history at commit `bbb0c38f`; the selected baseline settings and current held-out scores are retained in the artifacts below.

## Artifacts

- `results/stl10_lmoment_independent_v1/tuning_manifest.json`: L-moment candidate ledger, selected settings, validation confirmations, and final rows.
- `results/stl10_lmoment_independent_v1/comparison_vs_independent_baseline.csv` and `.json`: paired held-out scores and provenance.
- `configs/stl10_independent_tuned_26_hyperparameters.json`: selected per-track settings and search provenance.
- `results/stl10_final_tuned_52_v1/final_comparison.csv`: baseline final result records used in the comparison.
