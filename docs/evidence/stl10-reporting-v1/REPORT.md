# STL-10 discovery reporting audit v1

This audit adds reporting and provenance checks around frozen historical
STL-10 results. It does not edit or replace any historical score.

## Coverage and eligibility

- Discovery tracks audited: **14**.
- Comparison-eligible tracks under this reporting gate: **0**.
- Tracks with relevant configuration differences: **5**.
- Streaming tracks with causal prequential metrics for both methods: **4**.
- Eligibility requires coverage and all-example mapped accuracy for both variants, causal prequential results where streaming applies, a reported active L-moment mechanism, and comparable configurations.
- A baseline is labeled as the baseline control; mechanism activation is required of the L-moment variant.

## Per-track reporting

Scores are shown as baseline / L-moment. “Full” counts abstentions as incorrect. `Prequential` is the L-moment method's status; static/batch methods are not applicable. Configuration differences block a controlled mechanism claim.

| Track | Coverage B / LM | Full accuracy B / LM | Covered accuracy B / LM | ARI B / LM | NMI B / LM | LM prequential status | LM mechanism | Config comparable | Eligible |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| O-E02 | 0.1274 / 0.0203 | 0.0781 / 0.0170 | 0.6133 / 0.8395 | 0.5856 / 0.8380 | 0.8258 / 0.8881 | replayed_causal_online_mapping_from_frozen_feature_stream | unreported | yes | no |
| O-E03 | 1.0000 / 1.0000 | 0.7994 / 0.8307 | — / — | — / — | — / — | not_applicable_static_or_batch | unreported | no | no |
| O-E04 | 1.0000 / 1.0000 | 0.9918 / 0.9890 | — / — | — / — | — / — | not_applicable_static_or_batch | unreported | no | no |
| O-E05 | 0.0445 / 0.1314 | 0.0320 / 0.0590 | 0.7191 / 0.4491 | 0.6045 / 0.4408 | 0.7806 / 0.7656 | replayed_causal_online_mapping_from_frozen_feature_stream | unreported | no | no |
| O-E06 | 1.0000 / 1.0000 | 0.7425 / 0.7425 | 0.7425 / 0.7425 | 0.2349 / 0.2349 | 0.3329 / 0.3329 | not_applicable_static_or_batch | unreported | yes | no |
| O-E08 | 1.0000 / 1.0000 | 0.8197 / 0.8197 | 0.8197 / 0.8197 | 0.7214 / 0.7214 | 0.8672 / 0.8672 | not_applicable_static_or_batch | unreported | yes | no |
| O-E14 | 1.0000 / 1.0000 | 0.7734 / 0.6412 | — / — | — / — | — / — | invalid_or_unverified_historical_metric | unreported | no | no |
| A-E02 | 1.0000 / 1.0000 | 0.1000 / 0.1000 | 0.1000 / 0.1000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | recomputed_from_saved_raw_emissions_source_verified | unreported | yes | no |
| A-E03-GCD | 1.0000 / 1.0000 | 0.8600 / 0.8600 | — / — | — / — | — / — | not_applicable_static_or_batch | unreported | yes | no |
| A-E03-NCD | 1.0000 / 1.0000 | 0.9825 / 0.9828 | — / — | — / — | — / — | not_applicable_static_or_batch | unreported | yes | no |
| A-E04 | 1.0000 / 1.0000 | 0.9824 / 0.9824 | — / — | — / — | — / — | not_applicable_static_or_batch | unreported | yes | no |
| A-E05 | 0.2279 / 0.2555 | 0.1031 / 0.1000 | 0.4630 / 0.4261 | 0.4514 / 0.3859 | 0.7389 / 0.7292 | recomputed_from_saved_raw_emissions_source_verified | unreported | no | no |
| A-E06 | 1.0000 / 1.0000 | 0.7425 / 0.7425 | 0.7425 / 0.7425 | 0.2349 / 0.2349 | 0.3329 / 0.3329 | not_applicable_static_or_batch | unreported | yes | no |
| A-E08 | 1.0000 / 1.0000 | 0.8380 / 0.8380 | — / — | 0.7730 / 0.7730 | 0.8915 / 0.8915 | not_applicable_static_or_batch | unreported | yes | no |

## Recovered causal prequential results

For O-E02 and O-E05, frozen cached feature partitions and historical configurations were replayed. Split identity, stream label/order, raw-emission-to-historical-prediction correspondence, and reproduction of archived post-hoc metrics were checked. These values are from the **training feature stream**; they are evaluator-scored online results, not held-out test-stream metrics. The replay did not retrain encoders or modify archived result files.

| Track | Method | Prequential coverage | Full mapped accuracy | Covered accuracy | ARI | NMI | Abstentions |
|---|---|---:|---:|---:|---:|---:|---:|
| O-E02 | baseline | 0.0867 | 0.0512 | 0.5908 | 0.6091 | 0.8344 | 3653 |
| O-E02 | lmoment | 0.0155 | 0.0053 | 0.3387 | 0.4201 | 0.7483 | 3938 |
| O-E05 | baseline | 0.0203 | 0.0152 | 0.7531 | 0.8187 | 0.8636 | 3919 |
| O-E05 | lmoment | 0.0978 | 0.0362 | 0.3708 | 0.3222 | 0.6881 | 3609 |
| A-E02 | baseline | 0.9980 | 0.0910 | 0.0912 | 0.0000 | 0.0000 | 8 |
| A-E02 | lmoment | 0.9980 | 0.0910 | 0.0912 | 0.0000 | 0.0000 | 8 |
| A-E05 | baseline | 0.1440 | 0.0747 | 0.5191 | 0.5480 | 0.7574 | 3424 |
| A-E05 | lmoment | 0.1467 | 0.0645 | 0.4395 | 0.4554 | 0.7290 | 3413 |

A-E02 and A-E05 have a separately verified raw emission source and were recomputed with prior-emission-only mapping. Their saved stream is also the training feature stream. O-E14's archived prequential score remains invalid or unverified because final aliases could rewrite earlier IDs and the excluded checkpoint prevents exact replay from committed artifacts.

## Interpretation and limitations

- No track currently passes the full reporting gate. Historical L-moment activation is unreported for the audited methods, so these records cannot establish that the intended mechanism actually ran.
- Five discovery comparisons have relevant configuration differences. The remaining matching configuration dictionaries still do not establish mechanism isolation or multiple-seed confirmation.
- A-E02/A-E05 raw-emission replay verifies causal mapping for their stored stream; the result is not an independent test stream.
- O-E02/O-E05 corrected causal metrics replace the retrospective interpretation only in this audit. Archived JSON and scores remain byte-for-byte untouched.
- Historical STL-10 findings do not establish broad LM5/LM10 superiority. The synthetic cross-family pilot remains exploratory and separately reported.

## Provenance

- Audit JSON: [`audit.json`](audit.json); audit implementation SHA-256 `b61317bfbb014e11799e2e3a5e97ba0843b1005136c488a05b23c0bb2a1518ae`. Input artifacts are hash-bound in the JSON.
- Replay evidence: [`prequential_replay.json`](prequential_replay.json), SHA-256 `bfc568b08d37cb6e642896558484deb214748b3d01350ae593a2f202f6fa02d1`.
- Comparison input: `results/stl10_baseline_independent_v1/best_vs_best_comparison.json`, SHA-256 `d2bb5ed2b30ba3d6fac9b7b59573bf7f919523254d2a10f9f9ff7322ff058133`.
- Audit source commit: `d16c04e819e1c6a3cbed3b356d29b82d7a3c1221`.
- Historical per-result hashes, exact replay split-manifest hashes, and source-commit references are recorded in the JSON artifacts.
