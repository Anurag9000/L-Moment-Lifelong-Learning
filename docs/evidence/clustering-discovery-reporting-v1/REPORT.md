# Cross-family protocol v1 — exploratory pilot

Executed on Kakarot from source commit `84dd9fee701ffeaebbed8490e96b33fd4c9dca0f`.
Adapter/statistics source SHA-256: `76d10a152950ea3fa3c6e26637338c23127da66faf69add8cc81686416ab7d63`.
Execution resources: CPU (GPU used: False).
The run contains **144 unique variant run IDs** across 2 datasets, 4 methods, and 3 seeds. All run/evaluator metrics are kept separate by dataset; no cross-dataset metric averaging is performed.

## Dataset provenance

| Dataset | Shape | Source description | Source record | Dataset documentation |
|---|---:|---|---|---|
| digits | 5620 × 64 | UCI Optical Recognition of Handwritten Digits official train/test files | [source record](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | [documentation](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) |
| wine | 178 × 13 | scikit-learn bundled copy of UCI Wine Data Set | [source record](https://archive.ics.uci.edu/dataset/109/wine) | [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |

Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes partitions without reshuffling; those partitions were collected from disjoint groups of contributors. Each seed uses 800 rows sampled without replacement from the official training partition using indices independent of target values, while retaining the complete official test partition. Features are standardized using only the training partition. Target arrays are not passed to estimator adapters; Wine targets affect only split stratification and held-out scoring.

## Execution quality flags

- Estimator non-convergence flags by method: none.

## Discovery metric summary

Coverage and full mapped accuracy use every held-out example. Mapping is evaluation-set Hungarian assignment after predictions are fixed; it is an optimistic post-hoc clustering score, not a learner signal or causal stream map. Prequential scoring is explicitly not applicable to these static batch methods.

| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| digits | KMeans | LM10 | 1 | 0.618809 | 0.618809 | 0.476408 | 0.619656 | not_applicable | True | True |
| digits | KMeans | LM5 | 1 | 0.617882 | 0.617882 | 0.484614 | 0.623563 | not_applicable | True | True |
| digits | KMeans | MOM10 | 1 | 0.654795 | 0.654795 | 0.519484 | 0.62976 | not_applicable | True | True |
| digits | KMeans | MOM5 | 1 | 0.63402 | 0.63402 | 0.492661 | 0.622012 | not_applicable | True | True |
| digits | KMeans | NAIVE | 1 | 0.648117 | 0.648117 | 0.510867 | 0.640098 | not_applicable | True | True |
| digits | KMeans | ORIGINAL | 1 | 0.608421 | 0.608421 | 0.47406 | 0.614817 | not_applicable | True | False |
| digits | MiniBatchKMeans | LM10 | 1 | 0.660916 | 0.660916 | 0.526603 | 0.645793 | not_applicable | True | True |
| digits | MiniBatchKMeans | LM5 | 1 | 0.631794 | 0.631794 | 0.505589 | 0.630882 | not_applicable | True | True |
| digits | MiniBatchKMeans | MOM10 | 1 | 0.670006 | 0.670006 | 0.516167 | 0.620256 | not_applicable | True | True |
| digits | MiniBatchKMeans | MOM5 | 1 | 0.604526 | 0.604526 | 0.467129 | 0.604217 | not_applicable | True | True |
| digits | MiniBatchKMeans | NAIVE | 1 | 0.631794 | 0.631794 | 0.505314 | 0.630278 | not_applicable | True | True |
| digits | MiniBatchKMeans | ORIGINAL | 1 | 0.608421 | 0.608421 | 0.481087 | 0.62204 | not_applicable | True | False |
| digits | GaussianMixture | LM10 | 1 | 0.670933 | 0.670933 | 0.477201 | 0.620441 | not_applicable | True | True |
| digits | GaussianMixture | LM5 | 1 | 0.593025 | 0.593025 | 0.402948 | 0.57306 | not_applicable | True | True |
| digits | GaussianMixture | MOM10 | 1 | 0.602486 | 0.602486 | 0.385578 | 0.56501 | not_applicable | True | True |
| digits | GaussianMixture | MOM5 | 1 | 0.573363 | 0.573363 | 0.373396 | 0.560932 | not_applicable | True | True |
| digits | GaussianMixture | NAIVE | 1 | 0.635318 | 0.635318 | 0.449254 | 0.605404 | not_applicable | True | True |
| digits | GaussianMixture | ORIGINAL | 1 | 0.618809 | 0.618809 | 0.41202 | 0.59271 | not_applicable | True | False |
| digits | Birch | LM10 | 1 | 0.64181 | 0.64181 | 0.515597 | 0.691058 | not_applicable | True | True |
| digits | Birch | LM5 | 1 | 0.64181 | 0.64181 | 0.516021 | 0.69076 | not_applicable | True | True |
| digits | Birch | MOM10 | 1 | 0.620293 | 0.620293 | 0.50356 | 0.666367 | not_applicable | True | True |
| digits | Birch | MOM5 | 1 | 0.642923 | 0.642923 | 0.522622 | 0.676859 | not_applicable | True | True |
| digits | Birch | NAIVE | 1 | 0.641625 | 0.641625 | 0.51586 | 0.690561 | not_applicable | True | True |
| digits | Birch | ORIGINAL | 1 | 0.661287 | 0.661287 | 0.543683 | 0.692284 | not_applicable | True | False |
| wine | KMeans | LM10 | 1 | 0.623457 | 0.623457 | 0.372417 | 0.485956 | not_applicable | True | True |
| wine | KMeans | LM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | KMeans | MOM10 | 1 | 0.833333 | 0.833333 | 0.646176 | 0.693702 | not_applicable | True | True |
| wine | KMeans | MOM5 | 1 | 0.944444 | 0.944444 | 0.829518 | 0.836255 | not_applicable | True | True |
| wine | KMeans | NAIVE | 1 | 0.919753 | 0.919753 | 0.765302 | 0.787951 | not_applicable | True | True |
| wine | KMeans | ORIGINAL | 1 | 0.938272 | 0.938272 | 0.813643 | 0.834427 | not_applicable | True | False |
| wine | MiniBatchKMeans | LM10 | 1 | 0.814815 | 0.814815 | 0.619596 | 0.670582 | not_applicable | True | True |
| wine | MiniBatchKMeans | LM5 | 1 | 0.944444 | 0.944444 | 0.831531 | 0.836982 | not_applicable | True | True |
| wine | MiniBatchKMeans | MOM10 | 1 | 0.833333 | 0.833333 | 0.645953 | 0.690242 | not_applicable | True | True |
| wine | MiniBatchKMeans | MOM5 | 1 | 0.944444 | 0.944444 | 0.828666 | 0.843341 | not_applicable | True | True |
| wine | MiniBatchKMeans | NAIVE | 1 | 0.839506 | 0.839506 | 0.674055 | 0.729286 | not_applicable | True | True |
| wine | MiniBatchKMeans | ORIGINAL | 1 | 0.938272 | 0.938272 | 0.813643 | 0.834427 | not_applicable | True | False |
| wine | GaussianMixture | LM10 | 1 | 0.524691 | 0.524691 | 0.240789 | 0.313817 | not_applicable | True | True |
| wine | GaussianMixture | LM5 | 1 | 0.740741 | 0.740741 | 0.584949 | 0.679037 | not_applicable | True | True |
| wine | GaussianMixture | MOM10 | 1 | 0.697531 | 0.697531 | 0.455867 | 0.525571 | not_applicable | True | True |
| wine | GaussianMixture | MOM5 | 1 | 0.802469 | 0.802469 | 0.5983 | 0.639011 | not_applicable | True | True |
| wine | GaussianMixture | NAIVE | 1 | 0.802469 | 0.802469 | 0.595414 | 0.641879 | not_applicable | True | True |
| wine | GaussianMixture | ORIGINAL | 1 | 0.938272 | 0.938272 | 0.814085 | 0.833768 | not_applicable | True | False |
| wine | Birch | LM10 | 1 | 0.635802 | 0.635802 | 0.45578 | 0.579475 | not_applicable | True | True |
| wine | Birch | LM5 | 1 | 0.901235 | 0.901235 | 0.72394 | 0.744227 | not_applicable | True | True |
| wine | Birch | MOM10 | 1 | 0.820988 | 0.820988 | 0.638774 | 0.686242 | not_applicable | True | True |
| wine | Birch | MOM5 | 1 | 0.907407 | 0.907407 | 0.733989 | 0.743538 | not_applicable | True | True |
| wine | Birch | NAIVE | 1 | 0.888889 | 0.888889 | 0.693323 | 0.719684 | not_applicable | True | True |
| wine | Birch | ORIGINAL | 1 | 0.925926 | 0.925926 | 0.793302 | 0.798989 | not_applicable | True | False |

## Results

Values are mean ± sample SD across the three seeds. `summary.csv` includes n, missingness, minimum, and maximum. Metrics remain separated by dataset because their distributions and scales are not directly comparable.

### digits

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| Birch | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | LM10 | acc | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM10 | ari | 3 | 0.515597 ± 0.0146317 | 0.49875 | 0.525121 |
| Birch | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | covered_acc | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM10 | covered_mapped_accuracy | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM10 | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | LM10 | full_mapped_accuracy | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | LM10 | nmi | 3 | 0.691058 ± 0.0176507 | 0.678046 | 0.711149 |
| Birch | LM10 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| Birch | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | LM5 | acc | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM5 | ari | 3 | 0.516021 ± 0.0150579 | 0.49875 | 0.526393 |
| Birch | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | covered_acc | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM5 | covered_mapped_accuracy | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM5 | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | LM5 | full_mapped_accuracy | 3 | 0.64181 ± 0.00178884 | 0.640512 | 0.643851 |
| Birch | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | LM5 | nmi | 3 | 0.69076 ± 0.0179845 | 0.677152 | 0.711149 |
| Birch | LM5 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| Birch | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | MOM10 | acc | 3 | 0.620293 ± 0.0355119 | 0.579299 | 0.641625 |
| Birch | MOM10 | ari | 3 | 0.50356 ± 0.0482935 | 0.447839 | 0.533318 |
| Birch | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | covered_acc | 3 | 0.620293 ± 0.0355119 | 0.579299 | 0.641625 |
| Birch | MOM10 | covered_mapped_accuracy | 3 | 0.620293 ± 0.0355119 | 0.579299 | 0.641625 |
| Birch | MOM10 | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | MOM10 | full_mapped_accuracy | 3 | 0.620293 ± 0.0355119 | 0.579299 | 0.641625 |
| Birch | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | MOM10 | nmi | 3 | 0.666367 ± 0.0339454 | 0.6299 | 0.697048 |
| Birch | MOM10 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| Birch | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | MOM5 | acc | 3 | 0.642923 ± 0.0196458 | 0.62493 | 0.663884 |
| Birch | MOM5 | ari | 3 | 0.522622 ± 0.0178302 | 0.51157 | 0.543191 |
| Birch | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | covered_acc | 3 | 0.642923 ± 0.0196458 | 0.62493 | 0.663884 |
| Birch | MOM5 | covered_mapped_accuracy | 3 | 0.642923 ± 0.0196458 | 0.62493 | 0.663884 |
| Birch | MOM5 | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | MOM5 | full_mapped_accuracy | 3 | 0.642923 ± 0.0196458 | 0.62493 | 0.663884 |
| Birch | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | MOM5 | nmi | 3 | 0.676859 ± 0.0144904 | 0.665197 | 0.693081 |
| Birch | MOM5 | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| Birch | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | NAIVE | acc | 3 | 0.641625 ± 0.00147232 | 0.640512 | 0.643294 |
| Birch | NAIVE | ari | 3 | 0.51586 ± 0.0149491 | 0.49875 | 0.526393 |
| Birch | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | covered_acc | 3 | 0.641625 ± 0.00147232 | 0.640512 | 0.643294 |
| Birch | NAIVE | covered_mapped_accuracy | 3 | 0.641625 ± 0.00147232 | 0.640512 | 0.643294 |
| Birch | NAIVE | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | NAIVE | full_mapped_accuracy | 3 | 0.641625 ± 0.00147232 | 0.640512 | 0.643294 |
| Birch | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | NAIVE | nmi | 3 | 0.690561 ± 0.0181001 | 0.677152 | 0.711149 |
| Birch | NAIVE | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| Birch | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | ORIGINAL | acc | 3 | 0.661287 ± 0.0510521 | 0.628269 | 0.720089 |
| Birch | ORIGINAL | ari | 3 | 0.543683 ± 0.0494076 | 0.513757 | 0.60071 |
| Birch | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | covered_acc | 3 | 0.661287 ± 0.0510521 | 0.628269 | 0.720089 |
| Birch | ORIGINAL | covered_mapped_accuracy | 3 | 0.661287 ± 0.0510521 | 0.628269 | 0.720089 |
| Birch | ORIGINAL | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| Birch | ORIGINAL | full_mapped_accuracy | 3 | 0.661287 ± 0.0510521 | 0.628269 | 0.720089 |
| Birch | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| Birch | ORIGINAL | nmi | 3 | 0.692284 ± 0.0268865 | 0.673719 | 0.723116 |
| Birch | ORIGINAL | subcluster_count | 3 | 800 ± 0 | 800 | 800 |
| Birch | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM10 | acc | 3 | 0.670933 ± 0.0501586 | 0.617696 | 0.717307 |
| GaussianMixture | LM10 | ari | 3 | 0.477201 ± 0.0462746 | 0.429457 | 0.521852 |
| GaussianMixture | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | covered_acc | 3 | 0.670933 ± 0.0501586 | 0.617696 | 0.717307 |
| GaussianMixture | LM10 | covered_mapped_accuracy | 3 | 0.670933 ± 0.0501586 | 0.617696 | 0.717307 |
| GaussianMixture | LM10 | estimated_k | 3 | 9 ± 0 | 9 | 9 |
| GaussianMixture | LM10 | full_mapped_accuracy | 3 | 0.670933 ± 0.0501586 | 0.617696 | 0.717307 |
| GaussianMixture | LM10 | iterations | 3 | 5.66667 ± 2.88675 | 4 | 9 |
| GaussianMixture | LM10 | lower_bound | 3 | 61.5775 ± 0.905622 | 60.6184 | 62.4179 |
| GaussianMixture | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | LM10 | nmi | 3 | 0.620441 ± 0.0391175 | 0.586444 | 0.663195 |
| GaussianMixture | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | acc | 3 | 0.593025 ± 0.0281139 | 0.561491 | 0.61547 |
| GaussianMixture | LM5 | ari | 3 | 0.402948 ± 0.0361773 | 0.36406 | 0.435606 |
| GaussianMixture | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | covered_acc | 3 | 0.593025 ± 0.0281139 | 0.561491 | 0.61547 |
| GaussianMixture | LM5 | covered_mapped_accuracy | 3 | 0.593025 ± 0.0281139 | 0.561491 | 0.61547 |
| GaussianMixture | LM5 | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| GaussianMixture | LM5 | full_mapped_accuracy | 3 | 0.593025 ± 0.0281139 | 0.561491 | 0.61547 |
| GaussianMixture | LM5 | iterations | 3 | 6 ± 2.64575 | 4 | 9 |
| GaussianMixture | LM5 | lower_bound | 3 | 43.3714 ± 0.739516 | 42.8864 | 44.2225 |
| GaussianMixture | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | LM5 | nmi | 3 | 0.57306 ± 0.0180558 | 0.557473 | 0.592845 |
| GaussianMixture | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | acc | 3 | 0.602486 ± 0.0336768 | 0.569282 | 0.636617 |
| GaussianMixture | MOM10 | ari | 3 | 0.385578 ± 0.0820129 | 0.30073 | 0.464427 |
| GaussianMixture | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | covered_acc | 3 | 0.602486 ± 0.0336768 | 0.569282 | 0.636617 |
| GaussianMixture | MOM10 | covered_mapped_accuracy | 3 | 0.602486 ± 0.0336768 | 0.569282 | 0.636617 |
| GaussianMixture | MOM10 | estimated_k | 3 | 8.66667 ± 1.1547 | 8 | 10 |
| GaussianMixture | MOM10 | full_mapped_accuracy | 3 | 0.602486 ± 0.0336768 | 0.569282 | 0.636617 |
| GaussianMixture | MOM10 | iterations | 3 | 5 ± 4.3589 | 2 | 10 |
| GaussianMixture | MOM10 | lower_bound | 3 | 51.3438 ± 1.22068 | 50.3967 | 52.7214 |
| GaussianMixture | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | MOM10 | nmi | 3 | 0.56501 ± 0.0510692 | 0.515996 | 0.617912 |
| GaussianMixture | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | acc | 3 | 0.573363 ± 0.049553 | 0.518086 | 0.613801 |
| GaussianMixture | MOM5 | ari | 3 | 0.373396 ± 0.0550545 | 0.309903 | 0.407878 |
| GaussianMixture | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | covered_acc | 3 | 0.573363 ± 0.049553 | 0.518086 | 0.613801 |
| GaussianMixture | MOM5 | covered_mapped_accuracy | 3 | 0.573363 ± 0.049553 | 0.518086 | 0.613801 |
| GaussianMixture | MOM5 | estimated_k | 3 | 9.33333 ± 0.57735 | 9 | 10 |
| GaussianMixture | MOM5 | full_mapped_accuracy | 3 | 0.573363 ± 0.049553 | 0.518086 | 0.613801 |
| GaussianMixture | MOM5 | iterations | 3 | 5 ± 3 | 2 | 8 |
| GaussianMixture | MOM5 | lower_bound | 3 | 41.7288 ± 2.33411 | 39.2356 | 43.862 |
| GaussianMixture | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | MOM5 | nmi | 3 | 0.560932 ± 0.0317249 | 0.526324 | 0.588637 |
| GaussianMixture | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | acc | 3 | 0.635318 ± 0.0353589 | 0.613801 | 0.676127 |
| GaussianMixture | NAIVE | ari | 3 | 0.449254 ± 0.0368885 | 0.42198 | 0.491226 |
| GaussianMixture | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | covered_acc | 3 | 0.635318 ± 0.0353589 | 0.613801 | 0.676127 |
| GaussianMixture | NAIVE | covered_mapped_accuracy | 3 | 0.635318 ± 0.0353589 | 0.613801 | 0.676127 |
| GaussianMixture | NAIVE | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| GaussianMixture | NAIVE | full_mapped_accuracy | 3 | 0.635318 ± 0.0353589 | 0.613801 | 0.676127 |
| GaussianMixture | NAIVE | iterations | 3 | 5.33333 ± 1.52753 | 4 | 7 |
| GaussianMixture | NAIVE | lower_bound | 3 | 43.6814 ± 0.836423 | 42.7985 | 44.4619 |
| GaussianMixture | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | NAIVE | nmi | 3 | 0.605404 ± 0.0182091 | 0.590954 | 0.625857 |
| GaussianMixture | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | acc | 3 | 0.618809 ± 0.0380367 | 0.578742 | 0.654424 |
| GaussianMixture | ORIGINAL | ari | 3 | 0.41202 ± 0.0354957 | 0.375922 | 0.446881 |
| GaussianMixture | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | covered_acc | 3 | 0.618809 ± 0.0380367 | 0.578742 | 0.654424 |
| GaussianMixture | ORIGINAL | covered_mapped_accuracy | 3 | 0.618809 ± 0.0380367 | 0.578742 | 0.654424 |
| GaussianMixture | ORIGINAL | estimated_k | 3 | 9.33333 ± 0.57735 | 9 | 10 |
| GaussianMixture | ORIGINAL | full_mapped_accuracy | 3 | 0.618809 ± 0.0380367 | 0.578742 | 0.654424 |
| GaussianMixture | ORIGINAL | iterations | 3 | 5.66667 ± 1.52753 | 4 | 7 |
| GaussianMixture | ORIGINAL | lower_bound | 3 | 35.9666 ± 1.68752 | 34.0188 | 36.9889 |
| GaussianMixture | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | nmi | 3 | 0.59271 ± 0.0309615 | 0.557993 | 0.617461 |
| GaussianMixture | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |
| GaussianMixture | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM10 | acc | 3 | 0.618809 ± 0.0681822 | 0.542014 | 0.672231 |
| KMeans | LM10 | ari | 3 | 0.476408 ± 0.0788675 | 0.388614 | 0.541263 |
| KMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | covered_acc | 3 | 0.618809 ± 0.0681822 | 0.542014 | 0.672231 |
| KMeans | LM10 | covered_mapped_accuracy | 3 | 0.618809 ± 0.0681822 | 0.542014 | 0.672231 |
| KMeans | LM10 | estimated_k | 3 | 9.66667 ± 0.57735 | 9 | 10 |
| KMeans | LM10 | full_mapped_accuracy | 3 | 0.618809 ± 0.0681822 | 0.542014 | 0.672231 |
| KMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | LM10 | nmi | 3 | 0.619656 ± 0.0488866 | 0.563645 | 0.653743 |
| KMeans | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM5 | acc | 3 | 0.617882 ± 0.0375959 | 0.576516 | 0.649972 |
| KMeans | LM5 | ari | 3 | 0.484614 ± 0.0401742 | 0.442955 | 0.523118 |
| KMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | covered_acc | 3 | 0.617882 ± 0.0375959 | 0.576516 | 0.649972 |
| KMeans | LM5 | covered_mapped_accuracy | 3 | 0.617882 ± 0.0375959 | 0.576516 | 0.649972 |
| KMeans | LM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | LM5 | full_mapped_accuracy | 3 | 0.617882 ± 0.0375959 | 0.576516 | 0.649972 |
| KMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | LM5 | nmi | 3 | 0.623563 ± 0.0108559 | 0.611302 | 0.631952 |
| KMeans | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | MOM10 | acc | 3 | 0.654795 ± 0.0188329 | 0.638843 | 0.67557 |
| KMeans | MOM10 | ari | 3 | 0.519484 ± 0.0265912 | 0.503278 | 0.550173 |
| KMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | covered_acc | 3 | 0.654795 ± 0.0188329 | 0.638843 | 0.67557 |
| KMeans | MOM10 | covered_mapped_accuracy | 3 | 0.654795 ± 0.0188329 | 0.638843 | 0.67557 |
| KMeans | MOM10 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | MOM10 | full_mapped_accuracy | 3 | 0.654795 ± 0.0188329 | 0.638843 | 0.67557 |
| KMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | MOM10 | nmi | 3 | 0.62976 ± 0.0229976 | 0.61301 | 0.655981 |
| KMeans | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | MOM5 | acc | 3 | 0.63402 ± 0.0368891 | 0.593211 | 0.664997 |
| KMeans | MOM5 | ari | 3 | 0.492661 ± 0.0426552 | 0.446208 | 0.530066 |
| KMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | covered_acc | 3 | 0.63402 ± 0.0368891 | 0.593211 | 0.664997 |
| KMeans | MOM5 | covered_mapped_accuracy | 3 | 0.63402 ± 0.0368891 | 0.593211 | 0.664997 |
| KMeans | MOM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | MOM5 | full_mapped_accuracy | 3 | 0.63402 ± 0.0368891 | 0.593211 | 0.664997 |
| KMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | MOM5 | nmi | 3 | 0.622012 ± 0.0231182 | 0.596113 | 0.640565 |
| KMeans | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | NAIVE | acc | 3 | 0.648117 ± 0.0101447 | 0.637173 | 0.657206 |
| KMeans | NAIVE | ari | 3 | 0.510867 ± 0.0142736 | 0.495193 | 0.523118 |
| KMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | covered_acc | 3 | 0.648117 ± 0.0101447 | 0.637173 | 0.657206 |
| KMeans | NAIVE | covered_mapped_accuracy | 3 | 0.648117 ± 0.0101447 | 0.637173 | 0.657206 |
| KMeans | NAIVE | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | NAIVE | full_mapped_accuracy | 3 | 0.648117 ± 0.0101447 | 0.637173 | 0.657206 |
| KMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | NAIVE | nmi | 3 | 0.640098 ± 0.00716539 | 0.631952 | 0.645426 |
| KMeans | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | ORIGINAL | acc | 3 | 0.608421 ± 0.0501833 | 0.569282 | 0.664997 |
| KMeans | ORIGINAL | ari | 3 | 0.47406 ± 0.0587235 | 0.42286 | 0.538161 |
| KMeans | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | covered_acc | 3 | 0.608421 ± 0.0501833 | 0.569282 | 0.664997 |
| KMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.608421 ± 0.0501833 | 0.569282 | 0.664997 |
| KMeans | ORIGINAL | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| KMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.608421 ± 0.0501833 | 0.569282 | 0.664997 |
| KMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| KMeans | ORIGINAL | nmi | 3 | 0.614817 ± 0.032483 | 0.582711 | 0.647664 |
| KMeans | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | LM10 | acc | 3 | 0.660916 ± 0.0518735 | 0.604897 | 0.70729 |
| MiniBatchKMeans | LM10 | ari | 3 | 0.526603 ± 0.0454488 | 0.477661 | 0.567478 |
| MiniBatchKMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | covered_acc | 3 | 0.660916 ± 0.0518735 | 0.604897 | 0.70729 |
| MiniBatchKMeans | LM10 | covered_mapped_accuracy | 3 | 0.660916 ± 0.0518735 | 0.604897 | 0.70729 |
| MiniBatchKMeans | LM10 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | LM10 | full_mapped_accuracy | 3 | 0.660916 ± 0.0518735 | 0.604897 | 0.70729 |
| MiniBatchKMeans | LM10 | inertia | 3 | 32873.7 ± 756.71 | 32009.4 | 33417.1 |
| MiniBatchKMeans | LM10 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | LM10 | nmi | 3 | 0.645793 ± 0.0366664 | 0.606036 | 0.678279 |
| MiniBatchKMeans | LM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | LM5 | acc | 3 | 0.631794 ± 0.04821 | 0.577629 | 0.670006 |
| MiniBatchKMeans | LM5 | ari | 3 | 0.505589 ± 0.0507809 | 0.446954 | 0.535353 |
| MiniBatchKMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | covered_acc | 3 | 0.631794 ± 0.04821 | 0.577629 | 0.670006 |
| MiniBatchKMeans | LM5 | covered_mapped_accuracy | 3 | 0.631794 ± 0.04821 | 0.577629 | 0.670006 |
| MiniBatchKMeans | LM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | LM5 | full_mapped_accuracy | 3 | 0.631794 ± 0.04821 | 0.577629 | 0.670006 |
| MiniBatchKMeans | LM5 | inertia | 3 | 32096.1 ± 1077.56 | 31023.6 | 33178.6 |
| MiniBatchKMeans | LM5 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | LM5 | nmi | 3 | 0.630882 ± 0.0502014 | 0.573367 | 0.6659 |
| MiniBatchKMeans | LM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | MOM10 | acc | 3 | 0.670006 ± 0.0622441 | 0.631052 | 0.741792 |
| MiniBatchKMeans | MOM10 | ari | 3 | 0.516167 ± 0.041648 | 0.48601 | 0.563687 |
| MiniBatchKMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | covered_acc | 3 | 0.670006 ± 0.0622441 | 0.631052 | 0.741792 |
| MiniBatchKMeans | MOM10 | covered_mapped_accuracy | 3 | 0.670006 ± 0.0622441 | 0.631052 | 0.741792 |
| MiniBatchKMeans | MOM10 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | MOM10 | full_mapped_accuracy | 3 | 0.670006 ± 0.0622441 | 0.631052 | 0.741792 |
| MiniBatchKMeans | MOM10 | inertia | 3 | 34076.5 ± 911.163 | 33066.9 | 34837.7 |
| MiniBatchKMeans | MOM10 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | MOM10 | nmi | 3 | 0.620256 ± 0.0240351 | 0.595789 | 0.643834 |
| MiniBatchKMeans | MOM10 | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | MOM5 | acc | 3 | 0.604526 ± 0.0490884 | 0.550362 | 0.646077 |
| MiniBatchKMeans | MOM5 | ari | 3 | 0.467129 ± 0.0540154 | 0.404916 | 0.502078 |
| MiniBatchKMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | covered_acc | 3 | 0.604526 ± 0.0490884 | 0.550362 | 0.646077 |
| MiniBatchKMeans | MOM5 | covered_mapped_accuracy | 3 | 0.604526 ± 0.0490884 | 0.550362 | 0.646077 |
| MiniBatchKMeans | MOM5 | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | MOM5 | full_mapped_accuracy | 3 | 0.604526 ± 0.0490884 | 0.550362 | 0.646077 |
| MiniBatchKMeans | MOM5 | inertia | 3 | 32261.8 ± 1103.56 | 31071.3 | 33250.6 |
| MiniBatchKMeans | MOM5 | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | MOM5 | nmi | 3 | 0.604217 ± 0.0385496 | 0.561841 | 0.637206 |
| MiniBatchKMeans | MOM5 | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | NAIVE | acc | 3 | 0.631794 ± 0.0471448 | 0.578742 | 0.668893 |
| MiniBatchKMeans | NAIVE | ari | 3 | 0.505314 ± 0.0504223 | 0.447098 | 0.535147 |
| MiniBatchKMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | covered_acc | 3 | 0.631794 ± 0.0471448 | 0.578742 | 0.668893 |
| MiniBatchKMeans | NAIVE | covered_mapped_accuracy | 3 | 0.631794 ± 0.0471448 | 0.578742 | 0.668893 |
| MiniBatchKMeans | NAIVE | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | NAIVE | full_mapped_accuracy | 3 | 0.631794 ± 0.0471448 | 0.578742 | 0.668893 |
| MiniBatchKMeans | NAIVE | inertia | 3 | 32103.9 ± 1078.36 | 31027.7 | 33184.4 |
| MiniBatchKMeans | NAIVE | iterations | 3 | 2.66667 ± 1.1547 | 2 | 4 |
| MiniBatchKMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | NAIVE | nmi | 3 | 0.630278 ± 0.0494665 | 0.573561 | 0.664491 |
| MiniBatchKMeans | NAIVE | true_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | ORIGINAL | acc | 3 | 0.608421 ± 0.0353064 | 0.570952 | 0.641068 |
| MiniBatchKMeans | ORIGINAL | ari | 3 | 0.481087 ± 0.019123 | 0.461123 | 0.49924 |
| MiniBatchKMeans | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | covered_acc | 3 | 0.608421 ± 0.0353064 | 0.570952 | 0.641068 |
| MiniBatchKMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.608421 ± 0.0353064 | 0.570952 | 0.641068 |
| MiniBatchKMeans | ORIGINAL | estimated_k | 3 | 10 ± 0 | 10 | 10 |
| MiniBatchKMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.608421 ± 0.0353064 | 0.570952 | 0.641068 |
| MiniBatchKMeans | ORIGINAL | inertia | 3 | 31202.6 ± 477.95 | 30676.9 | 31611 |
| MiniBatchKMeans | ORIGINAL | iterations | 3 | 3 ± 1 | 2 | 4 |
| MiniBatchKMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | ORIGINAL | nmi | 3 | 0.62204 ± 0.0197451 | 0.599496 | 0.636262 |
| MiniBatchKMeans | ORIGINAL | true_k | 3 | 10 ± 0 | 10 | 10 |

### wine

| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |
|---|---|---|---:|---:|---:|---:|
| Birch | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | LM10 | acc | 3 | 0.635802 ± 0.0282875 | 0.611111 | 0.666667 |
| Birch | LM10 | ari | 3 | 0.45578 ± 0.0440866 | 0.407887 | 0.494671 |
| Birch | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | covered_acc | 3 | 0.635802 ± 0.0282875 | 0.611111 | 0.666667 |
| Birch | LM10 | covered_mapped_accuracy | 3 | 0.635802 ± 0.0282875 | 0.611111 | 0.666667 |
| Birch | LM10 | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| Birch | LM10 | full_mapped_accuracy | 3 | 0.635802 ± 0.0282875 | 0.611111 | 0.666667 |
| Birch | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | LM10 | nmi | 3 | 0.579475 ± 0.0446872 | 0.52849 | 0.611851 |
| Birch | LM10 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | LM5 | acc | 3 | 0.901235 ± 0.0385494 | 0.87037 | 0.944444 |
| Birch | LM5 | ari | 3 | 0.72394 ± 0.0951548 | 0.64516 | 0.82966 |
| Birch | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | covered_acc | 3 | 0.901235 ± 0.0385494 | 0.87037 | 0.944444 |
| Birch | LM5 | covered_mapped_accuracy | 3 | 0.901235 ± 0.0385494 | 0.87037 | 0.944444 |
| Birch | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | LM5 | full_mapped_accuracy | 3 | 0.901235 ± 0.0385494 | 0.87037 | 0.944444 |
| Birch | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | LM5 | nmi | 3 | 0.744227 ± 0.0707575 | 0.688778 | 0.82392 |
| Birch | LM5 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | MOM10 | acc | 3 | 0.820988 ± 0.168033 | 0.62963 | 0.944444 |
| Birch | MOM10 | ari | 3 | 0.638774 ± 0.21814 | 0.401005 | 0.82966 |
| Birch | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | covered_acc | 3 | 0.820988 ± 0.168033 | 0.62963 | 0.944444 |
| Birch | MOM10 | covered_mapped_accuracy | 3 | 0.820988 ± 0.168033 | 0.62963 | 0.944444 |
| Birch | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | MOM10 | full_mapped_accuracy | 3 | 0.820988 ± 0.168033 | 0.62963 | 0.944444 |
| Birch | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | MOM10 | nmi | 3 | 0.686242 ± 0.154534 | 0.519095 | 0.82392 |
| Birch | MOM10 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | MOM5 | acc | 3 | 0.907407 ± 0.0185185 | 0.888889 | 0.925926 |
| Birch | MOM5 | ari | 3 | 0.733989 ± 0.0443869 | 0.691669 | 0.780189 |
| Birch | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | covered_acc | 3 | 0.907407 ± 0.0185185 | 0.888889 | 0.925926 |
| Birch | MOM5 | covered_mapped_accuracy | 3 | 0.907407 ± 0.0185185 | 0.888889 | 0.925926 |
| Birch | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | MOM5 | full_mapped_accuracy | 3 | 0.907407 ± 0.0185185 | 0.888889 | 0.925926 |
| Birch | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | MOM5 | nmi | 3 | 0.743538 ± 0.0338054 | 0.722604 | 0.782538 |
| Birch | MOM5 | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | NAIVE | acc | 3 | 0.888889 ± 0.0489954 | 0.833333 | 0.925926 |
| Birch | NAIVE | ari | 3 | 0.693323 ± 0.115861 | 0.563535 | 0.786325 |
| Birch | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | covered_acc | 3 | 0.888889 ± 0.0489954 | 0.833333 | 0.925926 |
| Birch | NAIVE | covered_mapped_accuracy | 3 | 0.888889 ± 0.0489954 | 0.833333 | 0.925926 |
| Birch | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | NAIVE | full_mapped_accuracy | 3 | 0.888889 ± 0.0489954 | 0.833333 | 0.925926 |
| Birch | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| Birch | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| Birch | NAIVE | nmi | 3 | 0.719684 ± 0.0758923 | 0.641063 | 0.792516 |
| Birch | NAIVE | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| Birch | ORIGINAL | acc | 3 | 0.925926 ± 0.06415 | 0.851852 | 0.962963 |
| Birch | ORIGINAL | ari | 3 | 0.793302 ± 0.165233 | 0.602547 | 0.892044 |
| Birch | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| Birch | ORIGINAL | covered_acc | 3 | 0.925926 ± 0.06415 | 0.851852 | 0.962963 |
| Birch | ORIGINAL | covered_mapped_accuracy | 3 | 0.925926 ± 0.06415 | 0.851852 | 0.962963 |
| Birch | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| Birch | ORIGINAL | full_mapped_accuracy | 3 | 0.925926 ± 0.06415 | 0.851852 | 0.962963 |
| Birch | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| Birch | ORIGINAL | nmi | 3 | 0.798989 ± 0.120012 | 0.660415 | 0.869196 |
| Birch | ORIGINAL | subcluster_count | 3 | 124 ± 0 | 124 | 124 |
| Birch | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM10 | acc | 3 | 0.524691 ± 0.133966 | 0.37037 | 0.611111 |
| GaussianMixture | LM10 | ari | 3 | 0.240789 ± 0.218445 | -0.0109052 | 0.380986 |
| GaussianMixture | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | covered_acc | 3 | 0.524691 ± 0.133966 | 0.37037 | 0.611111 |
| GaussianMixture | LM10 | covered_mapped_accuracy | 3 | 0.524691 ± 0.133966 | 0.37037 | 0.611111 |
| GaussianMixture | LM10 | estimated_k | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| GaussianMixture | LM10 | full_mapped_accuracy | 3 | 0.524691 ± 0.133966 | 0.37037 | 0.611111 |
| GaussianMixture | LM10 | iterations | 3 | 15.3333 ± 7.37111 | 7 | 21 |
| GaussianMixture | LM10 | lower_bound | 3 | 1.06596 ± 0.71531 | 0.252323 | 1.59594 |
| GaussianMixture | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | LM10 | nmi | 3 | 0.313817 ± 0.245839 | 0.0318083 | 0.482926 |
| GaussianMixture | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | LM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | LM5 | acc | 3 | 0.740741 ± 0.176655 | 0.62963 | 0.944444 |
| GaussianMixture | LM5 | ari | 3 | 0.584949 ± 0.212301 | 0.449976 | 0.82966 |
| GaussianMixture | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | covered_acc | 3 | 0.740741 ± 0.176655 | 0.62963 | 0.944444 |
| GaussianMixture | LM5 | covered_mapped_accuracy | 3 | 0.740741 ± 0.176655 | 0.62963 | 0.944444 |
| GaussianMixture | LM5 | estimated_k | 3 | 2.33333 ± 0.57735 | 2 | 3 |
| GaussianMixture | LM5 | full_mapped_accuracy | 3 | 0.740741 ± 0.176655 | 0.62963 | 0.944444 |
| GaussianMixture | LM5 | iterations | 3 | 3.66667 ± 2.88675 | 2 | 7 |
| GaussianMixture | LM5 | lower_bound | 3 | -10.2507 ± 0.662514 | -10.8211 | -9.52405 |
| GaussianMixture | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | LM5 | nmi | 3 | 0.679037 ± 0.127362 | 0.584738 | 0.82392 |
| GaussianMixture | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | LM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM10 | acc | 3 | 0.697531 ± 0.133966 | 0.611111 | 0.851852 |
| GaussianMixture | MOM10 | ari | 3 | 0.455867 ± 0.116997 | 0.361501 | 0.586774 |
| GaussianMixture | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | covered_acc | 3 | 0.697531 ± 0.133966 | 0.611111 | 0.851852 |
| GaussianMixture | MOM10 | covered_mapped_accuracy | 3 | 0.697531 ± 0.133966 | 0.611111 | 0.851852 |
| GaussianMixture | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | MOM10 | full_mapped_accuracy | 3 | 0.697531 ± 0.133966 | 0.611111 | 0.851852 |
| GaussianMixture | MOM10 | iterations | 3 | 5 ± 3 | 2 | 8 |
| GaussianMixture | MOM10 | lower_bound | 3 | 0.0614937 ± 1.64306 | -1.73091 | 1.49632 |
| GaussianMixture | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | MOM10 | nmi | 3 | 0.525571 ± 0.0640254 | 0.455103 | 0.580169 |
| GaussianMixture | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | MOM10 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | MOM5 | acc | 3 | 0.802469 ± 0.154197 | 0.62963 | 0.925926 |
| GaussianMixture | MOM5 | ari | 3 | 0.5983 ± 0.177852 | 0.424781 | 0.780189 |
| GaussianMixture | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | covered_acc | 3 | 0.802469 ± 0.154197 | 0.62963 | 0.925926 |
| GaussianMixture | MOM5 | covered_mapped_accuracy | 3 | 0.802469 ± 0.154197 | 0.62963 | 0.925926 |
| GaussianMixture | MOM5 | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| GaussianMixture | MOM5 | full_mapped_accuracy | 3 | 0.802469 ± 0.154197 | 0.62963 | 0.925926 |
| GaussianMixture | MOM5 | iterations | 3 | 4.33333 ± 3.21455 | 2 | 8 |
| GaussianMixture | MOM5 | lower_bound | 3 | -11.3519 ± 0.183386 | -11.5115 | -11.1516 |
| GaussianMixture | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | MOM5 | nmi | 3 | 0.639011 ± 0.135612 | 0.513021 | 0.782538 |
| GaussianMixture | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | MOM5 | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | NAIVE | acc | 3 | 0.802469 ± 0.172066 | 0.611111 | 0.944444 |
| GaussianMixture | NAIVE | ari | 3 | 0.595414 ± 0.236311 | 0.357092 | 0.82966 |
| GaussianMixture | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | covered_acc | 3 | 0.802469 ± 0.172066 | 0.611111 | 0.944444 |
| GaussianMixture | NAIVE | covered_mapped_accuracy | 3 | 0.802469 ± 0.172066 | 0.611111 | 0.944444 |
| GaussianMixture | NAIVE | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| GaussianMixture | NAIVE | full_mapped_accuracy | 3 | 0.802469 ± 0.172066 | 0.611111 | 0.944444 |
| GaussianMixture | NAIVE | iterations | 3 | 7.66667 ± 8.14453 | 2 | 17 |
| GaussianMixture | NAIVE | lower_bound | 3 | -7.84333 ± 0.588548 | -8.50017 | -7.36388 |
| GaussianMixture | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| GaussianMixture | NAIVE | nmi | 3 | 0.641879 ± 0.175187 | 0.474462 | 0.82392 |
| GaussianMixture | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | NAIVE | warning_count | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | acc | 3 | 0.938272 ± 0.0282875 | 0.907407 | 0.962963 |
| GaussianMixture | ORIGINAL | ari | 3 | 0.814085 ± 0.0765621 | 0.731326 | 0.882389 |
| GaussianMixture | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | converged | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| GaussianMixture | ORIGINAL | covered_acc | 3 | 0.938272 ± 0.0282875 | 0.907407 | 0.962963 |
| GaussianMixture | ORIGINAL | covered_mapped_accuracy | 3 | 0.938272 ± 0.0282875 | 0.907407 | 0.962963 |
| GaussianMixture | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | ORIGINAL | full_mapped_accuracy | 3 | 0.938272 ± 0.0282875 | 0.907407 | 0.962963 |
| GaussianMixture | ORIGINAL | iterations | 3 | 2 ± 0 | 2 | 2 |
| GaussianMixture | ORIGINAL | lower_bound | 3 | -11.0962 ± 0.0425644 | -11.1412 | -11.0565 |
| GaussianMixture | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| GaussianMixture | ORIGINAL | nmi | 3 | 0.833768 ± 0.0670695 | 0.759022 | 0.888695 |
| GaussianMixture | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |
| GaussianMixture | ORIGINAL | warning_count | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM10 | acc | 3 | 0.623457 ± 0.0106917 | 0.611111 | 0.62963 |
| KMeans | LM10 | ari | 3 | 0.372417 ± 0.0116425 | 0.364524 | 0.385788 |
| KMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | covered_acc | 3 | 0.623457 ± 0.0106917 | 0.611111 | 0.62963 |
| KMeans | LM10 | covered_mapped_accuracy | 3 | 0.623457 ± 0.0106917 | 0.611111 | 0.62963 |
| KMeans | LM10 | estimated_k | 3 | 2.66667 ± 0.57735 | 2 | 3 |
| KMeans | LM10 | full_mapped_accuracy | 3 | 0.623457 ± 0.0106917 | 0.611111 | 0.62963 |
| KMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | LM10 | nmi | 3 | 0.485956 ± 0.0141568 | 0.475957 | 0.502155 |
| KMeans | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | LM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| KMeans | LM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| KMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| KMeans | LM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| KMeans | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | LM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| KMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | LM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| KMeans | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | MOM10 | acc | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| KMeans | MOM10 | ari | 3 | 0.646176 ± 0.227449 | 0.38354 | 0.777493 |
| KMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | covered_acc | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| KMeans | MOM10 | covered_mapped_accuracy | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| KMeans | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | MOM10 | full_mapped_accuracy | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| KMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | MOM10 | nmi | 3 | 0.693702 ± 0.165372 | 0.502747 | 0.78918 |
| KMeans | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | MOM5 | acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| KMeans | MOM5 | ari | 3 | 0.829518 ± 0.0525194 | 0.777493 | 0.882519 |
| KMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | covered_acc | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| KMeans | MOM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| KMeans | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | MOM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.0185185 | 0.925926 | 0.962963 |
| KMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | MOM5 | nmi | 3 | 0.836255 ± 0.0412375 | 0.78918 | 0.865998 |
| KMeans | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | NAIVE | acc | 3 | 0.919753 ± 0.0427667 | 0.87037 | 0.944444 |
| KMeans | NAIVE | ari | 3 | 0.765302 ± 0.109533 | 0.638824 | 0.828541 |
| KMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | covered_acc | 3 | 0.919753 ± 0.0427667 | 0.87037 | 0.944444 |
| KMeans | NAIVE | covered_mapped_accuracy | 3 | 0.919753 ± 0.0427667 | 0.87037 | 0.944444 |
| KMeans | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | NAIVE | full_mapped_accuracy | 3 | 0.919753 ± 0.0427667 | 0.87037 | 0.944444 |
| KMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| KMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| KMeans | NAIVE | nmi | 3 | 0.787951 ± 0.113684 | 0.65668 | 0.853586 |
| KMeans | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| KMeans | ORIGINAL | acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| KMeans | ORIGINAL | ari | 3 | 0.813643 ± 0.0308011 | 0.778225 | 0.834162 |
| KMeans | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| KMeans | ORIGINAL | covered_acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| KMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| KMeans | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| KMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| KMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| KMeans | ORIGINAL | nmi | 3 | 0.834427 ± 0.0166086 | 0.824112 | 0.853586 |
| KMeans | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | LM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | LM10 | acc | 3 | 0.814815 ± 0.164596 | 0.62963 | 0.944444 |
| MiniBatchKMeans | LM10 | ari | 3 | 0.619596 ± 0.222887 | 0.385788 | 0.82966 |
| MiniBatchKMeans | LM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | covered_acc | 3 | 0.814815 ± 0.164596 | 0.62963 | 0.944444 |
| MiniBatchKMeans | LM10 | covered_mapped_accuracy | 3 | 0.814815 ± 0.164596 | 0.62963 | 0.944444 |
| MiniBatchKMeans | LM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | LM10 | full_mapped_accuracy | 3 | 0.814815 ± 0.164596 | 0.62963 | 0.944444 |
| MiniBatchKMeans | LM10 | inertia | 3 | 1599.9 ± 96.9702 | 1504.26 | 1698.15 |
| MiniBatchKMeans | LM10 | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | LM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | LM10 | nmi | 3 | 0.670582 ± 0.161412 | 0.502155 | 0.82392 |
| MiniBatchKMeans | LM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | LM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | LM5 | acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| MiniBatchKMeans | LM5 | ari | 3 | 0.831531 ± 0.0935954 | 0.777493 | 0.939605 |
| MiniBatchKMeans | LM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | covered_acc | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| MiniBatchKMeans | LM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| MiniBatchKMeans | LM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | LM5 | full_mapped_accuracy | 3 | 0.944444 ± 0.032075 | 0.925926 | 0.981481 |
| MiniBatchKMeans | LM5 | inertia | 3 | 1182.38 ± 33.3549 | 1147.51 | 1213.98 |
| MiniBatchKMeans | LM5 | iterations | 3 | 26.3333 ± 10.6927 | 14 | 33 |
| MiniBatchKMeans | LM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | LM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | LM5 | nmi | 3 | 0.836982 ± 0.082795 | 0.78918 | 0.932585 |
| MiniBatchKMeans | LM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | MOM10 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | MOM10 | acc | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| MiniBatchKMeans | MOM10 | ari | 3 | 0.645953 ± 0.227835 | 0.382871 | 0.777493 |
| MiniBatchKMeans | MOM10 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | covered_acc | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| MiniBatchKMeans | MOM10 | covered_mapped_accuracy | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| MiniBatchKMeans | MOM10 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | MOM10 | full_mapped_accuracy | 3 | 0.833333 ± 0.160375 | 0.648148 | 0.925926 |
| MiniBatchKMeans | MOM10 | inertia | 3 | 1576.68 ± 111.029 | 1473.06 | 1693.87 |
| MiniBatchKMeans | MOM10 | iterations | 3 | 21.3333 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | MOM10 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM10 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | MOM10 | nmi | 3 | 0.690242 ± 0.171365 | 0.492366 | 0.78918 |
| MiniBatchKMeans | MOM10 | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | MOM5 | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | MOM5 | acc | 3 | 0.944444 ± 0 | 0.944444 | 0.944444 |
| MiniBatchKMeans | MOM5 | ari | 3 | 0.828666 ± 0.000216976 | 0.828541 | 0.828916 |
| MiniBatchKMeans | MOM5 | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | covered_acc | 3 | 0.944444 ± 0 | 0.944444 | 0.944444 |
| MiniBatchKMeans | MOM5 | covered_mapped_accuracy | 3 | 0.944444 ± 0 | 0.944444 | 0.944444 |
| MiniBatchKMeans | MOM5 | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | MOM5 | full_mapped_accuracy | 3 | 0.944444 ± 0 | 0.944444 | 0.944444 |
| MiniBatchKMeans | MOM5 | inertia | 3 | 1191.57 ± 29.3359 | 1158.75 | 1215.24 |
| MiniBatchKMeans | MOM5 | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | MOM5 | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | MOM5 | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | MOM5 | nmi | 3 | 0.843341 ± 0.0177461 | 0.822849 | 0.853586 |
| MiniBatchKMeans | MOM5 | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | NAIVE | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | NAIVE | acc | 3 | 0.839506 ± 0.181758 | 0.62963 | 0.944444 |
| MiniBatchKMeans | NAIVE | ari | 3 | 0.674055 ± 0.267577 | 0.365084 | 0.828541 |
| MiniBatchKMeans | NAIVE | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | covered_acc | 3 | 0.839506 ± 0.181758 | 0.62963 | 0.944444 |
| MiniBatchKMeans | NAIVE | covered_mapped_accuracy | 3 | 0.839506 ± 0.181758 | 0.62963 | 0.944444 |
| MiniBatchKMeans | NAIVE | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | NAIVE | full_mapped_accuracy | 3 | 0.839506 ± 0.181758 | 0.62963 | 0.944444 |
| MiniBatchKMeans | NAIVE | inertia | 3 | 1204.54 ± 53.8136 | 1157.05 | 1262.99 |
| MiniBatchKMeans | NAIVE | iterations | 3 | 18.6667 ± 6.4291 | 14 | 26 |
| MiniBatchKMeans | NAIVE | mechanism_active | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | NAIVE | mechanism_inactive_reason | 0 | NA ± 0 | NA | NA |
| MiniBatchKMeans | NAIVE | nmi | 3 | 0.729286 ± 0.215294 | 0.480686 | 0.853586 |
| MiniBatchKMeans | NAIVE | true_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | ORIGINAL | abstentions | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | ORIGINAL | acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| MiniBatchKMeans | ORIGINAL | ari | 3 | 0.813643 ± 0.0308011 | 0.778225 | 0.834162 |
| MiniBatchKMeans | ORIGINAL | comparison_eligible | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | configuration_comparable | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | coverage | 3 | 1 ± 0 | 1 | 1 |
| MiniBatchKMeans | ORIGINAL | covered_acc | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| MiniBatchKMeans | ORIGINAL | covered_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| MiniBatchKMeans | ORIGINAL | estimated_k | 3 | 3 ± 0 | 3 | 3 |
| MiniBatchKMeans | ORIGINAL | full_mapped_accuracy | 3 | 0.938272 ± 0.0106917 | 0.925926 | 0.944444 |
| MiniBatchKMeans | ORIGINAL | inertia | 3 | 876.118 ± 11.9901 | 863.072 | 886.655 |
| MiniBatchKMeans | ORIGINAL | iterations | 3 | 17.3333 ± 4.16333 | 14 | 22 |
| MiniBatchKMeans | ORIGINAL | mechanism_active | 3 | 0 ± 0 | 0 | 0 |
| MiniBatchKMeans | ORIGINAL | nmi | 3 | 0.834427 ± 0.0166086 | 0.824112 | 0.853586 |
| MiniBatchKMeans | ORIGINAL | true_k | 3 | 3 ± 0 | 3 | 3 |

## Protocol and caveats

- This is a fresh 144-observation run; earlier v1/v2/v3 and GaussianMixture records remain unchanged.
- Held-out labels enter only the evaluator. Full mapped accuracy uses evaluation-set Hungarian assignment and is a post-hoc score, not a learner signal or validation-fixed mapping.
- All methods are static/batch clustering; prequential performance is explicitly not applicable, not missing.
- Coverage and full mapped accuracy are mandatory and use the full held-out denominator; ARI/NMI supplement them.
- Known class count is fixed from the declared dataset task. No test metric is used for selection or tuning.
- Limitation: Only Wine and Optdigits and three seeds are used; no confirmatory inference.
- Limitation: Evaluation-set Hungarian mapping is optimistic and not directly interchangeable with a causal prequential mapping.
- Limitation: Interventions are pooled train-fitted higher-order feature additions, not canonical published method adaptations.
- Limitation: Held-out split and task class count are known by protocol; this is not open-world class discovery.
- No result here is a publication-grade or confirmatory claim. The dataset scope is limited, and the run matrix has only three seeds per cell.
- The full raw run records include unique IDs, applicability, activation receipts, config/data/evaluator/output hashes, and source/environment provenance. Dataset source-file receipts are included when the run uses downloaded files.

## Artifact hashes

- Raw result: `results/clustering_discovery_reporting_v1/protocol_runs.json`
- Raw SHA-256: `7751763c2e3d867953f8537c68b9cc1f248017fb8a7fdf8ae6dcd45b097dbb35`
- Summary source: `scripts/summarize_real_data_protocol.py` (SHA-256 `4ec0148338fa3aee9f0874050e599613a8370ccde0057bd4c2c37cc61677df25`).
