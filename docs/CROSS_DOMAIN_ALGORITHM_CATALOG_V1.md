# Cross-domain algorithm catalog v1

The machine-readable candidate catalog is
[`experiments/cross_domain_algorithm_catalog_v1.json`](../experiments/cross_domain_algorithm_catalog_v1.json).
Regenerate it with `python experiments/build_algorithm_catalog_v1.py`.

## Scope and status

This first-pass index now names **66 candidate methods across 10 domains**. It is a
bounded working catalog, not a claim that every machine-learning algorithm has
been enumerated. It is separate from `experiments/research_families.json`, whose
141 rows are research scenarios rather than reference algorithms.

Nine methods have adapters in the executed synthetic pilot: KMeans, PCA,
FastICA, Isolation Forest, Local Outlier Factor novelty detection, a window
statistic shift detector, KernelDensity, MLPClassifier, and a small PyTorch
autoencoder. They were run for three generated-data seeds with ORIGINAL, LM5,
LM10, MOM5, and MOM10 observations where the pilot contract applied. This is
implementation and synthetic pilot evidence only; it does not reproduce the
published methods broadly or establish performance on external domains.

A second, shared-protocol pilot executes eight methods across six task families
with ORIGINAL, LM5, LM10, MOM5, MOM10, and NAIVE variants for three seeds. It
reuses seven methods from the legacy pilot and adds a separately catalogued
MLPRegressor autoencoder. Per-method status and the protocol manifest hash are
in the JSON catalog. The complete run report and seed-level statistics are in
[`docs/evidence/cross-family-lm-v4/REPORT.md`](evidence/cross-family-lm-v4/REPORT.md).

The machine catalog now has a further controlled synthetic change-detection
pilot for River Page-Hinkley and ADWIN (36 variant observations: two detectors,
six variants, three seeds). The reference detectors are unchanged; moment
variants replace only the causal scalar score supplied to them. Page-Hinkley
detected the shift in 1/3 ORIGINAL seeds and 0/3 LM5/LM10 seeds; MOM5/MOM10
detected 3/3 but also raised pre-change alarms. ADWIN detected no shift for any
variant in this short stream. This is a negative/mixed result, with one shift
type, three seeds, fixed detector parameters that were not calibrated to equal
false-alarm rates, and no real time-series or downstream adaptation evidence.
See [`docs/evidence/river-change-v1/REPORT.md`](evidence/river-change-v1/REPORT.md).

A second, pinned real-series pilot evaluates unchanged River Page-Hinkley and
ADWIN detectors on two NAB realKnownCause temperature series. Six score variants
(ORIGINAL, LM5, LM10, MOM5, MOM10, NAIVE) produce 24 dataset/method/variant
observations. Parameters are calibrated on a label-free pre-event prefix with a
one-alarm budget. These are NAB anomaly-window outcomes, not verified process
change points; the pilot has one deterministic temporal split, only six labeled
events, and no downstream adaptation utility. The machine-temperature CSV has
one out-of-order timestamp, whose original row order is preserved and recorded.
See [`docs/evidence/nab-real-series-v1/REPORT.md`](evidence/nab-real-series-v1/REPORT.md).

The real-data v3 pilot adds MiniBatchKMeans and Birch on Wine and Optdigits,
with three seeds and six variants (324 total observations across all nine
methods). Clustering uses the predeclared class count and scores held-out ARI;
labels remain evaluator-only. Outcomes vary by dataset: LM10 MiniBatchKMeans
ARI is competitive on Optdigits but much lower on Wine, and Birch ORIGINAL
leads its variants in both datasets in this small pilot. No tuning or
confirmatory inference was performed. See
[`docs/evidence/cross-family-real-v3/REPORT.md`](evidence/cross-family-real-v3/REPORT.md).

The Ward agglomerative pilot adds 36 variant observations over Wine and the
official Optdigits training partition, with three seeds and all six controls.
Because Ward has no `predict` API, it clusters each full unlabeled sample and
the evaluator scores those same rows after assignments are fixed. Coverage,
full and covered mapped accuracy, ARI/NMI, activation, comparability, and
explicit prequential N/A are reported. This is transductive exploratory
evidence; the moment variants augment feature geometry and do not replace
Ward's objective. See
[`docs/evidence/agglomerative-real-v1/REPORT.md`](evidence/agglomerative-real-v1/REPORT.md).

A separate, fresh four-method clustering report pass records the discovery
metrics previously absent from the v1/v2/v3 clustering pilot records:
coverage, full and covered mapped accuracy, ARI, NMI, activation, configuration
comparability, and explicit prequential N/A for static batch evaluation. The
Hungarian mapping is fitted post hoc on the held-out evaluator labels, so the
mapped accuracy is optimistic and must not be confused with a causal online
score. It covers KMeans, MiniBatchKMeans, GaussianMixture, and Birch on both
datasets and all three seeds (144 observations). See
[`docs/evidence/clustering-discovery-reporting-v1/REPORT.md`](evidence/clustering-discovery-reporting-v1/REPORT.md).

DBSCAN (CL-06) now has a separate real-data exploratory pilot. The named
scikit-learn estimator is fitted on training features with a label-free
training-only fifth-neighbor epsilon rule; a declared nearest-core extension
assigns held-out samples or abstains. Noise coverage, full mapped accuracy,
covered accuracy, ARI/NMI, activation, and configuration comparability are
recorded in [the v1 report](evidence/dbscan-real-v1/REPORT.md). All 36 fits
produced one training cluster with zero held-out ARI/NMI; this negative result
is retained. The nearest-core rule is an adapter and is not part of the sklearn
DBSCAN API. CL-06 is no longer counted among the planned contracts.

The original method reference is Ester, Kriegel, Sander, and Xu, “A
Density-Based Algorithm for Discovering Clusters in Large Spatial Databases
with Noise,” KDD 1996 ([paper](https://cdn.aaai.org/KDD/1996/KDD96-037.pdf));
the executed reference software is scikit-learn DBSCAN.

The separately versioned DBSCAN v2 follow-up replaces only the failed epsilon
calibration with a fixed nine-quantile search, selecting by training-only
non-noise silhouette multiplied by training coverage; candidates with fewer
than two clusters are ineligible. The 36-cell Wine/Optdigits pilot produced
nondegenerate training clusters without fallback in every cell. Held-out
results remain mixed: on Optdigits LM5 exactly matches ORIGINAL, while LM10
has higher mean ARI (0.633 vs 0.576) but lower coverage (0.488 vs 0.557) and
full mapped accuracy (0.237 vs 0.262). On Wine, ORIGINAL has higher ARI/NMI
than both L-moment variants. The selection criterion was label-free, but three
seeds and two small datasets do not support confirmatory conclusions. See
[`docs/evidence/dbscan-real-v2/REPORT.md`](evidence/dbscan-real-v2/REPORT.md);
v1 remains preserved as the failed calibration result.

The normal-only anomaly pilot adds proper novelty-detection runs for
IsolationForest, LocalOutlierFactor, OneClassSVM, and EllipticEnvelope (144
observations across two datasets, three seeds, and six variants). Training
uses only the predeclared non-anomaly-class rows; labels are used by the
protocol to select those rows and remain outside the detector. Results are
exploratory and use synthetic anomaly semantics (one held-out class against
the rest). EllipticEnvelope emitted non-full-rank covariance warnings in all
18 Optdigits method/seed/variant cells; those warnings are recorded per cell.
The first attempt is retained as superseded because its stderr warnings were
not assigned to specific observations. See
[`docs/evidence/normal-only-anomaly-real-v2/REPORT.md`](evidence/normal-only-anomaly-real-v2/REPORT.md)
and the v1 [superseded attempt](evidence/normal-only-anomaly-real-v1/REPORT.md).

K-medoids PAM (CL-11) now has a separate custom BUILD + exhaustive SWAP
implementation and a real-data exploratory comparison on Wine and Optdigits,
with three train/test split seeds and all six variants (36 observations). The
method minimizes the Euclidean sum-of-dissimilarities objective with observed
samples as medoids; variants only alter train-fitted feature geometry. This
implementation follows the published PAM procedure but does not reproduce the
authors' original software; the source method is Kaufman and Rousseeuw's
[PAM chapter](https://doi.org/10.1002/9780470316801.ch2). ORIGINAL leads LM5/LM10 on Wine by a small mean ARI
margin; on Optdigits the L-moment variants match ORIGINAL in this pilot, while
MOM5 has a slightly higher mean. These results are descriptive, with three
splits and no tuning or confirmatory inference. The catalog uses v3, whose
BUILD/SWAP tie order follows the pinned upstream source. All 36 v2/v3 output
hashes match, so this correction left pilot outputs and metrics unchanged. The
upstream package itself could not be executed in the temporary environment; an
independent definition-level reference test checks the implementation. See
[`docs/evidence/kmedoids-pam-real-v3/REPORT.md`](evidence/kmedoids-pam-real-v3/REPORT.md)
and the [v2 conformance audit](evidence/kmedoids-pam-real-v2/REPORT.md).
The earlier v1 execution remains excluded because it ran from an uncommitted
worktree; its exact source snapshot is retained in the [v1 attempt audit](evidence/kmedoids-pam-real-v1/ATTEMPT_AUDIT.md).

CLARA (CL-12) is now represented as its own sampled-medoid method, not as a
PAM alias. Each of five deterministic samples is fitted with the repository's
PAM implementation; the resulting medoid sets are compared by total nearest-
medoid Euclidean cost across all training rows. A two-dataset, three-split
pilot records all six variants (36 cells). This is a custom implementation
and exploratory evidence; it is not a reproduction of an upstream package.
See [`docs/evidence/clara-real-v1/REPORT.md`](evidence/clara-real-v1/REPORT.md).

CLARANS (CL-13) has an independent randomized-neighbor implementation. Each
local search starts from random medoids and samples one-medoid/one-nonmedoid
neighbors; the best of two local minima is returned. The exploratory
Wine/Optdigits run uses six variants and three splits (36 cells), with the
paper-recommended 250-neighbor cap for these input sizes. Results are mixed
and favor the ordinary MOM controls over ORIGINAL on these datasets; the LM
variants are close to ORIGINAL on Wine and modestly above it on Optdigits.
This small untuned pilot is not confirmatory. The method follows Ng and Han's
[original CLARANS paper](https://www2.cs.sfu.ca/CourseCentral/459/han/papers/ng94.pdf)
but uses a custom implementation. See
[`docs/evidence/clarans-real-v1/REPORT.md`](evidence/clarans-real-v1/REPORT.md).

Fuzzy C-means (CL-14) preserves the fuzzy squared-error objective and
alternating membership/weighted-centroid updates, with the same six variants
over Wine and Optdigits (36 cells). All fits met the numerical stopping
criterion. However, every Optdigits fit collapsed to nearly uniform
memberships (partition coefficient 0.1; entropy log 10), so the emitted
argmax labels are not meaningful ten-cluster solutions. The report retains
these outputs as a failure case, not successful clustering evidence. The
implementation follows the standard formulation in Bezdek's
[*Pattern Recognition with Fuzzy Objective Function Algorithms*](https://doi.org/10.1007/978-1-4757-0450-1)
but is custom code. See
[`docs/evidence/fuzzy-cmeans-real-v1/REPORT.md`](evidence/fuzzy-cmeans-real-v1/REPORT.md).
A matched five-initialization follow-up selected only by training objective;
it did not resolve the Optdigits collapse. The failed initial report attempt
and the corrected run are both preserved. See the
[`multi-start report`](evidence/fuzzy-cmeans-multistart-real-v1/REPORT.md).

Fuzzy C-means++ (CL-15) is separately cataloged because K-means++ sample
seeding changes the FCM initialization algorithm. Its Wine/Optdigits pilot has
three splits and all six variants (36 cells). K-means++ seeding also failed to
resolve the Optdigits near-uniform memberships; the mean hard-label estimate
remained well below ten clusters. This is a negative result for the tested
initialization and data representation, not a reproduction of Stetco et al.'s
original software. See the
[`Fuzzy C-means++ report`](evidence/fuzzy-cmeans-pp-real-v1/REPORT.md).

The remaining 44 rows are candidate adapter contracts. Their reference API
identifies the intended original baseline; it does not assert that the
dependency is installed, pinned, or validated in this repository. Before an
adapter is implemented, pin the dependency and method version, record the
reference configuration and split, and add a behavioral check against that
reference implementation.

The real-data protocol v2 adds a separate exploratory execution record for
seven methods across UCI Wine and official UCI Optdigits, three seeds, and six
variants (252 observations). It ran on CPU. The Digits training side uses 800
target-independent rows from the official training partition and retains the
official test partition. The adapter uses generic pooled higher-order features
or a KDE bandwidth wrapper; it is not a canonical published L-moment
adaptation. Nine FastICA observations did not converge and nine MLP fits hit
their iteration limit; these flags remain in the run records. The earlier
unbounded-feature v1 real-data run is retained but superseded. See
[`docs/evidence/cross-family-real-v2/REPORT.md`](evidence/cross-family-real-v2/REPORT.md)
and its raw result and manifest.

GaussianMixture (CL-03) now has a separate full-covariance scikit-learn real-data
adapter and a matched six-variant run over Wine and Optdigits (36 observations).
All fits converged. The outcome is dataset-dependent: the ORIGINAL reference
outperformed LM5/LM10 on Wine, while LM10 exceeded ORIGINAL on Optdigits. The
seed count is three and no tuning or confirmatory inference was performed; see
[`docs/evidence/gmm-real-v1/REPORT.md`](evidence/gmm-real-v1/REPORT.md).

## Applicability contract

Each method has an explicit LM5, LM10, MOM5, MOM10, and NAIVE classification.
The permitted classes are:

- `core`: moments define the principal statistic or fitted representation.
- `augment`: moments add train-fitted features or an auxiliary objective while
  the original algorithm remains present.
- `wrapper`: moments gate, calibrate, select, or route an unchanged baseline.
- `control`: ordinary moments or a declared naive analogue used as a control.
- `not_applicable`: no defensible intervention for the method/input contract;
  the row gives a reason and condition.

Applicability is conditional on the input. For example, graph-only Louvain and
Leiden have no numeric observation vectors to summarize, while graph methods
with numeric node features can support an explicitly scoped feature adapter.
The catalog therefore does not force every method to run every variant.

## Next implementation gates

1. Review the 43 planned contracts and prioritize a small, diverse set without
   changing the declared method semantics.
2. Pin and validate each original reference before adding LM adapters.
3. Add adapters only where the applicability contract permits them, with
   ORIGINAL, LM5, LM10, MOM5, MOM10, and NAIVE where meaningful.
4. Store run configs, seeds, source/data fingerprints, mechanism-activation
   receipts, and result hashes in the ledger. Keep large arrays and checkpoints
   in the documented external artifact path.
5. Expand beyond the synthetic pilot only after matched data splits, tuning
   budgets, resource accounting, and multi-seed validation are in place.

The catalog can grow additively. A planned row is not evidence of an adapter,
test, smoke run, full execution, or empirical result.

Large checkpoints, feature caches, and intermediate arrays follow the
[artifact storage policy](ARTIFACT_STORAGE_POLICY.md); compact metrics,
manifests, checksums, and reports remain reviewable in Git. The historical
STL-10 snapshot is preserved in its existing commit and is not rewritten by
this policy.

## Shared adapter record contract

`lmoment_lifelong.benchmark_protocol.run_adapter` now provides the common
execution/result envelope. It content-hashes nested NumPy inputs (dtype, shape,
and bytes), hashes the canonical configuration, derives stable variant run
IDs, records source revision and per-variant applicability, requires finite
metrics and explicit mechanism activation/reasons, and emits a reasoned
`not_applicable` row without invoking that variant. Adapter-specific code must
still implement the reference method faithfully, define its data-access
boundary, and compute task-specific metrics. The interface tests are not
evidence that all 62 methods have adapters; 44 remain planned.

The first adapter using this shared contract has also executed: KMeans with
ORIGINAL, LM5, LM10, MOM5, MOM10, and NAIVE on three synthetic seeds. Its run
ledger and limits are documented in
[`docs/evidence/cross-family-lm-v2/REPORT.md`](evidence/cross-family-lm-v2/REPORT.md).
This adds an end-to-end example, not broad or external-domain validation.
