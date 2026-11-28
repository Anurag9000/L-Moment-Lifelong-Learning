# LM5/LM10 Research Audit and Execution Contract (2026-11-28)

## Frozen evidence boundary

The restored `results/` tree is immutable historical evidence at snapshot
commit `20c4747641821bc904cebdc9775b3c6023e54df4`. Its 27,736 tracked blobs
are inventoried with blob IDs and SHA-256 hashes in
[`docs/evidence/results-20c4747/artifact_manifest.jsonl`](evidence/results-20c4747/artifact_manifest.jsonl).
The manifest generator and exact scope are described in the adjacent snapshot
metadata and limitations record. New audit outputs must use a new versioned
directory and must never rewrite those historical files.

## Reporting requirements

Every discovery evaluation must report coverage, full mapped accuracy (all
examples in the denominator, including abstentions), covered-only accuracy,
ARI and NMI over the emitted assignments, and the prediction/mapping protocol.
Streaming discovery additionally reports prequential metrics from IDs emitted
before observing the current item. The evaluator mapping may use only labels
revealed on earlier timesteps; final alias tables and future labels cannot
rewrite prior predictions. Batch and static methods mark prequential metrics
`not_applicable` with a reason. Reports also carry `mechanism_active`, a
machine-readable reason when false, `configuration_comparable`, and a list of
scientifically relevant configuration differences.

The repaired online metric is implemented in `metrics.prequential_cluster_scores`.
The current focused tests establish prior-label-only mapping and abstention
accounting. Historical O-E02/O-E05 and O-E14 saved prequential numbers were
computed after full-stream alias canonicalization and therefore are
retrospective; retain them as archived values, but do not cite them as genuine
online mapped accuracy. O-E02/O-E05 have sufficient cached feature inputs to
replay emissions in an audit run. O-E14's excluded learned checkpoint prevents
an exact replay from the committed artifacts. A-E02/A-E05 contain train-stream
emissions; they are not held-out test-stream prequential evidence.

The frozen-result audit now records per-variant coverage, full mapped accuracy,
covered accuracy, ARI/NMI where assignments are recoverable, mechanism status,
configuration differences, and true prequential evidence. Its O-E02/O-E05
causal replay and per-result hashes are in
[`docs/evidence/stl10-reporting-v1/REPORT.md`](evidence/stl10-reporting-v1/REPORT.md).
For future streaming E02/E05 runs, `discovery_report` now accepts the validation
fitted ID mapping, and both the suite and advanced feature adapter serialize a
`discovery_reporting` contract into result and paired comparison artifacts.
Mechanism activation is counted from actual supported group-statistic
comparisons; selecting an LM variant alone does not count as activation. These
changes cover the implemented E02/E05 streaming adapters; the other planned
families still need their own applicable metric and activation adapters.

The best-vs-best STL-10 report is an independently tuned systems comparison,
not a mechanism-isolation comparison. Its per-track configurations differ on
O-E01, O-E03, O-E04, O-E05, O-E07, O-E09, O-E12, O-E13, O-E14, A-E01, A-E05,
A-E09 and A-E10. Report those as configuration-incomparable for causal claims.
O-E12 has no growth activation (`change_alarm=false`, `growth_accepted=false`,
`parameters_added=0`), so it cannot establish an L-moment-triggered growth
benefit. O-E01's saved 10 positive/90 negative pairs yield AUC 1.0 for both
methods; the larger ratio does not improve ranking discrimination on that set.
These flags contextualize historical results; no historical score is changed.

## Exact LM5/LM10 engine

`statistics.lmoments(x, order=5|10)` computes unbiased sample L-moments from
probability-weighted moments with finite-sample combinatorial weights. The
definition-level tests compare the result to the expected order-r L-statistic
over every r-subset on small samples. This establishes estimator correctness
for those test cases; it does not establish numerical stability for every
large-scale or adversarial input distribution. Higher-order ratios remain
sample-hungry and must carry support/reliability diagnostics. A method is not
automatically an LM10 method merely because it can consume ten statistics:
each adapter must state which moments influence its fitted model or decision.

## Applicability and algorithm-family coverage

Classify each adapter per method as `core`, `augment`, `wrapper`, `control`, or
`not_applicable`, with a short rationale. `core` means moments define the
method's main representation/objective; `augment` means they add features or
regularization while the reference method remains intact; `wrapper` means
they gate, route, or select an otherwise faithful method; `control` covers
ordinary moments, quantiles, random features, and naive moment replacement.
Use `not_applicable` where order statistics have no defensible role (for
example, PCA eigenvectors are determined by second-order covariance unless a
separately declared robust/weighted variant is being evaluated).

The first cross-family matrix should include: K-means and Gaussian mixtures
(clustering), PCA and FastICA (representation), Isolation Forest and LOF
(anomaly detection), Page-Hinkley and ADWIN (change detection), KDE and
Gaussian KDE (density estimation), plus a small MLP and autoencoder (deep
learning). For each family, preserve the upstream/reference implementation
and expose adapters with fixed data splits, seeds, preprocessing, budgets,
and metric protocols. Run ORIGINAL, LM5, LM10, ordinary-MOM5/MOM10 and a
declared naive control only where the intervention is meaningful. Record
inapplicable cells rather than forcing a moment-based modification. This
catalog is a staged scope, not a completed benchmark. The first synthetic
cross-family pilot has now executed nine methods in six task families for
three seeds. The first catalog snapshot named 60 candidate algorithms over
10 domains; an additive MLPRegressor autoencoder entry now brings it to 61.
The legacy ledger still records nine v1 pilot methods and 51 planned adapters. See
[`docs/CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md`](CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md)
and its JSON ledger. The 51 planned rows are not implemented reference
adapters, and the synthetic pilot is not external-domain validation.

A second, shared-protocol pilot now covers eight methods in six task families
with ORIGINAL, LM5, LM10, MOM5, MOM10, and NAIVE variants over three seeds
(144 run records). It uses separated learner/evaluator inputs and binds each
record to source, configuration, data, evaluator, and output hashes. See the
[v2 protocol report](evidence/cross-family-lm-v4/REPORT.md). This improves
execution and provenance coverage; it remains synthetic exploratory evidence.

## Scalable artifact policy

Keep source, adapter configs, small aggregate tables, provenance manifests,
checksums, and concise logs in Git. Place large arrays, embeddings, model
checkpoints, and per-example traces in a versioned external artifact store or
Git LFS, selected before launching a campaign. Each artifact record must bind
the immutable run ID, source commit, config hash, data/split fingerprint,
seed, software/hardware metadata, URI, byte size, and SHA-256. Verify downloaded
content against the hash before analysis. Never force-push or rewrite the
existing Git history to remove old tracked results; migrate future large
outputs additively, and keep a lightweight pointer/manifest commit in Git.
If a result is missing its checkpoint or data dependency, mark exact
reproducibility unavailable rather than implying the checksum restores it.

## Evidence labels

Implementation, unit tests, static audit, smoke execution, full experiment,
and empirical validation are separate statuses. Exact unbiased ordinary and
one-trimmed order-5/order-10 estimators now match definition-level subset
references in focused tests. The protocol-backed synthetic pilot executed
eight methods across six task families for three seeds and six variants (144
variant records). It is not a broad real-data benchmark or confirmatory
result. The 60-method catalog, 45-family minimum research census, and
141-entry plan remain incomplete. Do not report historical STL-10 or
synthetic pilot outcomes as evidence for general LM5/LM10 performance.

## Additive progress after the initial audit

The real-data protocol v2 executed seven methods on Wine and official UCI
Optdigits (252 observations). A separate GaussianMixture adapter adds 36
matched observations on those datasets. These are CPU exploratory pilots, not
confirmatory results. GaussianMixture outcomes differ by dataset; the report
retains every seed and convergence receipt. FastICA and MLP iteration warnings
remain explicit in the seven-method run. The earlier unbounded real-data pilot
is retained as superseded evidence, including its numerical failure mode.

The algorithm catalog still names 61 methods. Page-Hinkley and ADWIN now have
unchanged River reference implementations and exploratory synthetic-stream
adapters, bringing the distinct methods with at least one recorded adapter to
13 and the catalog's planned rows to 48. Their 36 observations cover one
equal-mean/equal-variance shape shift and three seeds. Page-Hinkley ORIGINAL
detected one seed; LM5 and LM10 detected none. MOM5/MOM10 detected all three
seeds but raised alarms before the change, while ADWIN detected none for any
variant. Parameters were not calibrated to matched false-alarm rates. This is
negative/mixed synthetic evidence, not real-time-series validation. The
separate 141 research-family ledger remains incomplete. See the
[`cross-family-real-v2`](evidence/cross-family-real-v2/REPORT.md),
[`gmm-real-v1`](evidence/gmm-real-v1/REPORT.md),
[`river-change-v1`](evidence/river-change-v1/REPORT.md), and updated
[`catalog`](CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md).

## Progress after River pilot

The v3 real-data protocol added MiniBatchKMeans and Birch on Wine and Optdigits:
nine methods, two datasets, three seeds, and six variants (324 observations).
The unchanged scikit-learn references predict held-out rows; known dataset
class counts set K, and held-out labels are used only for ARI. Results are
dataset-dependent. MiniBatchKMeans LM10 is competitive on Optdigits and lower
on Wine; Birch ORIGINAL leads its variants on both datasets. This is a small,
untuned exploratory run; FastICA non-convergence and MLP iteration-limit
warnings recur in nine observations each. The catalog now has 46 planned rows.
See [`cross-family-real-v3`](evidence/cross-family-real-v3/REPORT.md).

## Discovery metric completeness pass

A fresh 144-observation static clustering run now reports coverage, full
Hungarian mapped accuracy, covered mapped accuracy, ARI, and NMI for KMeans,
MiniBatchKMeans, GaussianMixture, and Birch across Wine and Optdigits with
three seeds and six variants. It also records mechanism activity,
configuration comparability, and explicit prequential N/A. The mapping is
fitted post hoc on held-out evaluator labels; therefore mapped accuracy is
optimistic and is not comparable to causal prequential mapping. The older
v1/v2/v3 results remain frozen and unchanged. See
[`clustering-discovery-reporting-v1`](evidence/clustering-discovery-reporting-v1/REPORT.md).

## Normal-only anomaly benchmark

The warning-audited anomaly v2 executed IsolationForest, LocalOutlierFactor,
OneClassSVM, and EllipticEnvelope with ORIGINAL, LM5, LM10, MOM5, MOM10, and
NAIVE (144 observations). Detectors were fitted only on normal training
features; the protocol used target class IDs to construct that normal-only
training set, and the detector API received features without labels. On Wine,
all four ORIGINAL mean ROC AUC scores exceeded both LM5 and LM10; on Optdigits,
LM10 improved over ORIGINAL for LocalOutlierFactor but declined for the other
three detectors. These labels define held-out class-versus-rest anomalies,
not naturally occurring anomalies. EllipticEnvelope emitted the non-full-rank
covariance warning for all 18 Optdigits observations, captured per run. Its v1
predecessor is retained but superseded because warnings were not attributable
to individual records. The catalog now has 44 planned adapters. See
[`normal-only-anomaly-real-v2`](evidence/normal-only-anomaly-real-v2/REPORT.md)
and its [superseded v1 report](evidence/normal-only-anomaly-real-v1/REPORT.md).

## Real-series anomaly-window pilot

The pinned NAB pilot ran Page-Hinkley and ADWIN across two realKnownCause
temperature series with six score variants (24 observations). It uses fixed
initial references, chronological non-overlapping blocks, and a label-free
pre-event calibration prefix capped at one calibration alarm. The machine
temperature source contains one out-of-order timestamp at row 10149; original
row order is retained for causal processing and the anomaly is recorded in the
manifest. Results are exploratory anomaly-window detection, not verified
process-change detection. There is one deterministic temporal split, six
annotated events, and no downstream task utility. See
[`nab-real-series-v1`](evidence/nab-real-series-v1/REPORT.md).

## Classical medoid clustering extension

Added a deterministic PAM BUILD + exhaustive SWAP implementation and a
committed-source real-data pilot on Wine and Optdigits (three split seeds, six
variants, 36 observations). This is a custom implementation of the published
procedure, not a reproduction of the original software. LM5/LM10 matched the
ORIGINAL mean held-out ARI on Optdigits (0.5825); MOM5 was slightly higher
(0.5874). On Wine, ORIGINAL was slightly higher than LM5/LM10 (0.7677 vs.
0.7658/0.7648); MOM5 and MOM10 were higher (0.7813/0.7828). These small-sample
descriptive means do not establish a general benefit. The v3 implementation
matches upstream BUILD/SWAP tie order and independent definition-level tests;
all 36 v2/v3 output hashes match. The upstream package itself was not run due
to a failed temporary SciPy/Cython build. The v2 run is retained as superseded
tie-order evidence; only v3 is counted. The first uncommitted v1 execution is
also preserved with an exact source snapshot and marked non-authoritative. The
census has 62 methods and 44 planned adapters. See
[`kmedoids-pam-real-v3`](evidence/kmedoids-pam-real-v3/REPORT.md), the
[`v2 conformance audit`](evidence/kmedoids-pam-real-v2/REPORT.md), and the
[`v1 attempt audit`](evidence/kmedoids-pam-real-v1/ATTEMPT_AUDIT.md).
