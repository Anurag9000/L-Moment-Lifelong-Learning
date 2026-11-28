# Implementation and evidence ledger

This is a **truthful capability ledger**. A module's existence does not imply its entire research track is implemented or experimentally validated.

| Capability | State | What works | Still required |
|---|---|---|---|
| E01 exact L-moments | Implemented/tested locally | Unbiased PWM estimators, genuine symmetric trimmed estimates, projections, group differences, permutation test | Analytical reference suite expansion, fitting families, calibrated sequential inference; rank-conditioned L-comoment tensor and experimental compactor now available |
| E01 streaming | Prototype tested | Bounded deterministic reservoir, restored RNG state | Quantile compactor approximation added; still requires error characterization, uncertainty propagation and throughput benchmarks |
| E02 fully unsupervised | Prototype tested | Online sample assignment/provisional engrams; synthetic stream evaluation | Better unknown-K clustering, independent validation, ImageNet baseline reproduction |
| E03 NCD/GCD | Prototype tested | Group refinement proposals, L-moment pseudo-label weights, optional feature-head training | Official GCD/NCD method reproduction, full mixed labeled/unlabeled training loop, representation objectives |
| E04 continual GCD | Prototype tested | L-moment candidate-to-historical class group comparison | Multi-stage C-GCD trainable loop, old/new retention, published baselines |
| E05 on-the-fly discovery | Prototype tested | Predict-before-observe, provisional memory, recurrence through dormant retrieval | Full Bayesian birth-or-assign and defer policy, calibration, false-birth-versus-latency curves |
| E06 structural engrams | Prototype tested | Transactional birth/merge/split/reconsolidate/rollback, memory history | Correct held-out statistical split/merge selection, hierarchical semantic identity, bounded history, full resource measurement |
| E07 robust discovery | Heuristic prototype | Proper trimmed L-moments, semantic/appearance decision rule | Class/domain shift datasets and continual domain-mode adaptation |
| E11 task-free CL | Prototype tested | L-moment rolling monitor, per-comparison null threshold, historical router and deterministic policy | Sequential lifetime false alarm calibration, neural adaptation loop and ODDL/MMD/ADWIN comparison |
| E12 neural growth | Prototype tested | Torch function-preserving additive width, matched-step validation, predictive-entropy L-moments | Full CL stream trainer, ADP variants, official BGD reference regression, adapter/FFN expansion |
| ImageNet-100/1K empirical runs | NOT RUN | NPZ import, image-folder extraction with optional Transformers model, NPY memmap provenance | Dataset and checkpoint access, real manifests, GPU execution and performance validation |
| Published baseline reproductions | NOT DONE | Baseline interfaces and simple sklearn controls | Implement/pin original paper code and verify protocol |
| GPU-scale training | NOT RUN | Optional torch and CUDA auto-device for feature-head training; synthetic sweep generator and immutable JSON results | Hardware-equipped execution, full multi-stage trainers, runtime evidence |

## Local validation

26 local tests (including multivariate L-comoments, sketch approximation, differentiable L-moment gradients, manifest generation and deterministic sweeps) and `python -m lmoment_lifelong.cli --study all` were executed with `PYTHONPATH=src`. Results from these synthetic smoke tests only demonstrate that code paths execute; no ImageNet findings or superiority claims are supported.

## Known scientific limitations

- Four L-moments do not uniquely identify arbitrary probability distributions.
- L-moments over an assembly require multiple observations; no singleton class distribution.
- Bootstrap group discrepancy is not a p-value without an explicit valid null construction.
- Data-dependent split candidates require independent validation to claim calibrated tests.
- For encoder drift, historical signatures in old embedding coordinates are not directly comparable without a frozen observer or alignment.
- Memory split from a reservoir cannot reconstruct statistics for unseen historical samples; retain provenance and report approximations.
- Exact memory accounting requires counting Python objects, history, optimizer/model tensors and storage metadata, beyond the array-only estimator.
- An independent implementation of original-paper mean-field BGD updates is included and unit tested; it has not yet been regression-matched with the authors' official optimizer or evaluated as a CL benchmark. Calculating L-moments of MC predictive entropy is a separate proposed extension, not BGD itself.
- Synthetic prototypes are not strong enough to support publication claims.

## Next implementation jobs

1. Add authoritative ImageNet synset manifest and DINOv2 extraction with checkpoint/pretraining logging.
2. Calibrate group discrepancy and online false-alarm procedures with genuinely independent null evidence.
3. Implement a bounded quantile sketch and evaluate L-moment approximation error.
4. Integrate official NCD/GCD/C-GCD/OCD baseline training and benchmark metrics.
5. Upgrade provisional birth from single-point prototype growth to robust candidate-group formation.
6. Implement independent split/merge validation, complete rollback and deep bytes accounting.
7. Add exact-domain and long-tail stream generators using real visual data.
8. Build an actual task-free neural training/evaluation loop and integrate approved historical adapters.
9. Port, test and verify ADP growth families and the original BGD update from source references.
10. Execute staged multi-seed experiments; store results and negatives with provenance.

## Executed research pilot

A five-seed distribution-shape power study with n=64 and matched population mean/variance was executed and stored as `results/synthetic_shape_power.json`. L-moment shape rejection rates were 0.804 on standardized Gamma, 0.238 on standardized Student-t df5, and 0.134 on bimodal mixture; ordinary skew/kurt scores gave 0.540, 0.430, and 0.090. See `docs/SYNTHETIC_RESULTS.md` for the experimental design, null false-alarm rates, limits and reproduction. This is **not** an ImageNet/CL benchmark.

## CIFAR-10 reference layer (additional, not research closure)

A separately documented `lmoment-cifar10` runner supplies baseline and L-moment reference variants for E01--E14 on actual CIFAR-10 images, with optional encoder training, model snapshots, split manifests and saved comparisons. Its components are an experimental starting point, not completed published-method reproductions or all 141 planned families. See `docs/CIFAR10_REMAINING.md` for track-by-track limitations. CIFAR-10 execution and GPU performance results are **not** claimed by this code addition.

## Metric correction

`cluster_accuracy` and `cluster_scores` now treat prediction `-1` as abstention rather than a cluster, report coverage and covered-only accuracy separately, and penalize abstention in full-stream accuracy. Older synthetic clustering scores computed under the previous policy should be regenerated before comparison.

## High-order estimator stability correction — 2026-11-29

An order-10 translation stress check exposed cancellation in the alternating
PWM combination: adding a common location of `1e9` changed L10 by about 13 on
a fixed 1,000-sample normal draw. The ordinary and symmetrically trimmed
estimators now subtract each feature's minimum before combining PWMs and add
that origin back only to L1. This preserves the estimator definition while
improving numerical stability. Regression tests cover L5/L10, ordinary and
one-trim estimators, large positive/negative offsets, and the unbiased
subset-definition tests remain in place. On the same stress draw, the maximum
higher-order translation error fell to `7.4e-10`; this is a numerical software
check, not evidence of improved downstream model performance.

The same stress test found the defect in the rank-conditioned L-comoment
tensor and differentiable Torch estimator. Both now center sorted feature
columns before the PWM matrix product and restore the origin only in L1.
Their L5/L10 translation tests pass; on a 400-by-3 sample shifted by `1e9`,
maximum higher-order discrepancies were about `2.1e-9`. Torch gradient and
diagonal-equality checks still pass. These are numerical checks, not empirical
algorithm results.

The ordinary order-10 engine also now has full-sequence analytic checks:
Uniform(0,1) uses `lambda_1=1/2`, `lambda_2=1/6`, and zero higher moments;
Exp(1) uses `lambda_1=1` and `lambda_r=1/(r(r-1))` for `r>=2`. The uniform
check uses a dense deterministic quantile grid, and the exponential check is a
single 100,000-sample seeded draw with an absolute `0.003` Monte Carlo
tolerance. Both complement the exact unbiased-subset reference tests for L5
and L10; they are statistical correctness checks rather than model results.

DBSCAN (catalog CL-06) has a tested real-data adapter implementation for the
Wine/Optdigits protocol. It preserves sklearn's training estimator and uses a
predeclared label-free epsilon calibration plus a nearest-core held-out
assignment extension. Three adapter tests pass. The 36-cell production pilot
completed and validates its provenance, coverage, activation, and static
prequential status. It is a negative result: every fit made one cluster and
held-out ARI/NMI were zero. See [the v1 report](evidence/dbscan-real-v1/REPORT.md).

The v2 follow-up selects epsilon from nine fixed k-distance quantiles using
training-only silhouette multiplied by training coverage; single-cluster
candidates cannot win. Unit tests and the development smoke passed. The 36-cell
held-out pilot completed with at least two training clusters and no selection
fallback in every cell. Results are mixed: LM5 matches ORIGINAL on Optdigits,
LM10 raises ARI but lowers coverage/full mapped accuracy there, and ORIGINAL
has higher Wine ARI/NMI than LM5/LM10. This is exploratory only; see the
[v2 report](evidence/dbscan-real-v2/REPORT.md).

## Cross-domain research status update — 2026-11-29

The separate cross-domain census now names 66 candidate methods across 10
domains; 43 entries remain planned contracts. Named adapter evidence includes
classical clustering, PCA/ICA, novelty detection, density estimation, online
change detection, and a small MLP autoencoder. PAM, CLARA, and CLARANS add
medoid evidence; Fuzzy C-means adds a matched fuzzy-partition comparison, a
five-start follow-up, and a separate K-means++-initialized method on Wine and
Optdigits (three splits and six variants per method). Both FCM variants
still collapsed to near-uniform Optdigits memberships. PAM source tie behavior
matches independent definition-level tests;
the upstream package itself was not executed. A pinned NAB real-series pilot
measures anomaly-window detection for Page-Hinkley and ADWIN, but NAB anomaly
windows are not verified process-change labels.

These pilots are exploratory and CPU-only. They do not close the 141 research
scenarios, establish published baseline reproductions, provide multi-seed
confirmatory evidence, or measure large-scale neural/resource behavior. See
[`CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md`](CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md),
the [PAM report](evidence/kmedoids-pam-real-v3/REPORT.md), the
[CLARA report](evidence/clara-real-v1/REPORT.md), the
[CLARANS report](evidence/clarans-real-v1/REPORT.md), and the
[Fuzzy C-means report](evidence/fuzzy-cmeans-real-v1/REPORT.md), the
[multi-start report](evidence/fuzzy-cmeans-multistart-real-v1/REPORT.md), the
[Fuzzy C-means++ report](evidence/fuzzy-cmeans-pp-real-v1/REPORT.md), and the
[NAB report](evidence/nab-real-series-v1/REPORT.md).
