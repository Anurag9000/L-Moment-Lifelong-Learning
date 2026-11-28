# L-Moment-Lifelong-Learning

An experiment-first, **L-moment-centered** research monorepo for fully unsupervised class discovery, novel/generalized/continual category discovery, on-the-fly discovery, statistical engram memory, domain robustness, task-free continual adaptation, and adaptive neural growth.

**Scope:** E01, E02, E03, E04, E05, E06, E07, E11, E12. There is no generic replay, supervised Task-IL, standalone hierarchical, or unrelated method development without an explicit L-moment research question. Strong non-L-moment algorithms are required as controls.

## Status (read before relying on a result)

This initial implementation is an **executable research foundation**, not completed ImageNet-1K research or a verified reproduction of STAM/SimGCD/DYDM/ODDL/BGD. It contains exact L-moment estimators, trimmed L-moments, projected L-comoments, differentiable L-moment objectives, compact quantile-sketch approximations, projection, comparisons, sample/feature memory, reversible structural operations, discovery and monitoring prototypes, a PyTorch expandable MLP, an independent implementation of the original BGD closed-form Gaussian-posterior update, CPU/synthetic experiments and regression tests. Core interfaces exist across all nine tracks; many publication-scale algorithms and empirical runs remain pending. See [implementation status](docs/IMPLEMENTATION_STATUS.md).

An executed **synthetic** distribution-shape discrimination pilot is available in [results](docs/SYNTHETIC_RESULTS.md). The L-moment shape score was more sensitive to the skewed Gamma alternative but less sensitive than classical skew/kurtosis to the heavy-tail Student-t alternative in this chosen setup. These are not ImageNet or publication-level results.

## Install

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
lmoment-study --study all --seed 0
```

With optional neural training:

```bash
python -m pip install -e '.[torch]'
```

For real ImageNet-style extraction provide a licensed local ImageFolder tree of synset directories, install the `vision` extra, and run `lmoment-extract --image-root /path/to/train --output-dir /path/to/cache --model facebook/dinov2-base --revision <pinned_commit>`. This requires access to checkpoint files and dependencies, and has not been executed in this environment. The output `features.npy` is memory mapped with evaluator-only `labels.npy` and a metadata JSON file. The smoke CLI currently consumes NPZ; convert small subsets to NPZ or use the separate memory-map loader for large studies.

For cached ImageNet/visual features supply an NPZ containing `features[N,D]`, `labels[N]` for evaluator-only scoring, and optional `ids[N]`. Metadata access is restricted by the protocol; the dataset source/pretraining provenance must be recorded separately.

```bash
lmoment-study --study E02 --features-npz /path/to/features.npz --seed 0 --output results/runs/e02_smoke.json
```

To enumerate immutable paired-seed smoke jobs, use `lmoment-sweep --studies E01 E02 --seeds 0 1 --dry-run`; omit `--dry-run` to save distinct artifacts under `results/runs/`.

**Caution:** This currently runs feature-space smoke tests. It does *not* download ImageNet, train DINOv2, reproduce the published GCD training loop, or compute published benchmark scores. The full benchmark runners and ImageNet data manifests are planned and remain tracked as incomplete.

## Main components

- `statistics.py`: exact unbiased sample L-moments, genuinely trimmed L-moments, projection matrices, group discrepancy, permutation comparison.
- `streaming.py`: bounded reservoir and reproducible checkpoint/restore.
- `advanced_statistics.py`: rank-conditioned L-comoments, torch-autograd L-moments and group losses, bounded multilevel quantile compactor (experimental, not a formal KLL implementation).
- `memory.py`: provisional/mature/dormant engrams, geometric retrieval, L-moment shape evidence, split/merge proposals, commit and rollback.
- `discovery.py`: online unsupervised discovery, pseudo-label reliability, group matching.
- `neural.py`: optional confidence/L-moment-weighted trainable feature head.
- `taskfree.py`: L-moment stream monitor, null calibration, regime matching, conservative adaptation actions, semantic-versus-appearance decision rules.
- `growth.py`: optional function-preserving expandable MLP, matched-step trial and predictive uncertainty L-moments.
- `bgd.py`: original-paper mean-field Bayesian Gradient Descent update, MC gradient accumulation and MC predictive probabilities; independent implementation pending reference-reproduction comparison.
- `protocols.py`: training/evaluation information separation, immutable stream order, prequential access.
- `metrics.py`: clustering and forgetting metrics.
- `cli.py`: executable synthetic/NPZ smoke runs for all nine tracks.
- `features.py`: optional DINOv2/Transformers image-folder extraction to float32 memmapped features with a checkpoint/dataset manifest.
- `sweeps.py`: paired-seed deterministic experiment manifests, SHA256 input tracking, non-overwriting JSON run artifacts.
- `experiments/shape_power.py`: executed synthetic L-moment-versus-classical-moment-versus-MMD controlled distribution-change study.

## Research standard

1. Labels and class counts hidden by a protocol cannot reach the learner, including by side channel.
2. Online predictions are recorded before observing/updating the current example.
3. L-moments must causally influence the proposed algorithm; otherwise the experiment is merely a baseline.
4. Compare against geometry, covariance, ordinary moments, quantiles and stronger published methods under matched pretraining, memory and compute.
5. Group-level L-moments require multiple independent observations and are not a single-image class likelihood.
6. A shift of feature distributions does not automatically establish semantic novelty, a new task, forgetting or inadequate capacity.
7. Tests, code, configs, experiment registry and evidence ledger change together in atomic commits to `main`; do not create PRs or branches or force push.

See [research plan](docs/RESEARCH_PLAN.md) for mechanism-by-mechanism completion criteria and the [limitations ledger](docs/IMPLEMENTATION_STATUS.md) for truthful current support.

The [artifact storage policy](docs/ARTIFACT_STORAGE_POLICY.md) defines future
large-output retention and transfer. The historical STL-10 snapshot stays in
Git; no history rewrite or external migration is implied.

The [cross-domain algorithm catalog v1](docs/CROSS_DOMAIN_ALGORITHM_CATALOG_V1.md)
tracks 66 candidate methods across 10 domains. The legacy v1 pilot covers nine
methods; the shared-protocol pilot covers eight methods, including one newly
catalogued MLPRegressor autoencoder. The real-data pilots cover seven methods
plus a separate GaussianMixture run. Page-Hinkley and ADWIN now have a
controlled synthetic stream pilot, with mixed/negative outcomes. A separate pinned NAB pilot evaluates the same
detectors on two real anomaly-window series with 24 ORIGINAL/LM5/LM10/MOM5/MOM10/
NAIVE observations. NAB anomaly windows are not verified process-change labels;
that pilot is a single deterministic temporal split. K-medoids PAM adds another
36 real-data observations on Wine and Optdigits across three data splits and six
variants; LM5/LM10 match ORIGINAL on Optdigits while MOM5 is slightly higher on
average, and ORIGINAL is slightly higher than LM5/LM10 on Wine. CLARA adds a
separate 36-cell pilot using five sampled PAM fits per candidate selection; its
results are mixed and exploratory. The custom PAM, CLARA, and CLARANS code are
not reproductions of original software. CLARANS adds randomized medoid-neighbor
search with two restarts and 36 more exploratory cells. Forty-four other
catalog rows remain planned and do not imply implementation. Read the
[legacy pilot report](docs/evidence/cross-family-lm-v1/REPORT.md) and the
[shared-protocol report](docs/evidence/cross-family-lm-v4/REPORT.md).
Read the [NAB real-series report](docs/evidence/nab-real-series-v1/REPORT.md)
for event recall, delay, false alarms, calibration, and data-source receipts.
Read the [PAM real-data report](docs/evidence/kmedoids-pam-real-v3/REPORT.md)
for per-split results, tie-order conformance checks, and implementation limits.
Read the [CLARA real-data report](docs/evidence/clara-real-v1/REPORT.md) for
sampled-medoid results, hashes, and limitations.
Read the [CLARANS real-data report](docs/evidence/clarans-real-v1/REPORT.md) for
randomized-search results, hashes, and limitations.
Fuzzy C-means adds 36 cells; its Optdigits memberships collapsed to uniform
assignments, which are recorded as failed clustering outputs in the
[FCM report](docs/evidence/fuzzy-cmeans-real-v1/REPORT.md).
The matched five-start follow-up used training-objective selection, but the
Optdigits memberships remained uniform; see the [multi-start report](docs/evidence/fuzzy-cmeans-multistart-real-v1/REPORT.md).
Fuzzy C-means++ adds a separate 36-cell K-means++ initialization comparison;
it also retained near-uniform Optdigits memberships ([report](docs/evidence/fuzzy-cmeans-pp-real-v1/REPORT.md)).
The v2 report is retained as the superseded tie-order audit; its 36 output
hashes match v3.
The seven-method real-data protocol v2 pilot adds Wine and official UCI
Optdigits results with source-file receipts and per-run hashes; it remains
exploratory, and convergence/iteration-limit flags are retained in its
[report](docs/evidence/cross-family-real-v2/REPORT.md).
GaussianMixture has its own matched real-data report at
[gmm-real-v1](docs/evidence/gmm-real-v1/REPORT.md).
The [River change-detection pilot](docs/evidence/river-change-v1/REPORT.md)
records detection delay, pre-change alarms, and all six variants per detector.
The [normal-only anomaly pilot](docs/evidence/normal-only-anomaly-real-v2/REPORT.md)
fits detectors only on protocol-selected normal training rows and retains
per-run covariance-rank warnings; the initial warning-unattributed attempt is
documented separately.
The fresh [clustering discovery-metrics report](docs/evidence/clustering-discovery-reporting-v1/REPORT.md)
adds full mapped accuracy and covered accuracy alongside coverage, ARI, and NMI;
its held-out Hungarian mapping and static prequential N/A are explicitly labeled.
New adapters can use the shared `lmoment_lifelong.benchmark_protocol` record
contract for stable data/config hashes and variant activation metadata.

## CIFAR-10 reference-experiment runners (E01--E14)

The optional trainable CIFAR-10 reference suite adds `lmoment-cifar10` and `lmoment-cifar10-report`. See [CIFAR-10 execution and caveats](docs/CIFAR10_EXECUTION.md) and [remaining research closure](docs/CIFAR10_REMAINING.md). The fourteen experiment IDs are *reference/diagnostic* variants; they do not indicate that the 141 planned families or original published baselines are complete. No CIFAR-10 dataset or GPU result is bundled.

For multiple paired seeds, use `lmoment-cifar10-sweep --tracks E01 E02 E05 E06 --seeds 0 1 2 3 4 --download`, then `lmoment-cifar10-report`. See the protocol notes for validation alignment and track limitations.\n
## Additional statistically calibrated and continual-learning reference methods

Run `lmoment-cifar10-advanced --track E02 --download` for the additional
E01/E02/E05/E06/E07/E08/E09/E10/E11 candidate methods. See
[advanced mechanisms and limitations](docs/ADVANCED_CIFAR10_METHODS.md) and
the [141-family implementation/evidence ledger](experiments/research_families.json).
All families in that ledger remain research-incomplete until demonstrated.

The extended runner now supports image-space trainable E03 NCD/GCD (`--gcd-mode ncd|gcd`) and E04 two-session continual GCD, with validation-fixed comparisons. These are reproducible **reference** algorithms, not official SimGCD/DYDM reproductions.

Run `lmoment-cifar10-advanced-sweep --tracks E03 E04 E09 E10 --seeds 0 1 2 3 4 --download` for matched advanced-reference replications, then `lmoment-cifar10-report --root results/cifar10_advanced --output results/cifar10_advanced/summary.csv`. The reporter groups by configuration and includes per-session metrics rather than mixing different experiments.

## Seed-0, batch-512, DINOv2 CIFAR-10 tuning (26 tracks)

The 26-track campaign uses one shared frozen DINOv2 ViT-B/14 feature cache and paired baseline/L-moment variants. Downstream optimizer batches are fixed at **512**; feature extraction uses its own microbatch. The tuner screens each track's representation and algorithm settings on validation, then evaluates one selected configuration on test. Use `scripts/run_tuned_cifar10_when_gpu_idle.sh` on the V100. The standard split uses 45,000 training, 5,000 validation and 10,000 held-out test CIFAR-10 images. See [the 26-track specification and server commands](docs/CIFAR10_HYPOTHESIS26_EXECUTION.md). These are reference implementations, not proof that the 141 family-level research methodologies are complete.

## O-E15: controlled distribution-shape detection

A separate STL-10/DINOv2 group-level diagnostic compares calibrated L-moment,
ordinary-moment, covariance, mean, and quantile scores under matched-mean and
natural feature conditions. It does not change the historical 26-track
manifest. See [the O-E15 protocol and results](docs/E15_CONTROLLED_SHAPE_DETECTION.md).

O-E16 checks centroid versus full L-moment detection on unmodified STL-10
DINOv2 features, with test class pairs selected by training-centroid closeness.
See [the O-E16 protocol and results](docs/OE16_NATURAL_NEAR_CENTROID_DETECTION.md).

## Real-data opportunities for L-moment research

The [high-value benchmark scouting note](docs/L_MOMENT_HIGH_VALUE_BENCHMARKS.md)
documents candidate applications including river-flow extremes, task-free
stream drift, cross-domain visual discovery, risk-sensitive reinforcement
learning, and environmental/industrial sensors. It includes concrete study
protocols, fair baseline sets, data-split and leakage rules, metrics, decision
gates, and a run-card checklist. These are proposed studies; the document
clearly distinguishes them from completed STL-10 and synthetic evidence.
