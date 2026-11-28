# Cross-family benchmark protocol v1: KMeans adapter pilot

## Execution

Executed `experiments/run_protocol_kmeans_v1.py` on Kakarot with seeds 0, 1,
and 2. The shared `benchmark_protocol.run_adapter` executed six variants per
seed, producing **18 unique run IDs**. The learner received train/test feature
arrays; held-out labels were passed separately to the evaluator callback.
Every variant row records configuration, data, evaluator-data, adapter-source,
and output hashes. The manifest is
[`manifest.json`](manifest.json); the detailed run records are
[`kmeans_protocol_v1.json`](../../../results/cross_family_lm_v2/kmeans_protocol_v1.json).

The ORIGINAL branch uses `sklearn.cluster.KMeans` with the same declared
cluster count, initialization count, split seed, and data across variants.
LM5/LM10 append training-fitted L-moment-weighted signed powers; MOM5/MOM10 use
ordinary central-moment weights; NAIVE appends unweighted standardized powers.
The latter three are controls, not L-moment estimators. This is a generic input
augmentation experiment, not a canonical KMeans modification.

## Held-out result

Metric: adjusted Rand index on the 30% held-out synthetic split. Values are
mean ± sample standard deviation across the three seeds.

| Variant | ARI |
|---|---:|
| ORIGINAL | 1.000000 ± 0.000000 |
| LM5 | 1.000000 ± 0.000000 |
| LM10 | 0.165638 ± 0.286832 |
| MOM5 | 0.516277 ± 0.150663 |
| MOM10 | 0.000024 ± 0.000041 |
| NAIVE | 0.404461 ± 0.161033 |

ORIGINAL and LM5 tie at the ceiling on this generated dataset. LM10 performs
poorly and varies across seeds. These results do not show an LM5 advantage and
do not generalize beyond this single synthetic clustering setup.

## Evidence boundary

- This is one adapter in one task family, on `make_blobs` synthetic data. It is
  an executed adapter pilot, not a cross-domain confirmation.
- No hyperparameter search, external benchmark dataset, or independent
  implementation replication was performed.
- The shared protocol tests passed as unit tests; this run exercised the
  KMeans adapter and protocol end to end. It was not a real-data smoke test.
- The result records do not yet include Python/library/platform version
  metadata; capture those fields in the next protocol revision.
- After this pilot ran, import formatting and invalid-input exception types
  were cleaned up to satisfy Ruff. The manifest retains the pre-cleanup
  adapter-source hash used for the run; the present source has a different
  hash. Those changes do not affect successful pilot outputs, but the exact
  pre-cleanup source snapshot was not preserved, so this run is not bitwise
  source-reproducible from the current checkout alone.
- Historical cross-family pilot v1 and restored STL-10 result artifacts remain
  unchanged.
