# Cross-domain algorithm catalog v1

The machine-readable candidate catalog is
[`experiments/cross_domain_algorithm_catalog_v1.json`](../experiments/cross_domain_algorithm_catalog_v1.json).
Regenerate it with `python experiments/build_algorithm_catalog_v1.py`.

## Scope and status

This first-pass index names **60 candidate methods across 10 domains**. It is a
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

The remaining 51 rows are candidate adapter contracts. Their reference API
identifies the intended original baseline; it does not assert that the
dependency is installed, pinned, or validated in this repository. Before an
adapter is implemented, pin the dependency and method version, record the
reference configuration and split, and add a behavioral check against that
reference implementation.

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

1. Review the 51 planned contracts and prioritize a small, diverse set without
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
