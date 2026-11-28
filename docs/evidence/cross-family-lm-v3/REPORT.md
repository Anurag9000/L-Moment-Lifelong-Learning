# Cross-family protocol pilot v1 — superseded exploratory run

This is the preserved first execution of the multi-family adapter driver. It
produced 144 records across eight methods, six task families, three seeds, and
six variants. Its raw JSON and manifest are retained as history; the output is
**excluded from current variant comparisons** and is superseded by
[`cross-family-lm-v4`](../cross-family-lm-v4/REPORT.md).

## Why this run is superseded

- The KDE NAIVE branch used the same fixed bandwidth formula as ORIGINAL but
  reported `mechanism_active=true`. That control was not a distinct
  intervention, so its activation receipt was inaccurate.
- PCA and FastICA emitted `iterations=0` despite not exposing an iteration
  metric. The reconstructions were executed, but those zero-valued fields were
  misleading and are not valid measurements.
- The MLP autoencoder hit its 120-iteration limit in some variants and emitted
  convergence warnings. Its results are exploratory and underfit.
- After execution, the KDE NAIVE bandwidth was changed to Silverman's rule,
  the fake zero iteration fields were removed, and the experiment ID/output
  path were versioned forward. The raw v1 adapter-source hash remains in the
  records, but the exact source snapshot used for this run was not committed;
  the current runner therefore cannot reproduce v1 bit-for-bit.

The corrected v2 protocol run has a clean committed source revision, a distinct
artifact path, a new result hash, and a report that retains the same MLP
convergence caveat. No v1 scores are silently rewritten. This superseded run
is retained to preserve the sequence of corrections, not as evidence for the
final comparison.
