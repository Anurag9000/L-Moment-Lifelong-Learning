# Cross-family LM5/LM10 synthetic pilot v1 — 2026-11-28

## Execution and evidence status

Executed `experiments/cross_family_lm_benchmark.py` on Kakarot with seeds
0, 1, and 2. The run produced 27 family/method/seed records across nine
methods, five variants per record, and 45 variant-level observations per seed
across nine methods (135 variant-level observations total). Raw results:
[`pilot.json`](../../../results/cross_family_lm_v1/pilot.json). Provenance and
SHA-256 checks are in [`manifest.json`](manifest.json).

This is an executed synthetic pilot, not confirmatory evidence. Each cell below
is mean ± sample SD across three generated seeds. Inputs and model settings
were fixed in advance; there was no hyperparameter search. LM/MOM interventions
change the representation or statistic by design, with remaining declared
hyperparameters matched within each method. All reference implementations
remain in the original representation branch. See the [protocol](../../CROSS_FAMILY_LM_PILOT_V1.md)
and per-record config hashes for detail.

## Results

### Classical clustering — KMeans, held-out ARI (higher is better)

| Variant | Mean ± SD |
|---|---:|
| ORIGINAL | 1.00000 ± 0.00000 |
| LM5 | 1.00000 ± 0.00000 |
| LM10 | 0.16564 ± 0.28683 |
| MOM5 | 0.51628 ± 0.15066 |
| MOM10 | 0.00002 ± 0.00004 |

### Representation — held-out reconstruction MSE (lower is better)

| Method | ORIGINAL | LM5 | LM10 | MOM5 | MOM10 |
|---|---:|---:|---:|---:|---:|
| PCA | 2.00561 ± 0.14519 | 2.00922 ± 0.14363 | 14.73687 ± 5.14346 | 10.20919 ± 1.55672 | 22.46203 ± 0.30555 |
| FastICA | 2.00561 ± 0.14519 | 2.00922 ± 0.14363 | 14.73687 ± 5.14346 | 10.20919 ± 1.55672 | 22.46203 ± 0.30555 |

The identical summary values for PCA and FastICA on this generated data should
be checked in future pilots on non-spherical distributions; they are not
evidence that the methods are generally equivalent.

### Anomaly detection — held-out ROC AUC (higher is better)

| Method | ORIGINAL | LM5 | LM10 | MOM5 | MOM10 |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.99856 ± 0.00187 | 0.99926 ± 0.00036 | 0.99821 ± 0.00135 | 0.99899 ± 0.00068 | 0.99881 ± 0.00066 |
| LOF novelty | 0.99907 ± 0.00083 | 0.99826 ± 0.00096 | 0.99488 ± 0.00253 | 0.99469 ± 0.00268 | 0.98774 ± 0.00645 |

Isolation Forest is near ceiling, so the small LM5 difference is weakly
informative. Both LM orders reduce LOF AUC here.

### Change detection — delay / held-out stable-window false-alarm rate

| Variant | Detection delay (steps) | Stable false-alarm rate |
|---|---:|---:|
| ORIGINAL | 18.67 ± 12.22 | 0.222 ± 0.192 |
| LM5 | 18.67 ± 12.22 | 0.148 ± 0.170 |
| LM10 | 18.67 ± 12.22 | 0.185 ± 0.170 |
| MOM5 | 40.00 ± 21.17 | 0.074 ± 0.128 |
| MOM10 | 90.67 ± 64.66 | 0.074 ± 0.128 |

The detector is not calibrated to a useful false-alarm target in this pilot;
the observed stable-window rates are high and based on few overlapping
windows. LM variants have shorter delay than MOM controls here, while showing
higher held-out stable false-alarm rates. This does not establish a detector
advantage.

### Density estimation — held-out average log density (higher is better)

| Variant | Mean ± SD |
|---|---:|
| ORIGINAL | -1.49254 ± 0.02631 |
| LM5 | -1.45990 ± 0.03132 |
| LM10 | -1.46043 ± 0.03123 |
| MOM5 | -1.62644 ± 0.01823 |
| MOM10 | -1.62644 ± 0.01823 |

LM bandwidth rules improve this one synthetic mixture's average held-out log
density; validation on different distributions and a matched bandwidth search
is still required.

### Small deep learning

MLP accuracy (higher is better):

| Variant | Mean ± SD |
|---|---:|
| ORIGINAL | 0.95679 ± 0.01670 |
| LM5 | 0.96914 ± 0.01901 |
| LM10 | 0.96173 ± 0.00214 |
| MOM5 | 0.97037 ± 0.00642 |
| MOM10 | 0.97284 ± 0.00428 |

The MOM controls equal or exceed the LM variants in this pilot. Autoencoder
reconstruction MSE on the shared original coordinates (lower is better):

| Variant | Mean ± SD |
|---|---:|
| ORIGINAL | 0.00232 ± 0.00119 |
| LM5 | 0.07720 ± 0.04746 |
| LM10 | 0.29313 ± 0.22181 |
| MOM5 | 0.09527 ± 0.02622 |
| MOM10 | 0.34597 ± 0.36491 |

Every augmented autoencoder had worse reconstruction than ORIGINAL. Its fixed
architecture and epoch budget were not retuned for larger augmented inputs.

## Conclusion and limits

This pilot demonstrates that the exact order-5/order-10 implementation can be
used in several explicit augmentation or wrapper prototypes and that outcomes
vary sharply by task. It does **not** support general LM5/LM10 superiority:
LM5 ties the already-perfect KMeans result; LM10 harms KMeans and both
representation scores; LOF degrades; MLP gains are matched or exceeded by
MOM; and autoencoder reconstruction worsens. Density estimation is the one
clear positive synthetic comparison, subject to its single mixture and
untuned bandwidth rule. Three seeds, synthetic data, limited controls,
different induced feature dimensions, and no independent replication prohibit
strong inference. These are empirical pilot outcomes only, not novelty claims.

The full research goal remains open: the 141-entry plan and minimum
45-family scope, applicability classifications for every planned family,
faithful reference implementations/adapters beyond this pilot, datasets from
multiple domains, controlled mechanism-isolation designs, robust multi-seed
validation, and external artifact infrastructure are not complete.
