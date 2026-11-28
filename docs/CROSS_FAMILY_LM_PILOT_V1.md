# Cross-family LM5/LM10 synthetic pilot v1

## Protocol and scope

Runner: `experiments/cross_family_lm_benchmark.py`. It evaluates five
configurations per applicable method: `ORIGINAL`, train-fitted `LM5`,
train-fitted `LM10`, and ordinary central-moment `MOM5`/`MOM10` controls.
The shared LM/MOM input adapters append feature powers weighted by statistics
estimated only from the training partition. For density estimation, L-moments
or ordinary moments set a bounded bandwidth multiplier. The change detector
compares reference and current windows using mean/scale, L-moment signatures,
or ordinary standardized moments; its threshold is calibrated on an initial
stable prefix and false alarms are measured on later held-out stable windows.
All arrays are generated synthetically by fixed seeded
scikit-learn generators or NumPy; there are no external data downloads.

The method matrix covers KMeans; PCA and FastICA reconstruction; Isolation
Forest and novelty LOF anomaly ranking; windowed change detection; Gaussian
KernelDensity held-out log density; an MLP classifier; and a PyTorch
autoencoder. Reference estimators remain their library implementations.
LM/MOM variants are generic augmentation or statistic-driven controls. They
are not represented as canonical versions of those algorithms. The L-moment
statistics are applied to feature samples or temporal windows; the current
pilot does not claim moment-based representations are appropriate for all
algorithms or data types.

| Family | Method | Primary metric | LM applicability | Major caveat |
|---|---|---|---|---|
| Clustering | KMeans | held-out ARI | augment | number of clusters is supplied |
| Representation | PCA, FastICA | held-out reconstruction MSE | augment | fixed 4 components; no downstream task |
| Anomaly | Isolation Forest, novelty LOF | held-out ROC AUC | augment | synthetic uniform contamination only |
| Change | windowed statistic shift | calibrated threshold and detection delay | core statistic / MOM control | one mean shift, one fixed sequence length |
| Density | Gaussian KernelDensity | held-out average log density | bandwidth wrapper | single 1D mixture and fixed base bandwidth |
| Deep learning | sklearn MLP, Torch autoencoder | accuracy / reconstruction MSE | augment | small synthetic task, fixed training budget |

The pilot uses one seed for smoke validation first; the versioned result run
uses seeds 0, 1 and 2. It is exploratory, not confirmatory: no tuning, external
dataset, paired confidence interval, multiplicity correction, compute-matched
model selection, or independent replication is performed. The ordinary
high-order moment control can be numerically sensitive by design. A higher
score on this pilot does not establish broad empirical benefit or novelty.

The JSON result contains source SHA-256, Git commit, package versions, fixed
seed list, per-family configuration and its canonical SHA-256, a
configuration-comparability flag, per-family metrics, elapsed time and
limitations. Each record includes the named reference implementation and a
per-variant `reference`/`augment`/`wrapper`/`core`/`control` applicability
classification with a rationale. Model hyperparameters are held fixed across variants; the
representation/statistic change itself is the declared intervention. Preserve
every run as a new experiment ID; do not edit historical STL-10 records. The pilot
does not yet satisfy the master goal's catalog breadth (141 planned entries,
at least 45 distinct method families) or its multi-dataset/multi-seed
confirmatory evidence bar.
