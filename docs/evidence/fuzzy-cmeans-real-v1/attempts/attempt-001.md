# Fuzzy C-means attempt 001 — failed before result serialization

- Source revision: `e227f3f974ceaac4227bfdff490a62b18b62a855`
- Command: `.venv/bin/python experiments/run_fuzzy_cmeans_realdata_v1.py`
- Outcome: process exited nonzero during the first adapter scoring call; no result or manifest was written.
- Error: `KeyError: 'n_clusters'` in `_scorer`, where reporting configuration incorrectly expected cluster count in evaluator data.
- Diagnosis: this is reporting-adapter metadata wiring, not a learner fit failure. The fitted membership matrix already contains the declared cluster count.
- Correction: derive `n_clusters` from the membership output and rerun under the next attempt, keeping this record immutable.
