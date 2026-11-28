"""Cluster and continual-learning metrics with explicit abstention accounting.

Ground-truth labels enter only through evaluators. A predicted ID of -1 means
abstention and must not be matched to a true class by Hungarian assignment.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def cluster_accuracy(truth, predicted, abstain: int = -1) -> float:
    y = np.asarray(truth)
    p = np.asarray(predicted)
    if len(y) != len(p) or not len(y):
        raise ValueError("Invalid paired assignments")
    covered = p != abstain
    if not covered.any():
        return 0.
    truth_ids, yi = np.unique(y[covered], return_inverse=True)
    pred_ids, pi = np.unique(p[covered], return_inverse=True)
    matrix = np.zeros((len(pred_ids), len(truth_ids)), dtype=np.int64)
    np.add.at(matrix, (pi, yi), 1)
    r, c = linear_sum_assignment(matrix.max() - matrix)
    # Full-stream denominator penalizes unassigned predictions.
    return float(matrix[r, c].sum() / len(y))


def cluster_scores(truth, predicted, abstain: int = -1) -> dict:
    y = np.asarray(truth)
    p = np.asarray(predicted)
    if len(y) != len(p) or not len(y):
        raise ValueError("Invalid paired assignments")
    covered = p != abstain
    covered_n = int(covered.sum())
    acc = cluster_accuracy(y, p, abstain)
    return {
        "acc": acc,
        "covered_acc": float(acc * len(y) / covered_n) if covered_n else 0.,
        "coverage": float(np.mean(covered)),
        "abstentions": int(len(y) - covered_n),
        "ari": float(adjusted_rand_score(y[covered], p[covered])) if covered_n > 1 else 0.,
        "nmi": float(normalized_mutual_info_score(y[covered], p[covered])) if covered_n > 1 else 0.,
        "estimated_k": int(len(np.unique(p[covered]))),
        "true_k": int(len(np.unique(y))),
    }


def prequential_cluster_scores(truth, emitted, abstain: int = -1) -> dict:
    """Score cluster IDs as they were emitted, using only past labels for mapping.

    Before scoring time ``t``, a one-to-one cluster/class map is fitted from
    evaluator labels observed at times ``< t``. The current emitted ID and
    current label are scored before they are added to the mapping history.
    Abstentions count as errors in ``full_mapped_accuracy`` and as uncovered
    examples in ``coverage``. ARI/NMI are aggregate, label-invariant metrics on
    the unmodified emitted sequence; they do not influence the learner.

    This is an evaluator-side online mapping, not a claim that the learner saw
    labels. For large streams the per-step assignment can be expensive; report
    resource usage separately and do not substitute a future-fitted mapping.
    """
    y = np.asarray(truth)
    p = np.asarray(emitted)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("Expected nonempty one-dimensional paired stream labels and IDs")

    cluster_rows: dict[object, int] = {}
    class_cols: dict[object, int] = {}
    counts = np.zeros((0, 0), dtype=np.int64)
    covered = 0
    correct = 0
    covered_correct = 0

    for truth_value, cluster_value in zip(y, p):
        label = truth_value.item() if isinstance(truth_value, np.generic) else truth_value
        cluster = cluster_value.item() if isinstance(cluster_value, np.generic) else cluster_value
        if cluster != abstain:
            covered += 1
            if cluster in cluster_rows and counts.size:
                rows, cols = linear_sum_assignment(counts.max() - counts)
                mapping = {list(cluster_rows)[row]: list(class_cols)[col]
                           for row, col in zip(rows, cols)}
                if mapping.get(cluster) == label:
                    correct += 1
                    covered_correct += 1

            # Reveal the evaluator label only after scoring this prediction.
            if cluster not in cluster_rows:
                old_rows, old_cols = counts.shape
                expanded = np.zeros((old_rows + 1, old_cols), dtype=np.int64)
                expanded[:old_rows, :] = counts
                counts = expanded
                cluster_rows[cluster] = old_rows
            if label not in class_cols:
                old_rows, old_cols = counts.shape
                expanded = np.zeros((old_rows, old_cols + 1), dtype=np.int64)
                expanded[:, :old_cols] = counts
                counts = expanded
                class_cols[label] = old_cols
            counts[cluster_rows[cluster], class_cols[label]] += 1

    assigned = p != abstain
    return {
        "full_mapped_accuracy": float(correct / len(y)),
        "covered_mapped_accuracy": float(covered_correct / covered) if covered else 0.0,
        "coverage": float(covered / len(y)),
        "abstentions": int(len(y) - covered),
        "ari": float(adjusted_rand_score(y[assigned], p[assigned])) if covered > 1 else 0.0,
        "nmi": float(normalized_mutual_info_score(y[assigned], p[assigned])) if covered > 1 else 0.0,
        "mapping_protocol": "one_to_one_hungarian_refit_from_prior_emissions_only",
        "predictions_scored_before_current_label_reveal": True,
    }


def average_forgetting(accuracy_matrix: np.ndarray) -> float:
    """Rows = stages, cols = task/class groups. NaN = not yet encountered."""
    arr = np.asarray(accuracy_matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("Expected [stages, groups] with two or more stages")
    old = arr[:-1]
    observed = np.any(np.isfinite(old), axis=0)
    baseline = np.full(arr.shape[1], np.nan)
    for k in np.flatnonzero(observed):
        baseline[k] = np.nanmax(old[:, k])
    diff = baseline - arr[-1]
    valid = np.isfinite(diff)
    return float(np.mean(diff[valid])) if np.any(valid) else float('nan')
