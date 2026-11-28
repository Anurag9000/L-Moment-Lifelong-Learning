"""No abstention may count as a discovered semantic class."""
import numpy as np
from lmoment_lifelong.metrics import (
    cluster_accuracy, cluster_scores, prequential_cluster_scores,
)


def test_total_abstention_is_zero_accuracy():
    y = np.array([0, 0, 1, 1])
    p = np.full(4, -1)
    result = cluster_scores(y, p)
    assert cluster_accuracy(y, p) == 0.
    assert result["acc"] == 0.
    assert result["coverage"] == 0.
    assert result["estimated_k"] == 0
    assert result["abstentions"] == 4


def test_partial_abstention_penalizes_full_stream_accuracy():
    y = np.array([0, 0, 1, 1])
    p = np.array([5, 5, -1, -1])
    r = cluster_scores(y, p)
    assert r["acc"] == 0.5
    assert r["covered_acc"] == 1.0
    assert r["coverage"] == 0.5
    assert r["estimated_k"] == 1


def test_complete_label_permutation_preserves_accuracy():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([7, 7, 5, 5, 9, 9])
    assert cluster_accuracy(y, p) == 1.0


def test_prequential_mapping_uses_only_labels_from_prior_emissions():
    y = np.array([0, 0, 1, 1])
    p = np.array([10, 10, 20, 20])
    result = prequential_cluster_scores(y, p)

    # First emission for each cluster has no prior evaluator mapping. Later
    # emissions can use only labels revealed after earlier predictions.
    assert result["full_mapped_accuracy"] == 0.5
    assert result["covered_mapped_accuracy"] == 0.5
    assert result["coverage"] == 1.0
    assert result["predictions_scored_before_current_label_reveal"] is True
    assert result["mapping_protocol"] == "one_to_one_hungarian_refit_from_prior_emissions_only"


def test_prequential_abstentions_count_as_full_accuracy_errors():
    y = np.array([0, 1, 1])
    p = np.array([-1, 10, 10])
    result = prequential_cluster_scores(y, p)

    assert result["full_mapped_accuracy"] == 1 / 3
    assert result["covered_mapped_accuracy"] == 0.5
    assert result["coverage"] == 2 / 3
    assert result["abstentions"] == 1


def test_prequential_metrics_reject_misaligned_or_empty_streams():
    import pytest

    with pytest.raises(ValueError):
        prequential_cluster_scores(np.array([0]), np.array([0, 1]))
    with pytest.raises(ValueError):
        prequential_cluster_scores(np.array([], dtype=int), np.array([], dtype=int))
