"""No abstention may count as a discovered semantic class."""
import numpy as np
import pytest
from lmoment_lifelong.metrics import (
    cluster_accuracy, cluster_scores, discovery_report, prequential_cluster_scores,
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
    with pytest.raises(ValueError):
        prequential_cluster_scores(np.array([0]), np.array([0, 1]))
    with pytest.raises(ValueError):
        prequential_cluster_scores(np.array([], dtype=int), np.array([], dtype=int))


def test_discovery_report_requires_causal_metrics_and_flags_configuration():
    y = np.array([0, 0, 1, 1])
    p = np.array([4, 4, 8, 8])
    with pytest.raises(ValueError, match="requires raw prequential"):
        discovery_report(y, p, streaming=True, mechanism_active=False,
                         mechanism_reason="unused", prequential_predictions=p)
    result = discovery_report(
        y, p, streaming=True, mechanism_active=False,
        mechanism_reason="moment gate did not activate", config={"order": 5, "seed": 1},
        baseline_config={"order": 4, "seed": 2},
        prequential_truth=y, prequential_predictions=p)
    assert result["discovery"]["full_mapped_accuracy"] == 1.0
    assert result["prequential"]["predictions_scored_before_current_label_reveal"]
    assert result["mechanism_active"] is False
    assert result["configuration_comparable"] is False
    assert result["configuration_differences"] == ["order"]


def test_saved_discovery_metric_helpers_name_full_and_covered_accuracy():
    from lmoment_lifelong.cifar10_suite import _cluster_metrics as suite_metrics
    from lmoment_lifelong.cifar10_advanced import _cluster_metrics as advanced_metrics

    y = np.array([0, 0, 1, 1])
    p = np.array([10, 10, -1, 20])
    for scorer in (suite_metrics, advanced_metrics):
        result = scorer(y, p, {10: 0, 20: 1})
        assert result["full_mapped_accuracy"] == 0.75
        assert result["covered_mapped_accuracy"] == 1.0
        assert result["coverage"] == 0.75


def test_discovery_report_uses_validation_mapping_and_requires_online_emissions():
    from lmoment_lifelong.metrics import discovery_report

    truth = np.array([0, 0, 1, 1])
    emitted = np.array([10, 10, 20, 20])
    report = discovery_report(
        truth, emitted, streaming=False, mechanism_active=True,
        config={"variant": "lmoment", "order": 10},
        baseline_config={"variant": "baseline", "order": 10},
        mapping={10: 0, 20: 1})
    assert report["discovery"]["full_mapped_accuracy"] == 1.0
    assert report["discovery"]["mapping_protocol"] == "fixed_mapping_from_independent_validation"
    assert report["configuration_comparable"] is True
    assert report["prequential"]["status"] == "not_applicable"

    with pytest.raises(ValueError, match="raw prequential emissions"):
        discovery_report(truth, emitted, streaming=True, mechanism_active=True)


def test_discovery_report_flags_inactive_mechanism_and_config_difference():
    from lmoment_lifelong.metrics import discovery_report

    truth = np.array([0, 0, 1, 1])
    emitted = np.array([10, 10, 20, 20])
    report = discovery_report(
        truth, emitted, streaming=False, mechanism_active=False,
        mechanism_reason="No eligible group pair", config={"order": 10},
        baseline_config={"order": 5}, mapping={10: 0, 20: 1})
    assert report["mechanism_active"] is False
    assert report["mechanism_inactive_reason"] == "No eligible group pair"
    assert report["configuration_comparable"] is False
    assert report["configuration_differences"] == ["order"]

    missing = discovery_report(truth, emitted, streaming=False, mechanism_active=True)
    assert missing["configuration_comparable"] is False
    assert missing["configuration_differences"] == ["configuration_unavailable"]


def test_streaming_discovery_adapter_emits_complete_reporting_contract():
    from lmoment_lifelong.cifar10_suite import streaming_discovery

    rng = np.random.default_rng(2711)
    train_x = np.vstack((rng.normal((-1., 0.), .05, (24, 2)),
                         rng.normal((1., 0.), .05, (24, 2))))
    train_y = np.repeat([0, 1], 24)
    score_x = np.vstack((rng.normal((-1., 0.), .05, (12, 2)),
                         rng.normal((1., 0.), .05, (12, 2))))
    score_y = np.repeat([0, 1], 12)
    result = streaming_discovery(
        train_x, train_y, "lmoment", 2711, holdout=(score_x, score_y),
        mapping_holdout=(score_x, score_y), min_support=4, projections=2,
        max_classes=10, configuration={"track": "E02", "variant": "both"})
    report = result["discovery_reporting"]
    assert report["coverage"] == result["scoring"]["coverage"]
    assert report["full_mapped_accuracy"] == result["scoring"]["full_mapped_accuracy"]
    assert report["prequential"]["predictions_scored_before_current_label_reveal"]
    assert report["mechanism_statistic_kind"] == "lmoment"
    assert report["mechanism_comparison_count"] == result["mechanism_comparison_count"]
    assert report["configuration_comparable"] is True


def test_pair_comparison_is_ineligible_when_lmoment_mechanism_never_activated():
    from lmoment_lifelong.metrics import paired_discovery_report

    base = {"report_eligible": True, "mechanism_active": True,
            "configuration_comparable": True, "configuration_differences": []}
    lm = {**base, "mechanism_active": False,
          "mechanism_inactive_reason": "no supported group comparison"}
    pair = paired_discovery_report(base, lm)
    assert pair["configuration_comparable"] is True
    assert pair["comparison_eligible"] is False
