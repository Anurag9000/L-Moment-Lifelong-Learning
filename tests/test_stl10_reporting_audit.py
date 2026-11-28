import hashlib
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_stl10_discovery_reporting.py"
_SPEC = importlib.util.spec_from_file_location("audit_stl10_discovery_reporting", _SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def test_verified_replay_record_checks_frozen_result_and_protocol(tmp_path, monkeypatch):
    result = tmp_path / "historical.json"
    result.write_text('{"frozen": true}\n')
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    replay = {
        "historical_artifacts_modified": False,
        "retraining_performed": False,
        "comparison_sha256": "comparison-hash",
        "records": [{
            "track": "O-E02",
            "method": "baseline",
            "historical_result_path": "historical.json",
            "historical_result_sha256": digest,
            "split_match_verified": True,
            "stream_labels_and_order_match": True,
            "raw_emissions_replay_matches_final_alias_historical_predictions": True,
            "historical_posthoc_metric_reproduction": {"ari": True, "coverage": True},
            "corrected_prequential_metrics": {
                "predictions_scored_before_current_label_reveal": True,
            },
        }],
    }
    assert audit._verified_replay_record(replay, "O-E02", "baseline", result)

    replay["records"][0]["historical_result_sha256"] = "wrong-hash"
    with pytest.raises(ValueError, match="integrity checks"):
        audit._verified_replay_record(replay, "O-E02", "baseline", result)


def test_replay_record_not_used_for_non_replayed_track(tmp_path):
    assert audit._verified_replay_record({}, "O-E14", "baseline", tmp_path / "unused") is None
