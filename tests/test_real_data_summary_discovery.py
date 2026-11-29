import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "summarize_real_data_protocol", ROOT / "scripts/summarize_real_data_protocol.py"
)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


def _payload(experiment_id="agglomerative_realdata_v1"):
    metrics = {
        "coverage": 1.0,
        "full_mapped_accuracy": 0.9,
        "covered_mapped_accuracy": 0.9,
        "prequential_status": "not_applicable",
        "configuration_comparable": True,
        "mechanism_active": True,
        "ari": 0.8,
        "nmi": 0.7,
    }
    observations = [
        {"variant": variant, "status": "executed", "run_id": variant,
         "method": "Ward", "mechanism_active": variant != "ORIGINAL",
         "metrics": {**metrics, "mechanism_active": variant != "ORIGINAL"}}
        for variant in SUMMARY.EXPECTED_VARIANTS
    ]
    return {
        "experiment_id": experiment_id,
        "datasets": {"wine": {"dataset_shape": [178, 13], "dataset_source": "source",
                               "dataset_source_url": "https://example.test/source",
                               "dataset_docs": "https://example.test/docs"}},
        "methods": [{"method": "Ward"}],
        "seeds": [0],
        "records": [{"dataset_id": "wine", "family": "hierarchical_clustering",
                     "algorithm_id": "wine:CL-04", "seed": 0, "method": "Ward",
                     "observations": observations}],
        "source_revision": "abc", "adapter_source_sha256": "def",
        "interpretation_notes": [], "limitations": [],
    }


def test_discovery_summary_rejects_missing_mandatory_metrics():
    payload = _payload()
    del payload["records"][0]["observations"][1]["metrics"]["full_mapped_accuracy"]
    with pytest.raises(ValueError, match="missing mandatory fields"):
        SUMMARY.summarize_by_dataset(payload)


def test_agglomerative_report_describes_transductive_sample_not_heldout_rows():
    payload = _payload()
    rows = SUMMARY.summarize_by_dataset(payload)
    manifest = {"logical_run_count": 6, "dataset_count": 1, "method_count": 1,
                "seed_count": 1, "result_path": "result.json", "result_sha256": "hash",
                "summary_source_sha256": "source"}
    report = SUMMARY.build_report(payload, manifest, rows)
    assert "transductive clustering sample" in report
    assert "every held-out example" not in report
    assert "Prequential" in report
