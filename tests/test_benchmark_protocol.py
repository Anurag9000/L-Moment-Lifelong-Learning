import numpy as np
import pytest

from lmoment_lifelong.benchmark_protocol import run_adapter


def _spec():
    return {
        "ORIGINAL": {"class": "reference", "rationale": "unchanged baseline"},
        "LM5": {"class": "augment", "rationale": "fitted order-five features"},
        "LM10": {"class": "augment", "rationale": "fitted order-ten features"},
        "MOM5": {"class": "control", "rationale": "ordinary order-five control"},
        "NAIVE": {"class": "not_applicable", "rationale": "no meaningful naive control"},
    }


def _run(data, seed, config, variants):
    assert variants == ("ORIGINAL", "LM5", "LM10", "MOM5")
    assert "y" not in data
    return {name: {
        "output": {"predictions": np.zeros(len(data["x"]), dtype=np.int64),
                   "seed": seed, "feature_count": int(data["x"].shape[1])},
        "mechanism_active": name != "ORIGINAL",
        "mechanism_inactive_reason": "unmodified reference" if name == "ORIGINAL" else None,
    } for name in variants}


def _score(variant, output, evaluator_data):
    assert "y" in evaluator_data
    return {"score": float(np.mean(output["predictions"] == evaluator_data["y"])),
            "feature_count": output["feature_count"]}


def test_universal_adapter_hashes_inputs_and_keeps_inapplicable_cells():
    data = {"x": np.arange(24, dtype=np.float32).reshape(8, 3),
            }
    evaluator_data = {"y": np.arange(8, dtype=np.int64)}
    kwargs = {
        "experiment_id": "protocol-test-v1", "algorithm_id": "CL-01", "method": "KMeans",
        "reference_implementation": "sklearn.cluster.KMeans", "applicability": _spec(),
        "runner": _run, "scorer": _score, "data": data, "evaluator_data": evaluator_data,
        "seed": 4, "configuration": {"n_clusters": 2},
        "source_revision": "abc123",
    }
    first = run_adapter(**kwargs)
    second = run_adapter(**kwargs)
    assert first == second
    assert [x["status"] for x in first["observations"]] == [
        "executed", "executed", "executed", "executed", "not_applicable"]
    assert first["observations"][-1]["applicability"]["rationale"] == "no meaningful naive control"
    assert first["observations"][0]["mechanism_active"] is False
    assert first["observations"][0]["mechanism_inactive_reason"] == "unmodified reference"

    changed = dict(kwargs, data={**data, "x": data["x"].copy() + 1})
    third = run_adapter(**changed)
    assert third["data_sha256"] != first["data_sha256"]
    assert third["observations"][0]["run_id"] != first["observations"][0]["run_id"]


def test_universal_adapter_rejects_incomplete_and_nonfinite_results():
    data = {"x": np.ones((4, 2))}
    kwargs = {
        "experiment_id": "protocol-test-v1", "algorithm_id": "CL-01", "method": "KMeans",
        "reference_implementation": "sklearn.cluster.KMeans",
        "applicability": {"ORIGINAL": _spec()["ORIGINAL"]},
        "data": data, "evaluator_data": {"y": np.zeros(4, dtype=int)}, "scorer": _score,
        "seed": 0, "configuration": {}, "source_revision": "abc123",
    }

    with pytest.raises(ValueError, match="exactly one result"):
        run_adapter(**kwargs, runner=lambda *_: {})

    with pytest.raises(ValueError, match="requires a reason"):
        run_adapter(**kwargs, runner=lambda *_: {
            "ORIGINAL": {"output": {"predictions": np.zeros(4, dtype=int)},
                         "mechanism_active": False},
        })

    with pytest.raises(ValueError):
        run_adapter(**{**kwargs, "scorer": lambda *_: {"score": float("nan")}},
                    runner=lambda *_: {
                        "ORIGINAL": {"output": {"predictions": np.zeros(4, dtype=int)},
                                     "mechanism_active": True},
                    })
