"""Shared run/provenance contract for cross-domain benchmark adapters.

This module standardizes adapter inputs and result records. It does not supply
algorithm implementations; each adapter remains responsible for faithfully
calling its named reference and enforcing its data-access protocol.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

APPLICABILITY_CLASSES = {"reference", "core", "augment", "wrapper", "control",
                         "not_applicable"}


def canonical_hash(value: Any) -> str:
    """Hash JSON-compatible configuration with stable key/order semantics."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def content_hash(value: Any) -> str:
    """Hash nested metadata and NumPy arrays including dtype, shape, and bytes."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("Object arrays cannot be content-hashed reproducibly")
            array = np.ascontiguousarray(item)
            digest.update(b"ndarray\0")
            digest.update(array.dtype.str.encode())
            digest.update(json.dumps(array.shape).encode())
            digest.update(memoryview(array).cast("B"))
        elif isinstance(item, np.generic):
            update(item.item())
        elif isinstance(item, Mapping):
            digest.update(b"mapping\0")
            for key in sorted(item, key=lambda x: str(x)):
                update(str(key))
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"sequence\0")
            digest.update(str(len(item)).encode())
            for part in item:
                update(part)
        elif isinstance(item, (str, int, float, bool)) or item is None:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
            digest.update(b"\0")
        else:
            raise TypeError(f"Unsupported content-hash type: {type(item).__name__}")

    update(value)
    return digest.hexdigest()


def run_adapter(
    *,
    experiment_id: str,
    algorithm_id: str,
    method: str,
    reference_implementation: str,
    applicability: Mapping[str, Mapping[str, str]],
    runner: Callable[[Any, int, Mapping[str, Any], tuple[str, ...]], Mapping[str, Mapping[str, Any]]],
    scorer: Callable[[str, Any, Any], Mapping[str, Any]],
    data: Any,
    evaluator_data: Any,
    seed: int,
    configuration: Mapping[str, Any],
    source_revision: str,
    adapter_source_sha256: str | None = None,
) -> dict:
    """Execute one adapter and normalize one record per requested variant.

    ``runner`` receives (data, seed, config, executable_variant_names). It must
    return one mapping per executable variant with a learner output under
    ``output``, ``mechanism_active`` (bool), and an inactive reason when false.
    The scorer receives that output and ``evaluator_data`` separately, so
    evaluation labels are not passed into the learner runner. Inapplicable
    variants are recorded without invoking the method.
    """
    if not experiment_id or not algorithm_id or not method or not source_revision:
        raise ValueError("Experiment, algorithm, method, and source revision are required")
    if seed < 0:
        raise ValueError("Seed must be non-negative")
    if not isinstance(configuration, Mapping) or not isinstance(applicability, Mapping):
        raise TypeError("Configuration and applicability must be mappings")
    if not callable(runner) or not callable(scorer):
        raise TypeError("runner and scorer must be callable")
    if not applicability:
        raise ValueError("At least one variant must be declared")

    variants = {}
    for name, spec in applicability.items():
        if not isinstance(spec, Mapping) or spec.get("class") not in APPLICABILITY_CLASSES:
            raise ValueError(f"Invalid applicability for {name}")
        if not isinstance(spec.get("rationale"), str) or not spec["rationale"].strip():
            raise ValueError(f"Variant {name} requires an applicability rationale")
        variants[name] = dict(spec)

    executable = tuple(name for name, spec in variants.items()
                       if spec["class"] != "not_applicable")
    config_sha = canonical_hash(configuration)
    data_sha = content_hash(data)
    evaluator_sha = content_hash(evaluator_data)

    def cell_id(name: str) -> str:
        return canonical_hash({
            "experiment_id": experiment_id,
            "algorithm_id": algorithm_id,
            "method": method,
            "seed": seed,
            "variant": name,
            "configuration_sha256": config_sha,
            "data_sha256": data_sha,
            "evaluator_data_sha256": evaluator_sha,
            "source_revision": source_revision,
            "adapter_source_sha256": adapter_source_sha256,
        })

    raw = runner(data, seed, dict(configuration), executable) if executable else {}
    if not isinstance(raw, Mapping):
        raise TypeError("Adapter runner must return a variant mapping")
    if set(raw) != set(executable):
        raise ValueError("Adapter must return exactly one result for every applicable variant")

    observations = []
    for name, spec in variants.items():
        if spec["class"] == "not_applicable":
            observations.append({
                "cell_id": cell_id(name),
                "experiment_id": experiment_id,
                "algorithm_id": algorithm_id,
                "method": method,
                "variant": name,
                "status": "not_applicable",
                "seed": seed,
                "source_revision": source_revision,
                "configuration_sha256": config_sha,
                "data_sha256": data_sha,
                "evaluator_data_sha256": evaluator_sha,
                "adapter_source_sha256": adapter_source_sha256,
                "applicability": spec,
            })
            continue
        outcome = raw[name]
        if not isinstance(outcome, Mapping) or "output" not in outcome:
            raise ValueError(f"Variant {name} must return an output mapping")
        active = outcome.get("mechanism_active")
        if not isinstance(active, bool):
            raise TypeError(f"Variant {name} must report mechanism_active as bool")
        inactive_reason = outcome.get("mechanism_inactive_reason")
        if not active and (not isinstance(inactive_reason, str) or not inactive_reason.strip()):
            raise ValueError(f"Inactive variant {name} requires a reason")
        metrics = scorer(name, outcome["output"], evaluator_data)
        if not isinstance(metrics, Mapping):
            raise TypeError(f"Variant {name} must return a metrics mapping")
        # Ensure metrics are finite and serializable before accepting a result.
        json.dumps(metrics, sort_keys=True, allow_nan=False)
        output_sha = content_hash(outcome["output"])
        observations.append({
            "run_id": cell_id(name),
            "experiment_id": experiment_id,
            "algorithm_id": algorithm_id,
            "method": method,
            "reference_implementation": reference_implementation,
            "variant": name,
            "status": "executed",
            "seed": seed,
            "source_revision": source_revision,
            "adapter_source_sha256": adapter_source_sha256,
            "configuration_sha256": config_sha,
            "data_sha256": data_sha,
            "evaluator_data_sha256": evaluator_sha,
            "applicability": spec,
            "mechanism_active": active,
            "mechanism_inactive_reason": None if active else inactive_reason,
            "output_sha256": output_sha,
            "metrics": dict(metrics),
        })
    return {
        "schema": 1,
        "experiment_id": experiment_id,
        "algorithm_id": algorithm_id,
        "method": method,
        "seed": seed,
        "configuration_sha256": config_sha,
        "data_sha256": data_sha,
        "evaluator_data_sha256": evaluator_sha,
        "source_revision": source_revision,
        "adapter_source_sha256": adapter_source_sha256,
        "observations": observations,
    }
