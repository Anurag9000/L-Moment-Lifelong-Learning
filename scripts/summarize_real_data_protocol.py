"""Aggregate the real-data protocol pilot without mixing dataset metrics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VARIANTS = {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"}
DISCOVERY_METRICS = {
    "coverage", "full_mapped_accuracy", "covered_mapped_accuracy",
    "prequential_status", "configuration_comparable", "mechanism_active",
}


def summarize_by_dataset(payload: dict) -> list[dict]:
    expected = len(payload["datasets"]) * len(payload["methods"]) * len(payload["seeds"])
    if len(payload["records"]) != expected:
        raise ValueError(f"Expected {expected} dataset/method/seed records, found {len(payload['records'])}")
    seen_run_ids = set()
    for record in payload["records"]:
        observations = record["observations"]
        if {item["variant"] for item in observations} != EXPECTED_VARIANTS:
            raise ValueError(f"Incomplete variant set for {record['algorithm_id']} seed {record['seed']}")
        for observation in observations:
            if observation["status"] != "executed":
                continue
            run_id = observation["run_id"]
            if run_id in seen_run_ids:
                raise ValueError(f"Duplicate logical run ID: {run_id}")
            seen_run_ids.add(run_id)
            if observation["variant"] != "ORIGINAL" and not observation["mechanism_active"]:
                raise ValueError(f"Intervention did not activate: {run_id}")
            if not observation["metrics"]:
                raise ValueError(f"No metrics recorded: {run_id}")
            if record.get("family") in {
                "classical_clustering", "hierarchical_clustering", "density_based_clustering",
            }:
                missing = DISCOVERY_METRICS - observation["metrics"].keys()
                if missing:
                    raise ValueError(
                        f"Discovery report {run_id} missing mandatory fields: {sorted(missing)}"
                    )
    grouped = defaultdict(list)
    for record in payload["records"]:
        for observation in record["observations"]:
            if observation["status"] != "executed":
                continue
            for metric, value in observation["metrics"].items():
                key = (record["dataset_id"], record["family"], observation["method"],
                       observation["variant"], metric)
                grouped[key].append(value)
    rows = []
    for (dataset, family, method, variant, metric), values in sorted(grouped.items()):
        observed = [value for value in values if value is not None]
        if not observed:
            numeric = []
        elif all(isinstance(value, bool) for value in observed) or all(isinstance(value, (int, float)) and not isinstance(value, bool)
                 for value in observed):
            numeric = [float(value) for value in observed]
        else:
            continue
        rows.append({
            "dataset": dataset, "family": family, "method": method,
            "variant": variant, "metric": metric, "n": len(numeric),
            "missing_n": len(values) - len(numeric),
            "mean": statistics.mean(numeric) if numeric else None,
            "sample_sd": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
            "minimum": min(numeric) if numeric else None,
            "maximum": max(numeric) if numeric else None,
        })
    return rows


def _fmt(value):
    return "NA" if value is None else f"{value:.6g}"


def build_report(payload: dict, manifest: dict, rows: list[dict]) -> str:
    version = payload["experiment_id"].rsplit("_v", 1)[-1]
    scope = "controlled synthetic stream" if any(
        str(spec.get("dataset_source", "")).lower().startswith("seeded ")
        for spec in payload["datasets"].values()
    ) else "dataset"
    lines = [
        f"# Cross-family protocol v{version} — exploratory pilot",
        "",
        f"Executed on Kakarot from source commit `{payload['source_revision']}`.",
        f"Adapter/statistics source SHA-256: `{payload['adapter_source_sha256']}`.",
        (f"Execution resources: {payload.get('execution_resources', {}).get('device', 'CPU; legacy manifest')} "
         f"(GPU used: {payload.get('execution_resources', {}).get('gpu_used', False)})."),
        (f"The run contains **{manifest['logical_run_count']} unique variant run IDs** "
        f"across {manifest['dataset_count']} datasets, {manifest['method_count']} methods, "
        f"and {manifest['seed_count']} seeds. All run/evaluator metrics are kept separate "
        "by dataset; no cross-dataset metric averaging is performed."),
        "",
        f"## {scope.title()} provenance",
        "",
        "| Dataset | Shape | Source description | Source record | Dataset documentation |",
        "|---|---:|---|---|---|",
    ]
    for name, spec in payload["datasets"].items():
        lines.append(
            f"| {name} | {spec['dataset_shape'][0]} × {spec['dataset_shape'][1]} | "
            f"{spec['dataset_source']} | [source record]({spec['dataset_source_url']}) | "
            f"[documentation]({spec['dataset_docs']}) |"
        )
    lines.append("")
    if (set(payload["datasets"]) == {"wine", "digits"}
            and payload["experiment_id"] == "agglomerative_realdata_v1"):
        lines.extend([
            "Wine observations are sampled without replacement from all bundled UCI Wine rows using a target-independent seed-specific selection. Optdigits uses the official UCI training partition only; each seed selects rows without targets. For both datasets, StandardScaler is fitted on the complete unlabeled clustering sample. Labels are withheld from the Ward learner and used by the evaluator only after clustering.",
            "",
        ])
    elif (set(payload["datasets"]) == {"wine", "digits"}
            and payload["experiment_id"] in {
                "cross_family_real_data_protocol_v1",
                "cross_family_real_data_protocol_v2",
                "cross_family_real_data_protocol_v3",
                "gaussian_mixture_real_data_protocol_v1",
                "clustering_discovery_reporting_v1",
                "dbscan_realdata_v1",
                "dbscan_realdata_v2",
            }):
        lines.extend([
            ("Wine is scikit-learn's bundled copy of UCI Wine and uses a fixed seed-specific "
             "stratified split. Digits uses the official UCI optdigits.tra and optdigits.tes "
             "partitions without reshuffling; those partitions were collected from disjoint "
             "groups of contributors. Each seed uses 800 rows sampled without replacement "
             "from the official training partition using indices independent of target values, "
             "while retaining the complete official test partition. Features are standardized "
             "using only the training partition. Target arrays are not passed to estimator "
             "adapters; target use follows the experiment-specific notes below."),
            "",
        ])
    else:
        for spec in payload["datasets"].values():
            if spec.get("provenance_note"):
                lines.extend([spec["provenance_note"], ""])
    if any("both bundled" in str(item).lower() or "bundled by scikit-learn" in str(item).lower()
           for item in payload.get("limitations", [])):
        lines.extend([
            "**Provenance erratum:** The raw v1 limitations list incorrectly described both datasets as scikit-learn-bundled. The dataset table and file receipts are authoritative: Wine is the scikit-learn copy; Digits uses the official UCI files. No measured observations were changed.",
            "",
        ])
    attempts = manifest.get("prior_attempt_history", payload.get("prior_attempt_history", []))
    if attempts:
        lines.extend(["## Attempt history", ""])
        for attempt in attempts:
            lines.append(
                f"- `{attempt['source_revision'][:12]}` — {attempt['status']}: "
                f"{attempt['diagnostic']}"
            )
        lines.append("")
    nonconverged = Counter(
        record["method"]
        for record in payload["records"] for observation in record["observations"]
        if observation.get("metrics", {}).get("converged") is False
    )
    has_iteration_limit_metric = any(
        "hit_iteration_limit" in observation.get("metrics", {})
        for record in payload["records"] for observation in record["observations"]
    )
    iteration_limited = sum(
        observation.get("metrics", {}).get("hit_iteration_limit") is True
        for record in payload["records"] for observation in record["observations"]
    )
    warning_bearing = Counter(
        record["method"]
        for record in payload["records"] for observation in record["observations"]
        if observation.get("metrics", {}).get("warning_count", 0) > 0
    )
    warning_messages = defaultdict(set)
    for record in payload["records"]:
        for observation in record["observations"]:
            for message in observation.get("metrics", {}).get("warning_messages", []):
                warning_messages[record["method"]].add(message)
    extreme_reconstruction = [
        (record["dataset_id"], record["method"], observation["variant"],
         observation["metrics"]["reconstruction_mse"])
        for record in payload["records"] for observation in record["observations"]
        if observation.get("metrics", {}).get("reconstruction_mse", 0) > 1e6
    ]
    lines.extend(["## Execution quality flags", ""])
    nonconvergence_text = (", ".join(f"{method}: {count}" for method, count in sorted(nonconverged.items()))
                           if nonconverged else "none")
    lines.append(f"- Estimator non-convergence flags by method: {nonconvergence_text}.")
    if has_iteration_limit_metric:
        lines.append(f"- MLP iteration-limit flags: {iteration_limited} observations.")
    if warning_bearing:
        warning_text = ", ".join(
            f"{method}: {count}" for method, count in sorted(warning_bearing.items()))
        lines.append(f"- Warning-bearing observations by method: {warning_text}.")
        for method, messages in sorted(warning_messages.items()):
            for message in sorted(messages):
                lines.append(f"- {method} warning: `{message}`.")
    if extreme_reconstruction:
        examples = ", ".join(
            f"{dataset}/{method}/{variant}={value:.3g}"
            for dataset, method, variant, value in extreme_reconstruction[:5]
        )
        lines.append(
            f"- Reconstruction MSE above 1e6: {len(extreme_reconstruction)} observations "
            f"(examples: {examples}). These outputs remain recorded and should not be "
            "interpreted as stable estimator performance without a separate numerical audit."
        )
    lines.extend([""])
    metric_names = {row["metric"] for row in rows}
    discovery_metrics = {"coverage", "full_mapped_accuracy", "covered_mapped_accuracy", "ari", "nmi"}
    if discovery_metrics <= metric_names:
        transductive_batch = payload["experiment_id"] == "agglomerative_realdata_v1"
        evaluation_wording = (
            "Coverage and full mapped accuracy use every row in the transductive clustering sample. "
            "Mapping is evaluation-set Hungarian assignment after cluster assignments are fixed; "
            "it is an optimistic post-hoc score, not a learner signal. Prequential scoring is "
            "not applicable to this static batch method."
            if transductive_batch else
            "Coverage and full mapped accuracy use every held-out example. Mapping is evaluation-set "
            "Hungarian assignment after predictions are fixed; it is an optimistic post-hoc clustering "
            "score, not a learner signal or causal stream map. Prequential scoring is explicitly not "
            "applicable to these static batch methods."
        )
        lines.extend([
            "## Discovery metric summary",
            "",
            evaluation_wording,
            "",
            "| Dataset | Method | Variant | Coverage | Full mapped accuracy | Covered mapped accuracy | ARI | NMI | Prequential | Config comparable | Mechanism active |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ])
        report_lookup = {(row["dataset"], row["method"], row["variant"], row["metric"]): row
                         for row in rows}
        for dataset in payload["datasets"]:
            for method in payload["methods"]:
                for variant in sorted(EXPECTED_VARIANTS):
                    selected = [observation for record in payload["records"]
                                if record["dataset_id"] == dataset
                                and record["method"] == method["method"]
                                for observation in record["observations"]
                                if observation["variant"] == variant
                                and observation["status"] == "executed"]
                    if not selected:
                        continue
                    values = [report_lookup[(dataset, method["method"], variant, metric)]["mean"]
                              for metric in ("coverage", "full_mapped_accuracy",
                                             "covered_mapped_accuracy", "ari", "nmi")]
                    prequential = sorted({observation["metrics"].get(
                        "prequential_status", "not_recorded") for observation in selected})
                    comparable = all(observation["metrics"].get(
                        "configuration_comparable") is True for observation in selected)
                    active = all(observation["mechanism_active"] for observation in selected)
                    lines.append(
                        f"| {dataset} | {method['method']} | {variant} | "
                        + " | ".join(_fmt(value) for value in values)
                        + f" | {', '.join(prequential)} | {comparable} | {active} |"
                    )
        lines.append("")
    lines.extend([
        "## Results",
        "",
        ("Values are mean ± sample SD across the available seed records in each cell. `summary.csv` includes n, "
        "missingness, minimum, and maximum. Metrics remain separated by dataset because "
        "their distributions and scales are not directly comparable."),
        "",
    ])
    metric_names = {row["metric"] for row in rows}
    if {"detected", "detection_delay_blocks", "stable_false_alarms"} <= metric_names:
        lines.extend([
            "### Change-detection outcomes",
            "",
            "Detection rate is the mean of the per-seed detected flag. Delay is averaged only over detected seeds; false alarms count alarms before the evaluator-only change boundary.",
            "",
            "| Method | Variant | Detection rate | Delay among detections (blocks) | Stable false alarms |",
            "|---|---|---:|---:|---:|",
        ])
        for method in payload["methods"]:
            for variant in sorted(EXPECTED_VARIANTS):
                selected = [row for row in rows if row["method"] == method["method"]
                            and row["variant"] == variant]
                values = {row["metric"]: row for row in selected}
                if not {"detected", "detection_delay_blocks", "stable_false_alarms"} <= values.keys():
                    continue
                lines.append(
                    f"| {method['method']} | {variant} | {_fmt(values['detected']['mean'])} | "
                    f"{_fmt(values['detection_delay_blocks']['mean'])} | "
                    f"{_fmt(values['stable_false_alarms']['mean'])} |"
                )
        lines.extend([""])
    nab_metrics = {
        "event_recall", "mean_delay_from_window_start_minutes",
        "false_alarms_per_1000_evaluation_blocks", "calibration_false_alarm_rate",
    }
    if nab_metrics <= metric_names:
        lines.extend([
            "### Labeled event-window detection",
            "",
            "An event is detected when an alarm timestamp falls inside its evaluator-only NAB window. Delay is measured from the official window start; false alarms are counted outside every event window. Calibration alarms are reported separately and use only the normal pre-event prefix.",
            "",
            "| Dataset | Method | Variant | Event recall | Mean delay (min) | False alarms / 1000 blocks | Calibration false-alarm rate | Calibration parameter |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        metric_lookup = {(row["dataset"], row["method"], row["variant"], row["metric"]): row
                         for row in rows}
        for dataset in payload["datasets"]:
            for method in payload["methods"]:
                for variant in sorted(EXPECTED_VARIANTS):
                    keys = ["event_recall", "mean_delay_from_window_start_minutes",
                            "false_alarms_per_1000_evaluation_blocks",
                            "calibration_false_alarm_rate", "calibration_selected_parameter"]
                    values = []
                    for metric in keys:
                        row = metric_lookup.get((dataset, method["method"], variant, metric))
                        if row is None:
                            values.append(None)
                        else:
                            values.append(row["mean"])
                    if all(value is None for value in values):
                        continue
                    lines.append(
                        f"| {dataset} | {method['method']} | {variant} | "
                        + " | ".join(_fmt(value) for value in values)
                        + " |"
                    )
        lines.append("")
    for dataset in payload["datasets"]:
        lines.extend([f"### {dataset}", "",
                      "| Method | Variant | Metric | n | Mean ± sample SD | Min | Max |",
                      "|---|---|---|---:|---:|---:|---:|"])
        for row in rows:
            if row["dataset"] != dataset:
                continue
            lines.append(
                f"| {row['method']} | {row['variant']} | {row['metric']} | {row['n']} | "
                f"{_fmt(row['mean'])} ± {_fmt(row['sample_sd'])} | "
                f"{_fmt(row['minimum'])} | {_fmt(row['maximum'])} |"
            )
        lines.append("")
    lines.extend(["## Protocol and caveats", ""])
    for note in payload["interpretation_notes"]:
        lines.append(f"- {note}")
    for limitation in payload["limitations"]:
        lines.append(f"- Limitation: {limitation}")
    for note in manifest.get("audit_notes", []):
        lines.append(f"- Audit note: {note}")
    lines.extend([
        (f"- No result here is a publication-grade or confirmatory claim. The {scope} scope "
         f"is limited; the run matrix contains {len(payload['seeds'])} ledger seed ID(s), "
         "which may not represent independent stochastic replications."),
        ("- The full raw run records include unique IDs, applicability, activation receipts, "
        "config/data/evaluator/output hashes, and source/environment provenance. Dataset "
        "source-file receipts are included when the run uses downloaded files."),
        "",
        "## Artifact hashes",
        "",
        f"- Raw result: `{manifest['result_path']}`",
        f"- Raw SHA-256: `{manifest['result_sha256']}`",
        (f"- Summary source: `scripts/summarize_real_data_protocol.py` "
        f"(SHA-256 `{manifest['summary_source_sha256']}`)."),
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path,
                        default=Path("results/cross_family_real_v2/protocol_runs.json"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("docs/evidence/cross-family-real-v2/manifest.json"))
    args = parser.parse_args()
    payload = json.loads(args.result.read_text())
    manifest = json.loads(args.manifest.read_text())
    summary_path = args.manifest.parent / "summary.csv"
    report_path = args.manifest.parent / "REPORT.md"
    manifest["summary_source_path"] = str(Path(__file__).relative_to(Path.cwd()))
    manifest["summary_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = summarize_by_dataset(payload)
    for key, path in (("summary", summary_path), ("report", report_path)):
        if path.exists():
            expected = manifest.get(f"{key}_sha256")
            if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise FileExistsError(f"Refusing to replace unverified artifact {path}")
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report_path.write_text(build_report(payload, manifest, rows))
    for key, path in (("summary", summary_path), ("report", report_path)):
        manifest[f"{key}_path"] = str(path)
        manifest[f"{key}_bytes"] = path.stat().st_size
        manifest[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
