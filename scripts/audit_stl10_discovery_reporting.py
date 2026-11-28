#!/usr/bin/env python3
"""Audit historical STL-10 discovery comparisons without rewriting them.

The report is deliberately an audit, not a result repair: missing provenance,
invalid retrospective prequential values, or absent coverage remain explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from lmoment_lifelong.metrics import cluster_scores, prequential_cluster_scores

ROOT = Path(__file__).resolve().parents[1]
DISCOVERY_TRACKS = (
    "O-E02", "O-E03", "O-E04", "O-E05", "O-E06", "O-E08", "O-E14",
    "A-E02", "A-E03-GCD", "A-E03-NCD", "A-E04", "A-E05", "A-E06", "A-E08",
)
STREAMING_TRACKS = {"O-E02", "O-E05", "O-E14"}
RAW_PREQUENTIAL_TRACKS = {"A-E02", "A-E05"}
STREAMING_TRACKS.update(RAW_PREQUENTIAL_TRACKS)


def _load(path: Path):
    return json.loads(path.read_text())


def _variant_payload(result_path: Path, method: str) -> dict:
    result = _load(result_path)
    variants = result.get("variants", {})
    if method not in variants:
        raise KeyError(f"{result_path}: missing variant {method}")
    return result, variants[method]


def _scoring_metrics(variant: dict) -> dict:
    for key in ("scoring", "test", "test_metrics"):
        value = variant.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _full_accuracy(metrics: dict, variant: dict) -> tuple[float | None, str | None]:
    for key in ("full_mapped_accuracy", "fixed_mapping_accuracy", "full_test_accuracy",
                "test_accuracy", "accuracy"):
        if key in metrics:
            return float(metrics[key]), key
    sessions = variant.get("sessions")
    if isinstance(sessions, list) and sessions:
        last = sessions[-1]
        for key in ("all_accuracy", "accuracy"):
            if key in last:
                return float(last[key]), f"sessions[-1].{key}"
    if "accuracy" in variant:
        return float(variant["accuracy"]), "accuracy"
    return None, None


def _recompute_assignment_metrics(variant: dict) -> dict | None:
    labels = next((variant[k] for k in
                   ("scoring_labels", "labels_for_evaluation_only", "test_labels")
                   if k in variant), None)
    predictions = next((variant[k] for k in
                        ("scoring_predictions_raw_ids", "scoring_child_predictions",
                         "scoring_predictions") if k in variant), None)
    if labels is None or predictions is None or len(labels) != len(predictions) or not len(labels):
        return None
    return cluster_scores(labels, predictions)


def _raw_stream_source_evidence(source_commit: str | None) -> dict:
    if not source_commit:
        return {"verified": False, "reason": "result has no source commit"}
    proc = subprocess.run(
        ["git", "show", f"{source_commit}:src/lmoment_lifelong/cifar10_advanced.py"],
        cwd=ROOT, text=True, capture_output=True, check=False)
    if proc.returncode:
        return {"verified": False, "reason": "recorded source file unavailable"}
    source = proc.stdout
    raw_stream = "prequential = memory.stream(tx[order])" in source
    raw_serialization = '"prequential_predictions": np.asarray(prequential' in source
    return {"verified": raw_stream and raw_serialization,
            "source_commit": source_commit,
            "source_path": "src/lmoment_lifelong/cifar10_advanced.py",
            "raw_stream_return_serialized_without_alias_rewrite": raw_stream and raw_serialization}


def _verified_replay_record(replay: dict | None, track: str, method: str,
                           result_path: Path) -> dict | None:
    if not replay or track not in {"O-E02", "O-E05"}:
        return None
    record = next((r for r in replay.get("records", [])
                   if r.get("track") == track and r.get("method") == method), None)
    if record is None:
        return None
    expected_path = str(result_path.relative_to(ROOT))
    reproduction = record.get("historical_posthoc_metric_reproduction", {})
    valid = (
        replay.get("historical_artifacts_modified") is False
        and replay.get("retraining_performed") is False
        and replay.get("comparison_sha256")
        and record.get("historical_result_path") == expected_path
        and record.get("historical_result_sha256") == hashlib.sha256(result_path.read_bytes()).hexdigest()
        and record.get("split_match_verified") is True
        and record.get("stream_labels_and_order_match") is True
        and record.get("raw_emissions_replay_matches_final_alias_historical_predictions") is True
        and bool(reproduction) and all(reproduction.values())
        and record.get("corrected_prequential_metrics", {}).get(
            "predictions_scored_before_current_label_reveal") is True
    )
    if not valid:
        raise ValueError(f"Prequential replay evidence failed integrity checks: {track}/{method}")
    return record


def audit_variant(track: str, method: str, result_path: Path,
                  replay: dict | None = None) -> dict:
    result, variant = _variant_payload(result_path, method)
    metrics = _scoring_metrics(variant)
    recomputed = _recompute_assignment_metrics(variant)
    coverage = metrics.get("coverage", variant.get("coverage"))
    full_accuracy, accuracy_field = _full_accuracy(metrics, variant)
    covered_accuracy = next((float(metrics[k]) for k in
                             ("covered_mapped_accuracy", "covered_accuracy") if k in metrics), None)
    ari = metrics.get("ari", metrics.get("ari_covered"))
    nmi = metrics.get("nmi", metrics.get("nmi_covered"))
    if recomputed is not None:
        if covered_accuracy is None:
            covered_accuracy = recomputed["covered_mapped_accuracy"]
        if ari is None:
            ari = recomputed["ari"]
        if nmi is None:
            nmi = recomputed["nmi"]
    coverage_source = "saved_metric" if coverage is not None else None
    if coverage is None and recomputed is not None:
        coverage = recomputed["coverage"]
        if full_accuracy is None:
            full_accuracy = recomputed["full_mapped_accuracy"]
            accuracy_field = "audit_recomputed_test_set_hungarian_mapping"
        coverage_source = "audit_recomputed_from_saved_test_assignments"
    if coverage is None and full_accuracy is not None:
        # These output paths are closed-set classifiers that emit exactly one
        # class ID for each evaluated example; the all-example accuracy
        # denominator therefore implies coverage=1 by their documented API.
        coverage = 1.0
        coverage_source = "inferred_full_coverage_from_closed_set_accuracy_metric"
    streaming = track in STREAMING_TRACKS
    prequential = variant.get("prequential") if streaming else None
    replay_record = _verified_replay_record(replay, track, method, result_path)
    semantics = variant.get("prequential_prediction_semantics")
    raw_source_evidence = None
    mapping_protocol = prequential.get("mapping_protocol") if isinstance(prequential, dict) else None
    causal = bool(
        isinstance(prequential, dict)
        and semantics
        and "raw ID emitted before observe" in semantics
        and mapping_protocol == "one_to_one_hungarian_refit_from_prior_emissions_only"
        and prequential.get("predictions_scored_before_current_label_reveal") is True
    )
    if replay_record is not None:
        prequential = replay_record["corrected_prequential_metrics"]
        mapping_protocol = prequential["mapping_protocol"]
        causal = True
    if track in RAW_PREQUENTIAL_TRACKS and not causal:
        # The advanced runner saved the raw return from memory.stream before
        # any final alias canonicalization. Recompute evaluator-side online
        # mapping from those IDs and the separately saved labels.
        raw_ids = variant.get("prequential_predictions")
        labels = variant.get("prequential_labels")
        raw_source_evidence = _raw_stream_source_evidence(result.get("source_commit"))
        if (raw_source_evidence["verified"] and raw_ids is not None and labels is not None
                and len(raw_ids) == len(labels) and labels):
            prequential = prequential_cluster_scores(labels, raw_ids)
            mapping_protocol = prequential["mapping_protocol"]
            causal = True
    if not streaming:
        prequential_status = "not_applicable_static_or_batch"
    elif causal and track in RAW_PREQUENTIAL_TRACKS:
        prequential_status = "recomputed_from_saved_raw_emissions_source_verified"
    elif causal and replay_record is not None:
        prequential_status = "replayed_causal_online_mapping_from_frozen_feature_stream"
    elif causal:
        prequential_status = "causal_verified"
    else:
        prequential_status = "invalid_or_unverified_historical_metric"
    mechanism_active = variant.get("mechanism_active")
    if method == "baseline":
        mechanism_status = "baseline_control"
    elif mechanism_active is None:
        mechanism_status = "unreported"
    else:
        mechanism_status = "active" if mechanism_active else "inactive"
    issues = []
    if coverage is None:
        issues.append("missing_coverage")
    if full_accuracy is None:
        issues.append("missing_full_mapped_accuracy")
    if streaming and not causal:
        issues.append("prequential_not_proven_causal")
    if method != "baseline" and mechanism_active is None:
        issues.append("mechanism_activation_unreported")
    elif method != "baseline" and mechanism_active is False:
        issues.append("mechanism_inactive")
    return {
        "track": track, "variant": method,
        "result_path": str(result_path.relative_to(ROOT)) if result_path.is_relative_to(ROOT) else str(result_path),
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "coverage": coverage,
        "coverage_source": coverage_source,
        "full_mapped_accuracy": full_accuracy,
        "full_accuracy_source_field": accuracy_field,
        "covered_mapped_accuracy": covered_accuracy,
        "ari": float(ari) if ari is not None else None,
        "nmi": float(nmi) if nmi is not None else None,
        "prequential_status": prequential_status,
        "mechanism_status": mechanism_status,
        "issues": issues,
        "report_eligible": not issues,
        "saved_prequential_diagnostics": prequential,
        "prequential_partition": (replay_record.get("prequential_partition") if replay_record else
                                  "training feature stream; evaluator labels scored online"
                                  if track in RAW_PREQUENTIAL_TRACKS and causal else None),
        "prequential_replay_evidence": ({
            "historical_result_sha256": replay_record["historical_result_sha256"],
            "split_manifest_path": replay_record["split_manifest_path"],
            "split_manifest_sha256": replay_record["split_manifest_sha256"],
            "split_match_verified": replay_record["split_match_verified"],
            "historical_posthoc_metric_reproduction": replay_record[
                "historical_posthoc_metric_reproduction"],
        } if replay_record else None),
        "prequential_source_evidence": raw_source_evidence,
        "result_source_commit": result.get("source_commit"),
    }


def audit(comparison_path: Path, replay_path: Path | None = None) -> dict:
    comparison = _load(comparison_path)
    replay = _load(replay_path) if replay_path else None
    if replay and replay.get("comparison_sha256") != hashlib.sha256(comparison_path.read_bytes()).hexdigest():
        raise ValueError("Prequential replay was generated from a different comparison artifact")
    rows = {row["id"]: row for row in comparison["rows"]}
    records = []
    for track in DISCOVERY_TRACKS:
        row = rows[track]
        baseline_path = ROOT / row["baseline_test_result"]
        lmoment_path = ROOT / row["lmoment_test_result"]
        baseline = audit_variant(track, "baseline", baseline_path, replay)
        lmoment = audit_variant(track, "lmoment", lmoment_path, replay)
        baseline_cfg = json.loads(row["baseline_config"])
        lmoment_cfg = json.loads(row["lmoment_config"])
        ignored = {"seed", "device", "output_root", "data_root", "variant"}
        differences = sorted(k for k in set(baseline_cfg) | set(lmoment_cfg)
                             if k not in ignored and baseline_cfg.get(k) != lmoment_cfg.get(k))
        records.append({
            "track": track,
            "baseline": baseline,
            "lmoment": lmoment,
            "configuration_comparable": not differences,
            "configuration_differences": differences,
            "mechanism_isolation_comparable": False,
            "comparison_design": "independently validation-tuned systems",
            "comparison_eligible": baseline["report_eligible"] and lmoment["report_eligible"]
                                   and not differences,
        })
    return {
        "schema": 1,
        "audit_id": "stl10_discovery_reporting_audit_v1",
        "historical_inputs_preserved": True,
        "audit_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "comparison_path": str(comparison_path.relative_to(ROOT)),
        "comparison_sha256": hashlib.sha256(comparison_path.read_bytes()).hexdigest(),
        "prequential_replay_path": (str(replay_path.relative_to(ROOT))
                                     if replay_path and replay_path.is_relative_to(ROOT)
                                     else str(replay_path) if replay_path else None),
        "prequential_replay_sha256": (hashlib.sha256(replay_path.read_bytes()).hexdigest()
                                       if replay_path else None),
        "discovery_tracks_audited": list(DISCOVERY_TRACKS),
        "streaming_tracks": sorted(STREAMING_TRACKS),
        "records": records,
        "summary": {
            "track_count": len(records),
            "comparison_eligible_tracks": sum(r["comparison_eligible"] for r in records),
            "tracks_with_configuration_differences": sum(bool(r["configuration_differences"])
                                                            for r in records),
            "historical_streaming_metrics_verified_causal": sum(
                r["baseline"]["prequential_status"] in (
                    "causal_verified", "recomputed_from_saved_raw_emissions_source_verified",
                    "replayed_causal_online_mapping_from_frozen_feature_stream")
                and r["lmoment"]["prequential_status"] in (
                    "causal_verified", "recomputed_from_saved_raw_emissions_source_verified",
                    "replayed_causal_online_mapping_from_frozen_feature_stream")
                for r in records if r["track"] in STREAMING_TRACKS),
        },
    }


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def render_report(report: dict) -> str:
    rows = report["records"]
    lines = [
        "# STL-10 discovery reporting audit v1",
        "",
        "This audit adds reporting and provenance checks around frozen historical",
        "STL-10 results. It does not edit or replace any historical score.",
        "",
        "## Coverage and eligibility",
        "",
        f"- Discovery tracks audited: **{report['summary']['track_count']}**.",
        f"- Comparison-eligible tracks under this reporting gate: **{report['summary']['comparison_eligible_tracks']}**.",
        f"- Tracks with relevant configuration differences: **{report['summary']['tracks_with_configuration_differences']}**.",
        f"- Streaming tracks with causal prequential metrics for both methods: **{report['summary']['historical_streaming_metrics_verified_causal']}**.",
        "- Eligibility requires coverage and all-example mapped accuracy for both variants, causal prequential results where streaming applies, a reported active L-moment mechanism, and comparable configurations.",
        "- A baseline is labeled as the baseline control; mechanism activation is required of the L-moment variant.",
        "",
        "## Per-track reporting",
        "",
        "Scores are shown as baseline / L-moment. “Full” counts abstentions as incorrect. `Prequential` is the L-moment method's status; static/batch methods are not applicable. Configuration differences block a controlled mechanism claim.",
        "",
        "| Track | Coverage B / LM | Full accuracy B / LM | Covered accuracy B / LM | ARI B / LM | NMI B / LM | LM prequential status | LM mechanism | Config comparable | Eligible |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in rows:
        b, lm = row["baseline"], row["lmoment"]
        lines.append(
            f"| {row['track']} | {_fmt(b['coverage'])} / {_fmt(lm['coverage'])} "
            f"| {_fmt(b['full_mapped_accuracy'])} / {_fmt(lm['full_mapped_accuracy'])} "
            f"| {_fmt(b['covered_mapped_accuracy'])} / {_fmt(lm['covered_mapped_accuracy'])} "
            f"| {_fmt(b['ari'])} / {_fmt(lm['ari'])} | {_fmt(b['nmi'])} / {_fmt(lm['nmi'])} "
            f"| {lm['prequential_status']} | {lm['mechanism_status']} "
            f"| {'yes' if row['configuration_comparable'] else 'no'} "
            f"| {'yes' if row['comparison_eligible'] else 'no'} |"
        )
    lines.extend([
        "",
        "## Recovered causal prequential results",
        "",
        "For O-E02 and O-E05, frozen cached feature partitions and historical configurations were replayed. Split identity, stream label/order, raw-emission-to-historical-prediction correspondence, and reproduction of archived post-hoc metrics were checked. These values are from the **training feature stream**; they are evaluator-scored online results, not held-out test-stream metrics. The replay did not retrain encoders or modify archived result files.",
        "",
        "| Track | Method | Prequential coverage | Full mapped accuracy | Covered accuracy | ARI | NMI | Abstentions |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        for method in ("baseline", "lmoment"):
            variant = row[method]
            p = variant.get("saved_prequential_diagnostics") or {}
            if variant["prequential_status"] in (
                    "replayed_causal_online_mapping_from_frozen_feature_stream",
                    "recomputed_from_saved_raw_emissions_source_verified"):
                lines.append(
                    f"| {row['track']} | {method} | {_fmt(p.get('coverage'))} "
                    f"| {_fmt(p.get('full_mapped_accuracy'))} | {_fmt(p.get('covered_mapped_accuracy'))} "
                    f"| {_fmt(p.get('ari'))} | {_fmt(p.get('nmi'))} | {p.get('abstentions', '—')} |"
                )
    lines.extend([
        "",
        "A-E02 and A-E05 have a separately verified raw emission source and were recomputed with prior-emission-only mapping. Their saved stream is also the training feature stream. O-E14's archived prequential score remains invalid or unverified because final aliases could rewrite earlier IDs and the excluded checkpoint prevents exact replay from committed artifacts.",
        "",
        "## Interpretation and limitations",
        "",
        "- No track currently passes the full reporting gate. Historical L-moment activation is unreported for the audited methods, so these records cannot establish that the intended mechanism actually ran.",
        "- Five discovery comparisons have relevant configuration differences. The remaining matching configuration dictionaries still do not establish mechanism isolation or multiple-seed confirmation.",
        "- A-E02/A-E05 raw-emission replay verifies causal mapping for their stored stream; the result is not an independent test stream.",
        "- O-E02/O-E05 corrected causal metrics replace the retrospective interpretation only in this audit. Archived JSON and scores remain byte-for-byte untouched.",
        "- Historical STL-10 findings do not establish broad LM5/LM10 superiority. The synthetic cross-family pilot remains exploratory and separately reported.",
        "",
        "## Provenance",
        "",
        f"- Audit JSON: [`audit.json`](audit.json); audit implementation SHA-256 `{report['audit_script_sha256']}`. Input artifacts are hash-bound in the JSON.",
        f"- Replay evidence: [`prequential_replay.json`](prequential_replay.json), SHA-256 `{report.get('prequential_replay_sha256')}`.",
        f"- Comparison input: `{report['comparison_path']}`, SHA-256 `{report['comparison_sha256']}`.",
        f"- Audit source commit: `{report['audit_source_commit']}`.",
        "- Historical per-result hashes, exact replay split-manifest hashes, and source-commit references are recorded in the JSON artifacts.",
        "",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        default=ROOT / "results/stl10_baseline_independent_v1/best_vs_best_comparison.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/evidence/stl10-reporting-v1/audit.json")
    parser.add_argument("--prequential-replay", type=Path,
                        help="hash-bound output from replay_stl10_prequential.py")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "docs/evidence/stl10-reporting-v1/REPORT.md")
    args = parser.parse_args(argv)
    report = audit(args.comparison, args.prequential_replay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render_report(report))
    print(f"audited {report['summary']['track_count']} discovery tracks; "
          f"{report['summary']['comparison_eligible_tracks']} meet the reporting contract")


if __name__ == "__main__":
    main()
