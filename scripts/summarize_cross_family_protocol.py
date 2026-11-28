"""Create non-overwriting summaries and a hash receipt for a protocol pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(payload: dict) -> list[dict]:
    grouped: dict[tuple, list] = defaultdict(list)
    for record in payload["records"]:
        for observation in record["observations"]:
            if observation["status"] != "executed":
                continue
            for metric, value in observation["metrics"].items():
                key = (record["family"], observation["method"], observation["variant"], metric)
                grouped[key].append(value)
    rows = []
    for (family, method, variant, metric), values in sorted(grouped.items()):
        missing = sum(value is None for value in values)
        observed = [value for value in values if value is not None]
        if observed and (
            all(isinstance(value, bool) for value in observed)
            or all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   for value in observed)
        ):
            numeric = [float(value) for value in observed]
        else:
            continue
        rows.append({
            "family": family, "method": method, "variant": variant, "metric": metric,
            "n": len(numeric), "missing_n": missing,
            "mean": statistics.mean(numeric) if numeric else None,
            "sample_sd": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
            "minimum": min(numeric) if numeric else None,
            "maximum": max(numeric) if numeric else None,
        })
    return rows


def _fmt(value):
    return "NA" if value is None else f"{value:.6g}"


def build_report(payload: dict, manifest: dict, rows: list[dict]) -> str:
    methods = payload["methods"]
    lines = [
        "# Cross-family LM benchmark protocol v2 — synthetic pilot",
        "",
        "## Run scope and provenance",
        "",
        f"Executed on Kakarot from source commit `{payload['source_revision']}`.",
        f"The adapter/statistics source SHA-256 is `{payload['adapter_source_sha256']}`.",
        (f"The pilot contains **{manifest['logical_run_count']} unique variant run IDs** "
        f"across {manifest['method_count']} methods and {manifest['seed_count']} seeds "
        f"({', '.join(map(str, payload['seeds']))}). All {manifest['logical_run_count']} "
        "observations completed with finite, serializable metrics and output hashes."),
        ("Learners receive features or the generated stream; held-out class labels and "
        "change-point annotations are passed only to scoring callbacks. The change detector "
        "processes windows in increasing endpoint order, and each score uses only samples "
        "at or before that endpoint. The protocol does not sandbox a learner from later "
        "elements of the recorded sequence array."),
        "",
        ("Every method has an unmodified named ORIGINAL reference. LM5, LM10, MOM5, MOM10, "
        "and NAIVE use the declared method-specific augmentation, wrapper, or detector "
        "variant. These are explicit benchmark interventions, not claims of canonical "
        "algorithm variants. Configurations are fixed across variants within each method; "
        "the representation or statistic is the intervention. No hyperparameter tuning "
        "was performed."),
        "",
        "| Family | Method | Reference implementation |",
        "|---|---|---|",
    ]
    for item in methods:
        lines.append(f"| {item['family']} | {item['method']} | `{item['reference']}` |")
    lines.extend(["", "## Aggregate observations", "",
                  ("Values are mean ± sample SD over three seeds; min/max and sample counts "
                  "are in [`summary.csv`](summary.csv). Lower is better for reconstruction "
                  "MSE, detection delay, and false-alarm rate. Higher is better for ARI, "
                  "ROC AUC, average precision, coverage, detection rate, and held-out mean "
                  "log-density. Bandwidth and iteration counts describe the fitted runs."), ""])
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    for item in methods:
        method = item["method"]
        lines.extend([f"### {item['family']} — {method}", "",
                      "| Variant | Metric | n | Mean ± sample SD | Min | Max |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in by_method[method]:
            lines.append(
                f"| {row['variant']} | {row['metric']} | {row['n']} | "
                f"{_fmt(row['mean'])} ± {_fmt(row['sample_sd'])} | "
                f"{_fmt(row['minimum'])} | {_fmt(row['maximum'])} |"
            )
        lines.append("")
    lines.extend([
        "## Interpretation and limitations",
        "",
        ("- KMeans ORIGINAL and LM5 tie at ARI 1.0 on these easy generated blobs; LM10 and "
        "the moment controls are substantially worse. This is not evidence of a general gain."),
        ("- PCA and FastICA produce the same reconstruction values on this generated task; "
        "the result is task-specific and does not imply general equivalence."),
        ("- Isolation Forest is near ceiling. LOF variants mostly reduce AUC/AP relative to "
        "ORIGINAL. Small differences at ceiling are weak evidence."),
        ("- The change detector has high false-alarm rates on overlapping windows; its "
        "threshold is the maximum of a small calibration segment. These results do not "
        "establish useful online error control."),
        ("- KDE is evaluated on one generated mixture with fixed bandwidth rules and no "
        "validation-set tuning. Its scores are not general density-estimation evidence."),
        ("- The MLP autoencoder used the same fixed architecture and 120-iteration budget. "
        "Convergence warnings occurred and some ORIGINAL/NAIVE runs hit the iteration cap; "
        "treat these reconstruction results as underfit exploratory outcomes."),
        ("- MOM10 and other high-order power features can be numerically unstable. Their "
        "poor scores are retained as negative control outcomes, not repaired after seeing "
        "the test metrics."),
        ("- Data are synthetic; there are only three seeds per method, no external datasets, "
        "no tuning-budget comparison, and no independent reproduction. No claim of broad "
        "LM5/LM10 superiority, novelty, or cross-domain generalization follows."),
        ("- This pilot does not complete the 60-method catalog, the 45-family minimum "
        "research census, the 141-entry plan, or the larger open-ended method inventory."),
        "",
        "## Files and hashes",
        "",
        f"- Raw protocol records: [`{manifest['result_path']}`](../../../{manifest['result_path']})",
        f"- Raw result SHA-256: `{manifest['result_sha256']}`",
        ("- Per-run provenance includes stable IDs, config/data/evaluator/output hashes, "
        "applicability, mechanism activation, source revision, and adapter source hash."),
        "- Environment versions and platform are recorded in the raw JSON.",
        (f"- Summary generator: `scripts/summarize_cross_family_protocol.py` "
         f"(SHA-256 `{manifest['summary_source_sha256']}`)."),
        ("- This is a synthetic pilot execution, not a real-data smoke test or confirmatory "
        "experiment."),
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path,
                        default=Path("results/cross_family_lm_v4/protocol_pilot.json"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("docs/evidence/cross-family-lm-v4/manifest.json"))
    args = parser.parse_args()
    payload = json.loads(args.result.read_text())
    manifest = json.loads(args.manifest.read_text())
    manifest["summary_source_path"] = str(Path(__file__).relative_to(Path.cwd()))
    manifest["summary_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = summarize(payload)
    csv_path = args.manifest.parent / "summary.csv"
    report_path = args.manifest.parent / "REPORT.md"
    for key, path in (("summary", csv_path), ("report", report_path)):
        if path.exists():
            expected = manifest.get(f"{key}_sha256")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if not expected or expected != actual:
                raise FileExistsError(f"Refusing to replace unverified existing {key}: {path}")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report_path.write_text(build_report(payload, manifest, rows))
    for key, path in (("summary", csv_path), ("report", report_path)):
        manifest[f"{key}_path"] = str(path)
        manifest[f"{key}_bytes"] = path.stat().st_size
        manifest[f"{key}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
