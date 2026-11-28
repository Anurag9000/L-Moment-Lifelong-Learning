#!/usr/bin/env python3
"""Create a SHA-256 inventory of tracked result blobs in a Git commit.

The manifest hashes bytes streamed from the Git object database, so its content
is independent of filesystem timestamps and ignored local files. The default
scope is every tracked file under ``results/`` in the selected commit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


TRACK_RE = re.compile(r"(?:^|/)((?:O|A)-E\d{2}(?:-[A-Z]+)?)(?:/|$)")
SEED_RE = re.compile(r"(?:^|[/_-])seed(\d+)(?:$|[/_.-])", re.IGNORECASE)
VARIANTS = {"original", "baseline", "mean", "lmoment", "mom5", "mom10",
            "lm5", "lm10", "lm5_core", "lm10_core", "lm5_augment",
            "lm10_augment", "lm5_wrapper", "lm10_wrapper"}


def git(*args: str, cwd: Path) -> bytes:
    proc = subprocess.run(["git", *args], cwd=cwd, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.stdout


def parse_tree(commit: str, cwd: Path) -> dict[str, dict[str, object]]:
    raw = git("ls-tree", "-r", "-l", "-z", commit, "--", "results", cwd=cwd)
    blobs: dict[str, dict[str, object]] = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, path_bytes = record.split(b"\t", 1)
        mode, kind, oid, size = metadata.decode("ascii").split()
        if kind != "blob" or size == "-":
            raise ValueError(f"Expected sized blob for {path_bytes!r}")
        path = path_bytes.decode("utf-8", errors="surrogateescape")
        blobs[path] = {"mode": mode, "git_blob_oid": oid, "size_bytes": int(size)}
    return blobs


def parse_added_paths(parent: str, commit: str, cwd: Path) -> set[str]:
    raw = git("diff-tree", "--no-commit-id", "--raw", "-r", "-z",
              "--no-renames", parent, commit, cwd=cwd)
    fields = raw.split(b"\0")
    added: set[str] = set()
    i = 0
    while i < len(fields) - 1:
        header, path = fields[i], fields[i + 1]
        i += 2
        if not header:
            continue
        metadata = header[1:].split()
        status = metadata[-1].decode("ascii")
        decoded = path.decode("utf-8", errors="surrogateescape")
        if status != "A":
            raise ValueError(f"Snapshot commit changes a non-added path: {status} {decoded}")
        added.add(decoded)
    return added


def digest_blobs(blobs: dict[str, dict[str, object]], cwd: Path) -> dict[str, str]:
    """Hash exact blob bytes from one persistent `git cat-file --batch` process."""
    oids = sorted({str(info["git_blob_oid"]) for info in blobs.values()})
    proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=cwd,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    result: dict[str, str] = {}
    for oid in oids:
        proc.stdin.write(oid.encode("ascii") + b"\n")
        proc.stdin.flush()
        header = proc.stdout.readline().rstrip(b"\n").split()
        if len(header) != 3 or header[0].decode("ascii") != oid or header[1] != b"blob":
            proc.kill()
            raise RuntimeError(f"Unexpected cat-file response for {oid}: {header!r}")
        remaining = int(header[2])
        digest = hashlib.sha256()
        while remaining:
            chunk = proc.stdout.read(min(1024 * 1024, remaining))
            if not chunk:
                proc.kill()
                raise RuntimeError(f"Truncated Git blob {oid}")
            digest.update(chunk)
            remaining -= len(chunk)
        if proc.stdout.read(1) != b"\n":
            proc.kill()
            raise RuntimeError(f"Missing blob delimiter for {oid}")
        result[oid] = digest.hexdigest()
    proc.stdin.close()
    stderr = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc:
        raise RuntimeError(f"git cat-file failed ({rc}): {stderr.decode(errors='replace')}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("docs/evidence/results-20c4747"))
    args = parser.parse_args()
    root = Path(git("rev-parse", "--show-toplevel", cwd=Path.cwd()).decode().strip())
    commit = git("rev-parse", args.commit, cwd=root).decode().strip()
    parent = git("rev-parse", f"{commit}^", cwd=root).decode().strip()
    committed_at = git("show", "-s", "--format=%cI", commit, cwd=root).decode().strip()
    title = git("show", "-s", "--format=%s", commit, cwd=root).decode().strip()
    blobs = parse_tree(commit, root)
    if not blobs:
        raise SystemExit("No tracked results found in selected commit")
    added = parse_added_paths(parent, commit, root)
    if not added <= blobs.keys():
        raise SystemExit("Commit adds paths outside the tracked results tree")
    pt_paths = [p for p in blobs if p.lower().endswith(".pt")]
    if pt_paths:
        raise SystemExit(f"Refusing snapshot: tracked .pt files found ({len(pt_paths)})")
    if any(not p.startswith("results/") for p in added):
        raise SystemExit("Refusing snapshot: selected commit adds files outside results/")
    hashes = digest_blobs(blobs, root)

    by_group: dict[str, dict[str, int]] = {}
    tracks: set[str] = set()
    for path, info in blobs.items():
        pieces = path.split("/")
        group = pieces[1] if len(pieces) > 1 else "<root>"
        group_stats = by_group.setdefault(group, {"file_count": 0, "size_bytes": 0})
        group_stats["file_count"] += 1
        group_stats["size_bytes"] += int(info["size_bytes"])
        match = TRACK_RE.search(path)
        if match:
            tracks.add(match.group(1))

    records = []
    for path, info in sorted(blobs.items()):
        pieces = path.split("/")
        track_match = TRACK_RE.search(path)
        seed_match = SEED_RE.search(path)
        variant = next((piece.lower() for piece in pieces if piece.lower() in VARIANTS), None)
        records.append({
            "path": path,
            "experiment_id": pieces[1] if len(pieces) > 1 else "<root>",
            "track_id": track_match.group(1) if track_match else None,
            "variant_id": variant,
            "seed_id": int(seed_match.group(1)) if seed_match else None,
            "commit_disposition": "added_in_snapshot_commit" if path in added else "inherited_from_parent",
            "mode": info["mode"],
            "size_bytes": info["size_bytes"],
            "git_blob_oid": info["git_blob_oid"],
            "sha256": hashes[str(info["git_blob_oid"])],
        })

    output = (root / args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "artifact_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")

    metadata = {
        "schema_version": 1,
        "repository": str(root),
        "branch_at_capture": git("branch", "--show-current", cwd=root).decode().strip(),
        "snapshot_commit": commit,
        "snapshot_parent": parent,
        "snapshot_commit_subject": title,
        "snapshot_commit_time": committed_at,
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "all tracked Git blobs under results/ at snapshot_commit",
        "hash_basis": "SHA-256 streamed from exact Git blob content in object database",
        "tracked_result_files": len(records),
        "tracked_result_bytes": sum(int(x["size_bytes"]) for x in blobs.values()),
        "files_added_by_snapshot_commit": len(added),
        "bytes_added_by_snapshot_commit": sum(int(blobs[p]["size_bytes"]) for p in added),
        "files_inherited_from_parent": len(blobs) - len(added),
        "tracked_pt_files": len(pt_paths),
        "experiment_groups": by_group,
        "track_ids_found_in_paths": sorted(tracks),
        "tracked_pt_exclusion": "No .pt file is included in this Git snapshot; ignored local .pt files are outside the manifest scope.",
        "interpretive_limitations": [
            "Hashes establish byte identity in this Git snapshot, not correctness of the training code or reported metrics.",
            "This is an artifact inventory, not a rerun or independent reproduction of the experiments.",
            "The manifest covers tracked results/ files only; untracked, ignored, external datasets, pretrained weights, and excluded .pt checkpoints are not included.",
            "Historical result sets use different protocols and must not be pooled as one matched benchmark without the per-run configuration and evaluation audit.",
        ],
    }
    (output / "snapshot_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    limitations = [
        "# Frozen result snapshot",
        "",
        f"- Snapshot commit: `{commit}` ({title})",
        f"- Parent commit: `{parent}`",
        f"- Commit time: `{committed_at}`",
        f"- Tracked result files: {len(records):,}",
        f"- Exact Git blob bytes: {metadata['tracked_result_bytes']:,} ({metadata['tracked_result_bytes'] / 1e9:.3f} GB decimal)",
        f"- Added by the snapshot commit: {len(added):,} files / {metadata['bytes_added_by_snapshot_commit']:,} bytes",
        f"- Inherited from the parent tree: {len(blobs) - len(added):,} files",
        "- Tracked `.pt` files: 0; local ignored `.pt` files are intentionally outside scope.",
        "",
        "## Interpretation limits",
        "",
        "This inventory is a byte-level freeze of the tracked `results/` tree. It does not rerun training, prove that a result is scientifically valid, or verify that every historical command can be reproduced. The tree contains heterogeneous campaigns and protocols; comparisons must use their own manifests and limitations. The prior `.pt` exclusion means this snapshot does not contain checkpoints needed for exact model-state restoration. Dataset payloads, pretrained weights, and untracked or ignored artifacts are also outside its scope.",
        "",
        "`artifact_manifest.jsonl` records one row per tracked result blob, including exact Git blob ID, byte size, SHA-256, campaign/group identifier, and track/variant/seed identifiers when recoverable from the path. `snapshot_metadata.json` records counts, sizes, commit ancestry, and the scope boundary.",
    ]
    (output / "LIMITATIONS.md").write_text("\n".join(limitations) + "\n", encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output), "commit": commit, "files": len(records),
        "bytes": metadata["tracked_result_bytes"], "added": len(added),
        "added_bytes": metadata["bytes_added_by_snapshot_commit"],
        "tracked_pt_files": len(pt_paths), "groups": len(by_group),
        "tracks_found": len(tracks),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
