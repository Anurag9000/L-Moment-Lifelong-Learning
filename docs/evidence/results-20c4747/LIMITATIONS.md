# Frozen result snapshot

- Snapshot commit: `20c4747641821bc904cebdc9775b3c6023e54df4` (Restore complete L-Moment STL-10 result artifacts)
- Parent commit: `83d616dc93fcd5e9f092334351ec77cff1367ffb`
- Commit time: `2026-11-27T22:49:00+05:30`
- Tracked result files: 27,736
- Exact Git blob bytes: 1,714,553,128 (1.715 GB decimal)
- Added by the snapshot commit: 27,072 files / 1,407,569,558 bytes
- Inherited from the parent tree: 664 files
- Tracked `.pt` files: 0; local ignored `.pt` files are intentionally outside scope.

## Interpretation limits

This inventory is a byte-level freeze of the tracked `results/` tree. It does not rerun training, prove that a result is scientifically valid, or verify that every historical command can be reproduced. The tree contains heterogeneous campaigns and protocols; comparisons must use their own manifests and limitations. The prior `.pt` exclusion means this snapshot does not contain checkpoints needed for exact model-state restoration. Dataset payloads, pretrained weights, and untracked or ignored artifacts are also outside its scope.

`artifact_manifest.jsonl` records one row per tracked result blob, including exact Git blob ID, byte size, SHA-256, campaign/group identifier, and track/variant/seed identifiers when recoverable from the path. `snapshot_metadata.json` records counts, sizes, commit ancestry, and the scope boundary.
