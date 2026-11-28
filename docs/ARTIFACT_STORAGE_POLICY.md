# Research artifact storage policy

## Goals

Keep code, experiment definitions, compact evidence, and provenance reviewable
in Git while avoiding repeated growth of the ordinary Git object database for
large run payloads. Preserve the existing repository history, including the
restored STL-10 result snapshot at `20c4747641821bc904cebdc9775b3c6023e54df4`.
This policy does not rewrite history or remove any committed artifact.

## Store in Git

- Source code, tests, launch/configuration files, protocol definitions, and
  dependency locks.
- Compact per-run metrics, aggregate tables, reports, and validation receipts
  needed to review conclusions.
- A manifest for every experiment, including source revision, config/data
  fingerprints, run identifiers, seeds, artifact URIs, byte sizes, SHA-256
  checksums, validation status, and retention class.
- Small raw examples when they are essential to understand or reproduce a
  method and do not contain restricted data.

## Store outside ordinary Git

- Checkpoints, model weights, large prediction arrays, feature caches, and
  verbose intermediate tensors.
- Re-creatable temporary files and high-volume per-step traces.
- Datasets and pretrained weights, under their own license and access rules.

For new artifacts, use a versioned object store or institutional research
archive that supports immutable object versions and stable retrieval. Store
the provider, bucket/container, object key, version ID, byte size, SHA-256,
and access/retention class in the Git-tracked manifest. Do not put credentials
or signed URLs in the repository. If no such store is provisioned for a
campaign, use Git LFS for selected large files that need GitHub distribution;
record the LFS OID and size, and keep the ordinary Git manifest and compact
summary alongside it. Git LFS is a transport option, not a substitute for
long-term institutional retention or access control.

## Validation and migration

Before accepting a transfer, verify the source and destination byte count and
SHA-256. Read the artifact back from its final location and verify it again.
Record the exact source revision and manifest in the run's verification
receipt. Keep a local or institutional second copy for artifacts whose loss
would invalidate a published result.

Do not migrate or delete the historical `results/` snapshot as part of normal
work. Any later archival copy is additive: preserve its Git-tracked bytes,
record destination object versions and checksums, and link the archive from a
new manifest. Do not use `git filter-repo`, force-push, or another history
rewriting procedure to shrink the existing repository. A future repository
size reduction requires a separately reviewed migration plan and a preserved
immutable mirror.

## Current status

The restored snapshot remains in ordinary Git as committed historical
evidence. Its manifest at
[`evidence/results-20c4747/artifact_manifest.jsonl`](evidence/results-20c4747/artifact_manifest.jsonl)
records per-file hashes and sizes; its limitations are documented in the
adjacent `LIMITATIONS.md`. This checkout has no configured external object
store, so no claim is made that the historical 1.71 GB snapshot has been
migrated. New runs should keep summaries/manifests in Git and place large
payloads in a provisioned store before scaling the campaign.
