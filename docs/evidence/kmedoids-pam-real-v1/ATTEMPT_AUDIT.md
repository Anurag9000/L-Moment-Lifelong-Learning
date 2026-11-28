# PAM real-data attempt v1 audit

This attempt is retained as an execution record and is **not counted as a
verified committed benchmark**. The v1 runner was invoked with `--help` before
it implemented command-line parsing, so it executed from an uncommitted
worktree. The manifest records the base Git revision, while its source SHA-256
was computed over the exact adapter, PAM, shared benchmark, and statistics
source bytes used at launch.

Those exact source files are preserved in `source_snapshot/`; the aggregate
hash is checked against the run receipt. The raw observations and checksums are
unchanged. A clean, versioned v2 run is required before this method is added to
the catalog's executed evidence. The v1 result must not be used as the v2 run or
as committed-source reproduction evidence.
