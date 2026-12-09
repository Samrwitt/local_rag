# Phase 01 — File discovery and indexing
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 1. Comprehensive file discovery
Recursively discover regular files in authorized folders. Remove the 120-file cap and general 80 MB discovery restriction; use bounded batches, register unsupported and empty files by metadata, and do not follow unsafe links.

## 2. Intelligent file exclusions
Configure exclusions for system files, caches, application data and secrets by actual paths; avoid blanket README or source-code exclusions. Validate canonical paths and symlinks.

## 3. Independent file registry
Persist basic metadata before extraction or embeddings; make files searchable immediately even when models fail.

## 4. Incremental indexing
Detect new, changed, moved, renamed and deleted files. Use size, mtime and file identity as fast indicators; avoid repeated hashing and periodically reconcile.

## 5. Automatic filesystem monitoring
Use Watchdog with debouncing, event deduplication and persistent queues; reconcile changes missed while closed.

## 6. Safe deletion and synchronization
Never infer deletion from incomplete scans, limits, permissions or disconnected drives. Track coverage and distinct statuses; confirm absence and soft-delete index entries by default.

## 7. Reliable duplicate detection
Use size and sampled hashes to shortlist, then full SHA-256 to confirm exact duplicates or moves. Use perceptual hashing for similar images; preserve separate paths.

## 8. Persistent indexing jobs
Persist job states, checkpoints and retries; recover after restarts. Fix nested non-reentrant lock cancellation deadlock; check cancellation during long operations.

## 9. Accurate indexing progress
Report discovered, registered, processing, indexed, unchanged, skipped, failed and pending separately, with reasons and partial coverage.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
