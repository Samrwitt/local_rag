# Phase 01 — File discovery and indexing

Status: PARTIAL-CLOSED (critical path); gate not fully VERIFIED

## Existing assessment
Recursive discovery, soft incomplete scans, stubs-before-embed, Watchdog, SQLite jobs. Earlier gaps: empty-file skip, unsafe size duplicates, open preview API, weak deletion, in-memory job progress, no walk cursor, no perceptual hash.

## Problems addressed
1. Empty files registered (metadata-only).
2. Duplicate confirm only via full SHA-256.
3. `/api/file` ACL (indexed / authorized_roots).
4. Soft-delete only after `confirm_path_absent`.
5. Durable job progress/checkpoint/log.
6. Watch-start reconcile.
7. Perceptual aHash near-duplicates (Pillow; no new dependency).
8. Discovery `resume_after` / `last_path` walk cursor; requeue merges into payload.
9. Broader exclusion config.

## Modified files (cumulative)
`crawl/discover.py`, `crawl/config.py`, `hashing.py`, `pipeline.py`, `indexing/absence.py`, `indexing/service.py`, `indexing/watcher.py`, `store/sqlite_store.py`, `store/__init__.py`, `server.py`, `tests/test_discovery_indexing.py`

## Test commands and actual results

```text
cd /home/lenovo/local_rag
python3 -m unittest tests.test_discovery_indexing -v
```

**Result (2026-12-09c):** 17 tests OK.

Real-file smoke (same day):
- Screenshots aHash computed; distinct screenshots Hamming distance 32 (not similar).
- `/home/lenovo/School files/passport.jpg` and Relay copy: identical aHash, `similar=True`.

## Decisions
- aHash via Pillow (already required) — no `imagehash` package.
- Walk-order resume cursor (not lexicographic path compare).
- Prefer false-negative duplicates; prefer keeping rows when absence unverified.

## Remaining limitations
- Task 6: simulated inaccessible-volume test added; live USB unplug still manual.
- Task 5: no long Watchdog soak.
- Task 9: skip/fail `reasons` counters added; UI surfacing still coarse.
- Task 2: not proven against full OS system trees.

## Next
Phase 02 metadata enrichment audit and implementation.
