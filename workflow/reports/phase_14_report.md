# Phase 14 report — Task 136 concurrent indexing + chat (2026-12-09)

## Existing assessment
Background indexing already ran in a daemon thread with durable SQLite jobs, pause/resume/cancel, stub-before-process registration, WAL + `busy_timeout`, per-file commits, `ops.interactive` yield/throttle hooks, and progress counters including `searchable` / `chat_ready` / ETA.

## Problems
1. `_set_progress` coerced every field to `int`, dropping `stage`, `files_per_min`, `eta_seconds`, `chat_ready`, `searchable`.
2. First-run overlay hid the entire shell until the whole job finished (`body.first-run-active`).
3. `/api/query` did not enter `interactive_session` or unload exclusive indexing models.
4. Answers could sound like “not found” while files were still pending.
5. Progress UI lacked searchable / speed / ETA / compact persistent status.
6. `/api/info` listed all files into memory (very slow on ~280k-row indexes).

## Solution
- Plumb full progress fields; unlock `chat_ready` also when an existing library already has ≥5 searchable rows.
- `/api/query` wraps `interactive_session` + `release_all()` so indexing drops to one worker / waits and frees OCR/Florence/Docling RAM.
- Coverage note on answers while a job is running; soften abstain wording so we do not claim nonexistence during incomplete indexing.
- UI: compact `#index-status` bar; unlock shell after `chat_ready`; meters for searchable / remaining / speed; pause/resume/cancel on the bar.
- `/api/info` uses `COUNT(*)` instead of `list_files()`.

## Modified files
- `local_rag/server.py`
- `static/index.html`
- `tests/test_concurrent_index_chat.py` (new)
- `workflow/phases/14_concurrent_indexing.md`
- `workflow/PROGRESS.md`, `workflow/ARCHITECTURE.md`

## Tests (actual)
```bash
HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 SHELF_ENABLE_PADDLEOCR=0 \
  PYTHONPATH=. .venv/bin/python -m unittest tests.test_concurrent_index_chat -v
# Ran 5 tests in 31.322s — OK
```

## Measured performance (this machine)
| Metric | Result |
|---|---|
| Concurrent suite | 5 OK |
| Query while job marked running | HTTP 200; response includes `indexing` coverage; &lt;25 s gate |
| Incremental FTS visibility | New file searchable immediately after `index_paths` without restart |
| Interactive throttle | Workers → 1; indexing `wait_while_interactive` blocks until ask ends |
| `GET /api/job` | ~29 ms |
| `GET /api/info` (COUNT, ~280k rows) | ~4.4 s / 1.7 s / 1.3 s across 3 warm TestClient calls; uses `COUNT(*)` (no full row materialization) |
| `GET /api/job` | ~29 ms |
| Concurrent suite (rerun) | **5 OK** in 21.3 s with fast-index flags |

## Accuracy policy
OCR, visual understanding, metadata, and embeddings are **not** skipped to go faster. Responsiveness comes from background workers, interactive yield/throttle, exclusive model unload during asks, and early chat unlock.

## Limitations
- Full end-to-end soak on a multi-hour home-folder index still needs human UAT (checklist items 13–15 in `TASK_108_UAT_CHECKLIST.md`).
- On very large indexes, some API/info paths remain heavier than job polling; chat scoped to an attached folder is recommended for snappy UAT.

## Status
Task 136: **IMPLEMENTED** with automated evidence (`tests.test_concurrent_index_chat` 5 OK). Mark **VERIFIED** after human concurrent UAT on a large personal folder.
