# Shelf architecture (v1)

## Principles

- **Local-first / privacy-first** — index and search stay on this machine.
- **Retrieval-first** — answers come from indexed files (+ optional curated KB). LLM polish is optional and never required.
- **Non-destructive** — Shelf only reads user files; durable state lives in `data/index.sqlite`.
- **Incremental** — fingerprint skip, content-hash move detection, jobs table for durable queues.

## Data flow

1. **Crawl** discovers supported files under authorized roots (`data/config/crawl.json` exclusions; soft-fail on `PermissionError`).
2. **Processing** builds a `FileRecord` per kind (documents / images / AV metadata / other) with extracted vs inferred enrichment.
3. **Embedding** adds MiniLM chunk vectors and optional CLIP image vectors.
4. **Store** upserts SQLite `files` / `chunks` / `chunks_fts` / optional `jobs`.
5. **Router** classifies the query (`file_lookup`, `semantic_search`, `metadata_filter`, `trip_search`, `llm_reason`, `unsupported_calc`).
6. **Retrieval** fuses filename, FTS5 keyword, dense MiniLM, and BM25 via RRF, then confidence/abstain.

## Non-goals (this pass)

- Qdrant / remote vector DB (store is interface-ready for a later backend).
- Audio/video speech or frame analysis (metadata + filename only).
- Always-on OS-wide filesystem watcher (incremental sync first).

## Release gate

```bash
PYTHONPATH=. python3 -m local_rag file-eval
PYTHONPATH=. python3 tests/test_place_false_positives.py
```

Schema changes are additive; bump `EXTRACTOR_REV` in `local_rag/ops/limits.py` to force re-extract.
