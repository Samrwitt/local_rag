# Architecture — proposed baseline
Validate against actual repository before changing code.

Discovery + authorized roots → persistent file registry → durable processing queue → type-specific extraction → metadata/full-text/semantic/visual indexes.

User question → preserve raw input → normalize/interpret context → validated intent/constraints/plan → allowlisted retrieval/calculation tools → evidence bundle → extractive template or optional LLM → verification → plain-language answer + clickable sources.

Documents: native extraction, conditional OCR, structure-aware chunks. Images: metadata, OCR, caption, visual embeddings, optional geolocation when GPS missing. Audio/video: metadata only. Original files remain unchanged.

Maintain file IDs independent of path where possible, per-stage status, source anchors, model versions, and raw vs inferred metadata. Use transactional updates and reconcile index consistency. Use stable conversation result IDs and validated filters. Secure every endpoint early.

## Decision log

### 2026-12-09 — Audit + Phase 1 critical fixes
- **Decision:** Keep existing crawl/pipeline/store architecture; fix three critical correctness/security gaps without rebuilding.
- **Alternatives:** Full rewrite of discovery queue; always-open preview API; size-based duplicate merge.
- **Rationale:** Requirements prioritize unsafe deletion, caps, cancellation, filesystem access. Existing discovery already removed hard 120-file/80MB discovery caps; empty-file skip, size-only duplicate confirm, and unscoped `/api/file` violated TESTING.md.
- **Migration:** Empty files appear as `metadata_only`. Duplicate confirmation stricter (fewer false merges). Previews require index membership (or configured authorized_roots).
- **Tests:** discovery suite → 11 OK (later 14).

### 2026-12-09b — Safe deletion + durable job progress
- **Decision:** Soft-delete only after `confirm_path_absent`; persist job progress/checkpoints in SQLite `jobs` columns.
- **Alternatives:** Hard-delete on sync; trust `Path.exists()` alone; keep jobs memory-only.
- **Rationale:** TESTING.md forbids purge from incomplete/permission scans; AGENTS prioritize sync/security. Walk-position resume deferred.
- **Migration:** New `soft_delete_file`; jobs gain progress_json/checkpoint_json/log_json (auto-migrated).
- **Tests:** `tests.test_discovery_indexing` → 14 OK.

### 2026-12-09c — Perceptual hash, walk resume, metadata provenance
- **Decision:** aHash via Pillow (no imagehash dep); walk-order `resume_after` cursor; offline nearest-city centroids; raw vs normalized enrichment; abstain from GeoCLIP/Florence/SigLIP/Docling/Qwen until approved.
- **Rationale:** CPU-friendly local-first; AGENTS.md forbids huge unapproved deps.
- **Migration:** `files.phash`; job checkpoint `last_path` → payload `resume_after` on requeue; enrichment `raw`/`_provenance`/`nearest_city`.
- **Tests:** discovery 17 + metadata 5 + document 4 + image 3 + search 3 + question 4 ≈ **36 OK**.

### 2026-12-09d — Approved model stack (exclusive lazy load)
- **Decision:** Integrate Docling → PaddleOCR/Tesseract → Qwen3-Embedding/Reranker → SigLIP2 → GeoCLIP (opt-in) → Ollama Qwen3-4B; defer Qwen3-VL; Florence weights cached but disabled by default until transformers remote-code compatibility is fixed; keep ONNX MiniLM as default offline embedder (384-d).
- **Alternatives:** Load all models resident; replace MiniLM indexes immediately with Qwen 1024-d; force Florence on.
- **Rationale:** 7.5 GiB RAM / no GPU / ~24 GiB free disk; exclusive `local_rag.models.registry`; offline search must survive AI failures; dimension change requires explicit reindex.
- **Migration:** Optional `SHELF_USE_QWEN_EMBED=1` after reindex; `SHELF_ENABLE_FLORENCE=1` / `SHELF_ENABLE_GEOCLIP=1` opt-in; Ollama default `qwen3:4b-instruct`.
- **Tests:** **54 OK**; real-file Docling/OCR/embed/rerank/SigLIP/GeoCLIP/Ollama evidence in `reports/MODEL_INTEGRATION_REPORT.md`.

### 2026-12-09e — Florence vendored + embedding default measured
- **Decision:** Ship Florence-2 via `local_rag/vendor/florence2` (patched for transformers 5.x) without downgrading shared deps; enable by default when weights exist. Keep **MiniLM ONNX** as default embedder after CPU benchmarks; Qwen3-Embedding remains opt-in (`SHELF_USE_QWEN_EMBED=1`) requiring reindex to 1024-d.
- **Measured (this laptop):** MiniLM cold 1.2s / warm ~16ms/q / ~187 MiB RSS; Qwen3-Emb cold 28.6s / warm ~1.1s/q / ~599 MiB RSS (`data/bench_embeddings.json`).
- **Also:** Ollama chat body capped (`max_tokens`/`num_ctx`/`num_thread`) for 7.5 GiB RAM; exclusive registry unload between roles.
- **Evidence:** Florence captions on `Pictures/1.jpg` / `2.jpg`; OD boxes; NL quality tests; see `reports/MODEL_INTEGRATION_REPORT.md`.

### 2026-12-09f — Concurrent indexing + chat (Task 136)
- **Decision:** Keep single durable background job thread; fix progress plumbing; unlock UI at `chat_ready` (≥5 searchable or existing library); wrap `/api/query` in `interactive_session` + `release_all()`; surface incomplete-coverage notes; compact persistent index status bar.
- **Alternatives:** Multi-process indexer; stop all indexing during every ask; skip OCR/vision for speed.
- **Rationale:** Requirements forbid silently dropping accuracy stages; SQLite WAL already supports concurrent readers; priority scheduling is enough on 7.5 GiB CPU.
- **Migration:** None for indexes; UI unlocks earlier during first-run.
- **Tests:** `tests.test_concurrent_index_chat` → **5 OK**; report `reports/phase_14_report.md`.

### Prior package note
Existing implementation audited 2026-12-09 against this package; see `PROGRESS.md` and `reports/phase_01_report.md`.
