# Architecture — proposed baseline
Validate against actual repository before changing code.

Discovery + authorized roots → persistent file registry → durable processing queue → type-specific extraction → metadata/full-text/semantic/visual indexes.

User question → preserve raw input → normalize/interpret context → validated intent/constraints/plan → allowlisted retrieval/calculation tools → evidence bundle → extractive template or optional LLM → verification → plain-language answer + clickable sources.

Documents: native extraction, conditional OCR, structure-aware chunks. Images: metadata, OCR, caption, visual embeddings, optional geolocation when GPS missing. Audio/video: metadata only. Original files remain unchanged.

Maintain file IDs independent of path where possible, per-stage status, source anchors, model versions, and raw vs inferred metadata. Use transactional updates and reconcile index consistency. Use stable conversation result IDs and validated filters. Secure every endpoint early.

## Decision log

### 2026-12-10 — Phase 16 performance core (scope lock)
- **Decision:** Prioritize (1) content Q&A with source citations, (2) images as metadata+OCR text only when vision costs latency, (3) rename/move/mkdir under Advanced access. Defer Florence/SigLIP/VL and smart auto-arrange.
- **Alternatives:** Always multimodal vision on images; keep filename-list answers; ship source zip for sharing.
- **Rationale:** User asked for reliable answers and org with latency first; heavy vision fought interactive speed.
- **Migration:** Enrichment never re-OCRs rich caches; extraction/language fast paths before Qwen; LLM timeout 45s; file ops gain move/mkdir.
- **Tests:** `tests.test_question_intent_answers` + `tests.test_file_actions_org` → 13 OK; live `/api/query` passport/language evidence in `reports/phase_16_performance_core.md`.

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

### 2026-12-09g — Unified multimodal local AI (Qwen3.5-0.8B)
- **Decision:** One primary generative model via Ollama — **`qwen3.5:0.8b`** (vision + tools). Centralize in `local_rag/local_ai.py` + allowlisted `ai_tools`. Disable Florence/GeoCLIP/PaddleOCR/Qwen embed/rerank/SigLIP/VL by default; keep MiniLM ONNX + FTS5 + Tesseract + native parsers. Thinking off; adaptive `num_ctx≈2048`. Skip MM for filename/count/calc. Bundle GGUF in `vendor/ai-model` and install offline on first run with UI progress (`setup_ai`). Ship Ollama 0.40+ under `vendor/ollama` (port 11435 when system 0.22 owns 11434).
- **Alternatives:** Keep Qwen3-4B + separate vision stack; ship 2B as default; network `ollama pull` on first run.
- **Rationale (measured):** On this 7.5 GiB CPU laptop, 0.8B ~8.5 s avg grounded answers vs ~19 s for `qwen3:4b-instruct`; peak process RSS during bench ~55 MiB (model in Ollama). 2B deferred (download/RAM). Old integrations retained but off.
- **Migration:** Default `SHELF_LOCAL_AI_MODEL=qwen3.5:0.8b`; packaging copies `vendor/ai-model` into zips; Win/macOS/Linux Actions vendor GGUF at build time.
- **Evidence:** `data/bench_qwen35_quality.json`, `reports/phase_15_unified_multimodal.md`; routing tests 5 OK.

### Prior package note
Existing implementation audited 2026-12-09 against this package; see `PROGRESS.md` and `reports/phase_01_report.md`.

### 2026-12-10 — Shared mutation authorization and optional semantic retrieval
- Canonical index/root authorization lives in `path_access.py`; preview and mutation paths
  reuse it. Confirmation must match an existing preview before applying an API plan.
- DenseIndex keeps all chunk rows for lexical consumers; matrix/IDs contain embedded rows only.
  Failed query embeddings remove only semantic signals. Lexical-only legacy results require
  >=0.6 token overlap; no invented semantic confidence is assigned.
- No models/dependencies/downloads added. Existing indexes need no migration.
- Evidence: seven mutation-safety tests and seven embedding-failure tests, including query API.

### 2026-12-10 — Model tools inherit attachment scope
- Bind a frozen server-selected path set in a per-invocation ContextVar. SQL predicates scope
  metadata and document/image name resolution before LIMIT. Model arguments cannot expand
  access. None preserves legacy library scope; an empty set grants no file access.
- SQL JSON array binding avoids parameter-count limits without adding dependencies. Image
  tool reads existing enrichment_json; no database migration.
- Seven focused scope tests plus five existing local-AI routing tests pass.

### 2026-12-10 — Reuse lexical preprocessing and preserve numerical precision
- DenseIndex owns one BM25 cache keyed by attachment scope; replacement snapshot discards it.
  Chunk revision triggers invalidate updates even when row count and maximum ID are unchanged.
  Automatic schema extension: three triggers and meta revision entry; no content reindex needed.
- Exact calculator parses original numeric literals with Decimal rather than binary floats;
  context rounding is disclosed, exponent/magnitude bounds keep evaluation finite.
- Existing-index profiling motivates the cache; five invalidation/ranking tests and nine
  calculator/routing tests pass. Full suite rerun required after this batch.

### 2026-12-10 — Atomic destination protection and inference endpoint consent
- Confirmed regular-file moves use atomic no-replace rename on Linux/Windows; hard-link
  reservation fallback preserves source data if unlink fails. Cross-device moves remain an
  explicit limitation. This does not replace pending durable operation journaling/undo.
- Shared inference URL validator requires external_llm consent outside loopback and rejects
  non-HTTP schemes/embedded credentials. Query route and both inference helpers enforce it.
- Corrupt/mixed embedding vectors degrade to lexical retrieval instead of breaking chat.

### 2026-12-10 — Complete-scope collection analysis
- Reuse indexed registry/chunks and local table parsers. Typed allowlisted analysis plans bind
  chat scope before enumeration; no model SQL/code or arithmetic. Persistent analysis_cache
  uses stat signatures plus content digests; same-content table copies do not double count.
- Tables preserve row/sheet/cell provenance, split explicit units/currencies and flag malformed,
  missing, conflicting-key and excluded data. Qualitative operations return attributed evidence,
  not fabricated inference. Existing index gains one lazy cache table; no dependency added.

### 2026-12-10 — Durable organization and safe undo
- Add lazy SQLite file_operations journal before filesystem changes. Persist filesystem completion
  before index synchronization; reconcile only matching recorded content after interruption.
- Copy index rows/chunks without re-extraction; relocate descendant records and chat attachments.
  Undo validates unchanged outputs, requires preview, archives copies and removes only empty
  created directories. Batch reversal runs newest operation first. Ambiguous states require review.
- File journal and analysis cache remain local index data. No originals used for mutation tests.
