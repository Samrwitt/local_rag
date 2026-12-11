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

## 2026-12-11 — Conditional analysis and meaning preservation
- Collection predicates are validated `RecordFilter` values, evaluated against original
  cells with Decimal/date operations. Missing or incompatible-unit predicate values are
  unknown, counted separately and prevent complete coverage claims. No SQL or code is
  generated by a model. Natural numeric thresholds and unambiguous year columns are
  supported; unsupported conditions ask for clarification before aggregation or model planning.
- Explicit named sources narrow the attached collection. Numeric follow-ups retain both
  those selected paths and row filters, intersected with the current attachment scope.
  Unknown/ambiguous filenames do not fall back to unrelated attachments.
- A model may map a requested operation to an actual schema column, but may not change
  the method or invent record deduplication keys. Source meaning must be preserved as
  well as values; numerical/citation checks alone cannot verify semantic correctness.
- The operation-result panel is rendered after refreshing chat/file metadata, because
  refreshing the chat clears that panel. Actual browser verification caught this race.
- Legacy ranking still uses the same scores and ASCII token boundaries. Query-time matching
  now extracts only query tokens from chunk text, because downstream ranking uses only their
  intersections. Filename token reuse is request-local, avoiding another persistent corpus
  cache and its invalidation/memory cost. A deterministic boundary-equivalence regression
  guards this assumption; broad-query benchmarks must also preserve ordered-source digests.

## Final-core pass — source-owned claim contract
- `grounding.py` assigns stable source IDs and content/locator-dependent evidence IDs. Model
  generation selects allowlisted passage references through a JSON schema; it cannot author
  displayed factual prose. Rendering validates every reference, exact quotations and compared
  source membership. Unsupported schema fields/inferred prose, missing source IDs and stale
  references are rejected. Relevance and semantic completeness still require evaluation.
- Deterministic label extraction records a source window that reproduces the extracted value;
  language identification is explicitly an inferred classification with method/input digest.
  Joined chunk text retains actual segment ordinals so late answers cannot cite the first chunk.
- Numerical groups carry the IDs of their contributing records, raw values, group/filter inputs,
  record digests and method. Registry counts use structured aggregate provenance rather than a
  fabricated file path. Metadata/search-only results are distinct from source-text claims.
- Collection synthesis caches only validated selections, revalidated against current evidence;
  existing free-prose cache entries are not reused. Claim/evidence/source associations persist
  in local chat metadata and source anchors remain visible after reopening a chat.
- Four previously tracked OCR weight files are removed from the Git index under the user's
  explicit no-model-weights constraint; local files remain available. Historical branches and
  commits are not rewritten. Runtime/model/index data remain local distribution assets.
- Qualitative answers distinguish deterministic label comparison and extractive summary from
  model-selected evidence. Actual document labels define comparison attributes; missing or
  conflicting values are not inferred or borrowed from another source. Summaries score all
  supplied sentences and preserve source wording within an explicit word budget. This is
  source-grounded compression, not verified abstract interpretation or causal inference.
- An ID-only model-schema candidate was rejected: it selected unrelated passages for an
  unsupported budget question. Strict answerability/reference validation remains in place.
- Dense snapshots are keyed by selected paths and chunk revision, retaining one scope at a
  time to avoid loading every library chunk for a small chat. Legacy ranking reuses the same
  immutable rows and still applies scope/metadata guards; redundant chunk SQL is eliminated.
- Safe copy undo now records `undo_archive_path` before touching the filesystem. Archives are
  placed outside active Shelf-created parent folders so later empty-folder undo can finish
  without deleting recovery bytes. Preview shows the actual archive destination. Restart recovery
  uses the recorded location; older journal payloads retain the original adjacent-archive fallback.

## Stable source identity and retained ordered analysis
- Add nullable `files.source_uid` with a partial unique index. Newly registered files receive
  an application-owned ID. Legacy rows keep their deterministic path ID until touched; a
  move stores that ID before changing the path. No full-library identity backfill is required.
  Copies receive independent identities; idempotent recovery preserves an existing copy ID.
- Retrieval snapshots join the source identity, and extraction/analysis propagate it into
  evidence and claims. Saved chat links resolve by identity through `/api/file` or `/api/source`;
  a reused old pathname cannot redirect a citation to an unrelated replacement. This resolves
  the current file, not an archived historical version. Old path-only messages remain legacy.
- Undo checks original-location filesystem and registry conflicts before moving bytes, including
  stale registry occupants. Explicit file commands bypass content follow-up answers and analytic
  keyword routing; action parsing keeps raw quoted paths rather than appended context labels.
- Ordered analysis uses Decimal least-squares fits, chronological ordering and keyed raw-value
  disagreement candidates. Source records, filtering, units, ordering domains and missing data
  remain explicit. Candidate disagreements are not automatically judged errors or resolved.
- Fast indexing honors native Office/PDF extraction unless Docling is explicitly enabled.
  Extraction policy participates in fingerprint revision 20; old results refresh incrementally.
  Cancellation drains/accounts for already-running tasks; the thread timeout is a soft notice,
  not a false claim that Python killed active extraction.
- Final retrieval profiling separates semantic scoring and keyword ranking. Filename/title
  overlap is computed once per source per request, sharing normalized query terms across
  chunks. Short BM25 queries count only requested terms; longer queries retain Counter.
  Scores and phrase/ngram contributions are unchanged. The 20-request real-index source
  digest matches the prior implementation; this is not a broad labeled retrieval benchmark.

## General question execution (2026-12-11)
- Keep working deterministic field extraction, metadata, arithmetic/table calculations and
  preview-confirmed journaled file operations. Unresolved content requests enter a separate
  bounded investigation path rather than another question-specific handler.
- `ExecutionPlan` preserves the original objective. Small known scopes can be read without a
  planner model call; structured reformulation is requested for discovery/large scopes or failed
  evidence sufficiency. The planner cannot authorize paths, code, SQL, shell or mutations.
- `InvestigationTools` holds server-selected source capabilities. Scoped FTS applies permission
  restrictions before top-k, indexed reads retain late chunks, and explicit native refresh can
  replace insufficient cache content. Original rereads require canonical authorization and an
  8MiB/file budget; request-local caching avoids repeated reads. Paragraph windows retain related
  sentences and exact source offsets. AV remains metadata only; image refresh uses OCR text only.
- `AnswerDraft` binds every generated claim to allowlisted evidence. Deterministic validation
  rejects unknown/duplicate references and new numeric assertions; the numerical backend owns
  calculations. A separate constrained local-model review checks support, relevance, negation,
  conditions, inference labels and question completeness. This is fallible entailment checking,
  explicitly not a proof or verified semantic completeness. Displayed inferences are labelled.
- Missing support permits one search/refresh/other-window recovery round. Budgets bound calls
  (five), input/schema bytes, source reads (eight), per-file text and model output. Streaming
  checks cancellation/deadline; native extraction and blocking I/O remain cooperative rather
  than forcibly killed. Coverage exposes unexamined windows and extraction warnings.
- `table_planning` handles unfamiliar wording over actual structured columns with a typed
  operation/filter plan and separate faithfulness review, then delegates to existing Decimal
  analysis. Unknown fields, changed/omitted conditions and unsupported operations clarify.
  No model-generated calculations or automatically invented deduplication keys are accepted.
- Specific failure outcomes replace unrelated passage dumping on the new production path.
  Legacy strict quote selection is retained for compatibility/baseline checks, not claimed as
  general reasoning. Saved chat metadata retains execution and calculated follow-up plans.

### Retained boundary after actual semantic failures
- Arbitrary generated paraphrases/inferences are not trusted merely because the same small model
  approves them. Actual probes produced an unrelated inference and entity-role change; even a
  minimal one-claim judge approved an unsupported relationship (5/6 development checks).
- The retained `bounded-question-v4` path selects self-contained literal source statements.
  The backend proves source-span membership, prunes extra unrelated citations, and rejects
  unsupported role-changing prose. A smaller review checks relevance, not asserted entailment.
  Deterministic calculations and explicitly method-labelled language inference remain separate.
  Abstract inference is blocked pending independent validation; this is not full general reasoning.
- Query/chat/UI scope is applied before analysis, retrieval/direct extraction and investigation.
  Folder filters use path boundaries. Known mtime changes invalidate indexed/request caches;
  source identity is rechecked, symlink redirection is denied, and changing originals are rejected.
- Launcher bootstrap executes in the parent shell so runtime-host exports survive. OLLAMA_MODELS
  defaults to Shelf's writable store, preserving explicit overrides. This fixes a reproduced
  execution-environment defect without terminating an existing user daemon or changing preferences.

## Answer presentation and labelled numeric facts
- Failed answer validation is not permission to display a per-file excerpt overview. Failure
  responses carry no unrelated claims/source cards; legacy saved diagnostics remain available
  only through a collapsed UI disclosure, preserving the stored history.
- General numeric facts bind row values to their own headers and same-document qualifiers.
  Ambiguous alignment/conflicting values decline; numeric vectors are not presented as a scalar.
  A small explicit scope can be inspected before ranking loses the relevant source. Native-read
  records use the same extractor, avoiding unnecessary model calls for explicit facts.
- Render facts independently of evidence UI. Keep relevant file links and real page/cell anchors,
  retain internal chunk/offset provenance as metadata, and HTML-escape before applying emphasis.
  Conversation focus follows successful supported answers, not discarded retrieval candidates.
- Numeric answers use natural sentences with appropriate personal/neutral phrasing. Presentation
  may normalize heading capitalization and hyphens, while evidence retains exact original labels
  and values. No unverified paraphrase or arithmetic is needed for these explicit fields.
- Labelled numeric lookup accepts an adjacent value on a separate line and can return supported
  measures with a plain missing-field statement. Bounded indexed lookup uses a total text budget
  across the explicit scope. The passport reader validates check digits for the machine-readable
  layout and cites only the identifier span. Its checked and labelled results must agree.
- A field-of-study lookup binds the answer to an explicit awarded degree statement. Different
  fields require clarification. Reviewed statements render once independently of how many
  sources support them. Explicit comparisons retain attribution within the answer.
- Use original file text as evidence. Generated search metadata and image tags can find
  candidate files but do not stand in for text in those files. Interactive OCR can refresh
  relevant images in either local answer mode, with a two-image limit and scope checks.
- Bound statements to complete source passages and require an answer to the requested question
  before showing reviewed prose. Keep failure reasons and indexing coverage out of the answer
  body. Explicit image transcription preserves its text and source separately from factual QA.
- The local reasoning pass selects allowlisted passage IDs. The backend constructs the statement
  from the original quote and deduplicates valid references before assessing completeness.
  Preserve soft-wrapped paragraphs and table notes with their source offsets. Bound prompt
  size and preserve the original question when model planning supplies retrieval hints.
