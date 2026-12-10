# Implementation progress

Statuses: TODO, IN_PROGRESS, PARTIAL, IMPLEMENTED, VERIFIED, BLOCKED, FAILED.
Only VERIFIED when acceptance tests pass. Evidence beside status. See `reports/TASK_AUDIT_109.md`.

## Historical dashboard (109 + follow-on; not expanded V1 acceptance)

| Metric | Count |
|--------|------:|
| Total core tasks | 109 |
| Verified | **106** |
| Partial (human) | **2** (108 UAT; 109 final sign-off) |
| Blocked | **1** (Qwen3-VL deferred) |
| **Overall verified completion** | **97.2%** (106/109) |
| Follow-on Task 136 concurrent index/chat | **IMPLEMENTED** (5 concurrent tests OK; human large-corpus UAT pending) |

| Field | Value |
|-------|-------|
| Current phase | **Phase 16 performance core** (content Q&A, image OCR/meta, rename/move) |
| Current task | Safety/fallback/cache corrections tested; next: unseen content QA and complete collection analysis |
| Latest tests | Full offline suite: **160 run, 159 passed, 1 optional vision skip** (59.176s) |
| Real-file checks | Existing index: 279,878 files / 23,559 chunks; warm retrieval ~14.6–15.4s → ~4.6–5.2s; source order unchanged for measured query |
| Remaining work | Cold/large-index latency; real multi-format QA; comprehensive analysis; operation history/recovery/undo; desktop UAT |

## Task 136 (nonblocking indexing) — evidence
- Background job thread + WAL SQLite + incremental upserts (existing).
- Progress now exposes searchable / stage / files_per_min / eta / chat_ready.
- Chat unlocks after 5 searchable files (or existing library).
- `/api/query` takes interactive priority and releases exclusive models.
- Incomplete-coverage notes when indexing still pending.
- Compact live status bar + pause/resume/cancel.
- Tests: `tests.test_concurrent_index_chat` — **5 OK** (2026-12-09).
- Report: `reports/phase_14_report.md`.

## Installed models (this machine)

| Model | Role | State |
|---|---|---|
| Docling 2.157 | Documents | **Verified** (OCR off on medium RAM fast-index) |
| PaddleOCR + RapidOCR + Tesseract amh/tir | OCR | Rapid/Tesseract preferred on ≤8 GiB |
| MiniLM ONNX (default) | Text retrieval | **Verified** |
| Qwen3-Embedding-0.6B | Text retrieval | Opt-in |
| Qwen3-Reranker-0.6B | Rerank | **Verified** |
| SigLIP 2 / GeoCLIP / Florence-2 | Vision | Opt-in / fast-index off by default |
| Qwen3.5-0.8B (bundled) | Unified multimodal LLM | **Selected** (default; vision+tools) |
| Qwen3-4B-Instruct Q4 | LLM | Retained; not default |
| Qwen3.5-2B | Multimodal LLM | Deferred (RAM/network) |
| Qwen3-VL | Vision LLM | Deferred (covered by 3.5) |

## Blockers requiring human intervention
1. **Task 108 / 136 UAT** — Chat while indexing a large real folder; checklist in `TASK_108_UAT_CHECKLIST.md`.
2. **Task 109** — Final sign-off after UAT.
3. **Task 29** — Qwen3-VL deferred.

## Launch
```bash
cd /home/lenovo/local_rag
./Run-Shelf.sh
```

## Tests
```bash
HF_HUB_OFFLINE=1 SHELF_FAST_INDEX=1 SHELF_ENABLE_FLORENCE=0 SHELF_ENABLE_PADDLEOCR=0 \
  PYTHONPATH=. .venv/bin/python -m unittest tests.test_concurrent_index_chat -v
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests
```

## 2026-12-10 current V1 verification pass
- **IMPLEMENTED; API regressions pass:** preview-bound confirmation, canonical mutation ACL,
  rejection of unknown actions and dangling-symlink conflicts. 7 API/helper tests passed.
- **IMPLEMENTED; query API regression passes:** lexical/filename retrieval survives unavailable
  embeddings and chunks without vectors. 7 failure-path tests passed.
- Evidence and exact commands: `reports/phase_16_performance_core.md` (current-run entry).
- Expanded V1 remains **PARTIAL**: historical core-task counts are not current V1 acceptance.
  Real-corpus baseline, analysis completeness, operation journal/undo and desktop UAT pending.
- **IMPLEMENTED, focused tests pass:** model tools inherit chat attachment scope; image metadata
  schema fixed. 12 tool/routing tests passed. Full model retry UAT remains pending.
- Controlled real-document embedding-failure API check: requested source **0/20 → 20/20**;
  updated median **19.477ms**, p95 **27.275ms**; benchmark script and limitations in Phase 16 report.
- Initial full suite: **133 run, 1 stale model-default assertion failed, 1 optional vision skip**.
  Assertion corrected; final regression result pending.
- **141 tests run, OK, 1 optional vision skip** at regression checkpoint before the latest
  lexical cache and Decimal batches (61.782s).
- Actual index profile identified repeated BM25 preprocessing as dominant work. Snapshot/scope
  reuse and trigger-based revision invalidation implemented; 5 cache tests pass.
- Decimal calculator preserves cents, large/small values and bounds powers; 9 focused calculator/
  routing tests pass. Full general-purpose collection analysis remains PARTIAL.
- Latest full regression: **151 run, OK, 1 optional Florence skip**, 59.266s (before final
  endpoint-consent/atomic-rename additions; affected tests follow in report).
- Comparable existing-index warm retrieval: **14.561/15.426s → 5.196/4.636s**, identical
  ordered-source digests for the measured query. Cold **14.368s → 14.713s**; peak Python RSS
  **1666.82 → 1670.00 MiB**. Targets remain unmet; no broad accuracy claim.
- Atomic destination conflict protection and non-loopback inference-consent enforcement added.
- Current phase instructions: `phases/16_core_verification.md`; V1 remains **PARTIAL**.

- Final complete offline regression: **160 run, 159 passed, 1 optional vision skip**, 59.176s.
  Includes final endpoint-consent and atomic-rename tests. `git diff --check` passed.

## V1 continuation — collection analysis
- Implemented complete-scope numeric/frequency analysis for tables, query/API/tool integration,
  explicit coverage/units/provenance, copy/key duplicate checks and persistent extraction cache.
- Eight focused tests pass, including 35-file aggregation and actual query API. Qualitative
  operations provide all-file attributed evidence; deeper synthesis and real-corpus UAT pending.
- Status: **PARTIALLY VERIFIED**, not complete general-purpose analysis. Evidence in Phase 16 report.
- Added durable operation journal, folder/file copy/rename/move, conservative recovery,
  previewed undo, batch reverse-order undo, desktop history controls and server-side cancel.
  Sixteen collection/operation tests pass; operations use real documentation copies.
- Native Office coverage caps removed; six new late-content/field-grounding regressions pass.
- Indexed exact-name path and skipped discarded KB work implemented; eleven search/API tests pass.
- Full continuation regression and real-index measurements pending; human UAT remains pending.
