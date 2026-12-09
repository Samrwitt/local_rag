# Implementation progress

Statuses: TODO, IN_PROGRESS, PARTIAL, IMPLEMENTED, VERIFIED, BLOCKED, FAILED.
Only VERIFIED when acceptance tests pass. Evidence beside status. See `reports/TASK_AUDIT_109.md`.

## Dashboard (109 + follow-on)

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
| Current phase | Phase 14 concurrent indexing + human UAT |
| Current task | Task 136 implemented; Task 108 human UAT |
| Latest tests | Concurrent suite **5 OK**; prior discover suite 94 OK |
| Real-file checks | School files fast-index; DOCX/PDF/photos earlier |
| Remaining work | Human UAT 108/136 on large folders; Task 109; Qwen3-VL deferred |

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
| Qwen3-4B-Instruct Q4 | LLM | **Verified** via Ollama |
| Qwen3-VL | Vision LLM | Deferred |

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
