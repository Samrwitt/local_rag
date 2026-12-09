# Implementation progress

Statuses: TODO, IN_PROGRESS, PARTIAL, IMPLEMENTED, VERIFIED, BLOCKED, FAILED.
Only VERIFIED when acceptance tests pass. Evidence beside status. See `reports/TASK_AUDIT_109.md`.

## Dashboard (109 tasks)

| Metric | Count |
|--------|------:|
| Total tasks | 109 |
| Verified | **106** |
| Implemented (unverified) | **0** |
| Partial | **2** (108 human UAT; 109 final sign-off after UAT) |
| Pending | **0** |
| Blocked | **1** (Qwen3-VL deferred) |
| **Overall verified completion** | **97.2%** (106/109) |
| **Impl+partial+verified coverage** | **99.1%** (108/109) |

| Field | Value |
|-------|-------|
| Current phase | Human UAT + final sign-off |
| Current task | Task 108 manual UAT; Task 109 after UAT |
| Latest tests | **94 OK** (per-test discover; Florence photo skipped unless `SHELF_TEST_FLORENCE=1`) |
| Real-file checks | DOCX/PDF, Pictures OCR/Florence/SigLIP/GeoCLIP, Ollama Qwen3-4B, `/api/query`, UI smoke |
| Remaining work | Human UAT 108 → final docs 109; Qwen3-VL deferred |

## Installed models (this machine)

| Model | Role | State |
|---|---|---|
| Docling 2.157 | Documents | **Verified** |
| PaddleOCR + RapidOCR + Tesseract amh/tir | OCR | **Verified** |
| MiniLM ONNX (default) | Text retrieval | **Verified** (preferred on 7.5 GiB after bench) |
| Qwen3-Embedding-0.6B | Text retrieval | **Verified** opt-in; heavier cold start |
| Qwen3-Reranker-0.6B | Rerank | **Verified** |
| SigLIP 2 Base | Visual embed | **Verified** |
| GeoCLIP | Visual geo | **Verified** opt-in (`SHELF_ENABLE_GEOCLIP=1`) |
| Florence-2 Base | Captions | **Verified** via vendored transformers-5.x patches; opt-in `SHELF_ENABLE_FLORENCE=1` |
| Qwen3-4B-Instruct Q4 | LLM | **Verified** via Ollama |
| Qwen3-VL | Vision LLM | Deferred |

## Blockers requiring human intervention
1. **Task 108** — Nontechnical UAT sign-off (`reports/TASK_108_UAT_CHECKLIST.md`).
2. **Task 109** — Final system validation after UAT (automated portion: `reports/FINAL_VALIDATION_AUTOMATED.md`).
3. **Task 29** — Qwen3-VL deferred by approval.

## Needs you
- Run Task 108 UAT checklist (launch below).
- Optional: `SHELF_USE_QWEN_EMBED=1` + full reindex for 1024-d vectors.
- Optional: `SHELF_ENABLE_FLORENCE=1` / `SHELF_ENABLE_GEOCLIP=1` when indexing photos with spare RAM.

## Launch (UAT)

```bash
cd /home/lenovo/local_rag
./Run-Shelf.sh
```

## Tests
```bash
HF_HUB_OFFLINE=1 SHELF_ENABLE_FLORENCE=0 SHELF_ENABLE_GEOCLIP=0 SHELF_ENABLE_QWEN_RERANK=0 \
  PYTHONPATH=. .venv/bin/python -m unittest discover -s tests
# Florence photo caption (slow CPU):
SHELF_TEST_FLORENCE=1 SHELF_ENABLE_FLORENCE=1 PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_nl_answer_quality.FlorenceIntegrationTests
```
