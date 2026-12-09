# Final system validation — automated portion (2026-12-09)

## Scope
All independently verifiable requirements for Shelf on this machine. Human Task 108 UAT and Qwen3-VL remain out of scope.

## Launch
```bash
cd /home/lenovo/local_rag
./Run-Shelf.sh
```
Checklist: `workflow/reports/TASK_108_UAT_CHECKLIST.md`

## Automated evidence
| Check | Result |
|---|---|
| Unit/integration suite | **94 OK** (`unittest discover -s tests`, 2026-12-09) |
| Florence-2 on real photos | Vendored `local_rag/vendor/florence2` under transformers 5.x; `SHELF_TEST_FLORENCE=1` |
| Embedding default | MiniLM ONNX preferred after cold/warm bench vs Qwen3-Embedding |
| Exclusive model load | Query path does not keep Florence/OCR/GeoCLIP loaded |
| Query embedding cache | Identical queries reuse cached vectors |
| Index model versions | `store.index_model_versions()` reports embed + schema |
| NL understanding | Broken English, typos, Amharic, follow-ups, multi-constraint |
| Answer quality | No raw score/metadata dumps; sources attached; general-knowledge abstain |
| Follow-up suggestions | API `suggestions` + UI chips (`#suggestions`) |
| API / UI e2e | FastAPI `/api/query` + UI shell smoke |
| Offline resilience | FTS survives embedding/vision failures |
| Partial closures | `tests.test_partial_closures` **11 OK** |

## Dashboard (exact)
| Status | Count |
|---|---:|
| VERIFIED | 106 |
| PARTIAL | 2 (108, 109) |
| BLOCKED | 1 (29 Qwen3-VL) |
| Total | 109 |
| Verified completion | **97.2%** |

## Remaining human intervention
1. **Task 108** — Nontechnical UAT sign-off using the checklist.
2. **Task 109** — Final human confirmation after UAT (automated evidence recorded here).
3. **Task 29** — Qwen3-VL deferred by approval.

## Dashboard links
See `workflow/PROGRESS.md` and `workflow/reports/TASK_AUDIT_109.md`.
