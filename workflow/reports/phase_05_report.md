# Phase 05 — Text embeddings, search and retrieval

Status: PARTIAL — MiniLM ONNX + FTS5 + RRF present; Qwen embedding/reranker not adopted

## Existing assessment
ONNX MiniLM embeddings, FTS5, reciprocal rank fusion, metadata filters, visual CLIP retrieval (opt-in), verified retrieval pipeline with confidence/fallback.

## Problems addressed
1. FTS phrase / email query construction weak.
2. Missing focused unit tests for FTS phrase, RRF, library filters.

## Solution
| Change | File |
|---|---|
| Phrase + email FTS MATCH builder | `store/sqlite_store.py` |
| Tests | `tests/test_search_retrieval.py` |

## Test commands and actual results

```text
PYTHONPATH=. python3 -m unittest tests.test_search_retrieval -v
```

**Result:** 3 OK.

## Decisions
- Keep MiniLM-L6-v2 ONNX as default (CPU-friendly, offline).
- Qwen3-Embedding / Qwen3-Reranker: **not installed** pending benchmark approval.
- RRF already used in `retrieval/verified.py`.

## Remaining limitations
- Amharic semantic quality limited on MiniLM vs multilingual Qwen.
- No learned reranker; heuristic confidence only.
- Exact substring outside FTS tokenization still soft.

## Next
Phase 06 question understanding.
