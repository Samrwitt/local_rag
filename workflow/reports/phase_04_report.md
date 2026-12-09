# Phase 04 — Image understanding and visual search

Status: PARTIAL — CLIP opt-in + heuristics; Florence/SigLIP/Qwen3-VL not adopted

## Existing assessment
OCR preprocess, opt-in CLIP scene tags + embeddings, clip_vector column, hybrid visual retrieval in verified.py, aHash near-duplicates.

## Problems addressed
1. Scene tags not labeled as inferred.
2. No fallback tags when CLIP disabled.
3. Missing regression that registry survives vision/embed failures.

## Solution
| Change | File |
|---|---|
| Inferred wording + heuristic tags | `vision.py` |
| Store visual_tags in raw enrichment | `extract.py` |
| Tests | `tests/test_image_understanding.py` |

## Test commands and actual results

```text
PYTHONPATH=. python3 -m unittest tests.test_image_understanding -v
```

(Run with full suite in same session.)

## Decisions
- Florence-2, SigLIP 2, Qwen3-VL: **BLOCKED** pending dependency/model approval (AGENTS.md).
- Keep CLIP opt-in (`SHELF_ENABLE_CLIP`); default path uses OCR + heuristics + EXIF.

## Remaining limitations
- No generative captions without Florence/Qwen.
- Visual vectors only when CLIP enabled and torch present.
- Heuristic tags are weak vs trained vision models.

## Next
Phase 05 search/retrieval audit.
