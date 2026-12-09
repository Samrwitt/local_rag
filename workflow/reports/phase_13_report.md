# Phase 13 — Testing and evaluation

Status: PARTIAL — automated suite expanded; not yet full acceptance VERIFIED

## Test inventory (2026-12-09c)

```text
PYTHONPATH=. python3 -m unittest discover -s tests
```

**Result: 43+ OK** across:
- `test_discovery_indexing` (17)
- `test_metadata_enrichment` (5)
- `test_document_ocr` (5)
- `test_image_understanding` (3)
- `test_search_retrieval` (3)
- `test_question_understanding` (5)
- `test_analytics_security` (5)
- `test_eval_metrics` (1)
- plus `test_place_false_positives` (script style)

## Real-file checks
- Screenshots aHash / heuristic tags
- Passport near-duplicate pair
- Documents/code.docx process

## Remaining for VERIFIED
- Broader e2e conversation golden set
- Disconnected-volume deletion live test
- Performance benchmarks on user hardware
- Amharic retrieval evaluation set
