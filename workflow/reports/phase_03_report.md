# Phase 03 — Document understanding and OCR

Status: **PARTIAL → largely VERIFIED for tasks 18–19**; remaining structured/eval gaps tracked in TASK_AUDIT_109.

## Existing assessment
pdftotext + pdftoppm/Tesseract OCR, DOCX/PPTX/XLSX parsers, vision preprocess. Docling/PaddleOCR previously deferred.

## Problems
1. Heuristic-only document extraction vs structure-aware Docling.
2. English-only system tessdata (no Amharic).
3. No PaddleOCR path.

## Solution
- Docling preferred for PDF/DOCX/PPTX/XLSX with exclusive lazy load; legacy parsers fallback.
- PaddleOCR → RapidOCR → Tesseract cascade (`models/ocr_engine.py`).
- Bundled `models/tessdata` with eng+amh+tir.
- Structured fields + heading-aware chunking retained.

## Modified files
`local_rag/extract.py`, `local_rag/vision.py`, `local_rag/models/*`, `models/tessdata/*`, tests.

## Tests (actual)
```bash
PYTHONPATH=. .venv/bin/python -m unittest tests.test_document_ocr tests.test_model_stack
# OK
# Real: Documents/code.docx via Docling; invoice PDF tables; PaddleOCR on Pictures/rn.png + synth invoice
```

## Limitations
- Florence captions not used for scanned pages (separate image phase).
- Bounding boxes/confidence from Paddle not yet persisted as first-class columns.

## Next
Phase 04 Florence unblock; broaden VERIFIED via UAT.
