# Phase 03 — Document understanding and OCR
Read ../../AGENTS.md and ../TESTING.md. Audit existing implementation first. Each task requires tests and evidence.

## 18. Comprehensive document extraction
Use Docling, PyMuPDF and format-specific parsers for PDF, DOCX, XLSX, PPTX, TXT, CSV, Markdown, HTML, JSON and code. Preserve page, slide, sheet and section references.

## 19. Intelligent OCR processing
Evaluate PaddleOCR for supported languages and Tesseract for Amharic/Tigrinya. Extract usable native text first; OCR scanned pages and text-bearing images only.

## 20. OCR preprocessing and quality improvement
Apply orientation correction, deskewing, resizing and noise/contrast adjustments when beneficial. Preserve bounding boxes and confidence.

## 21. Multilingual document understanding
Detect language and choose suitable extraction settings; preserve original text including English and Amharic.

## 22. Structured information extraction
Extract tables, dates, names, addresses and monetary amounts with cell/section provenance. Preserve units, currencies and relationships.

## 23. Intelligent document chunking
Replace fixed 40-chunk truncation with complete structure-aware batched chunking; retain headings, tables and source offsets.

## 24. Document processing quality control
Track encrypted, corrupt, unsupported, partial and failed extraction separately. Cache successful work and retain basic file retrieval despite errors.

## Phase gate
Run relevant unit, integration and regression tests. Record actual commands/results and blockers in the phase report. Update progress only from evidence. Do not mark incomplete requirements verified.
