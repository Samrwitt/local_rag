# Candidate models and tools
Benchmark on actual target hardware and real English/Amharic files. Verify model and dependency licenses, download size and offline availability before installation. Do not load everything concurrently. Reuse existing components if they meet requirements.

| Function | Candidate | Reference | Integration status (2026-12-09) |
|---|---|---|---|
| Filesystem monitoring | Watchdog | https://python-watchdog.readthedocs.io/ | Present |
| Metadata | ExifTool | https://exiftool.org/ | Pillow EXIF path present |
| Media metadata | FFprobe | https://ffmpeg.org/ffprobe.html | Metadata-only AV |
| Offline geography | GeoNames | https://www.geonames.org/ | Centroids / country polygons |
| Visual geolocation | GeoCLIP | https://github.com/VicenteVivan/geo-clip | Installed; opt-in `SHELF_ENABLE_GEOCLIP=1` |
| Documents | Docling / PyMuPDF | https://docling-project.github.io/docling/ | **Docling verified**; legacy parsers fallback |
| OCR | PaddleOCR; Tesseract Amharic/Tigrinya | PaddleOCR; tesseract | **Verified**; tessdata in `models/tessdata` |
| Image descriptions | Florence-2 Base | https://huggingface.co/microsoft/Florence-2-base | **Verified** via vendored patches (`local_rag/vendor/florence2`); opt-in `SHELF_ENABLE_FLORENCE=1` |
| Visual embeddings | SigLIP 2 Base | https://huggingface.co/google/siglip2-base-patch16-224 | **Verified** |
| Optional visual QA | Qwen3-VL 2B | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct | **Deferred** |
| Text embeddings | MiniLM ONNX (default); Qwen3-Embedding-0.6B opt-in | sentence-transformers MiniLM / Qwen HF | **Verified**; bench prefers MiniLM on 7.5 GiB (`SHELF_USE_QWEN_EMBED=1` for Qwen) |
| Reranking | Qwen3-Reranker-0.6B | https://huggingface.co/Qwen/Qwen3-Reranker-0.6B | **Verified** (CausalLM yes/no) |
| Local multimodal LLM | Qwen3.5-0.8B | Ollama `qwen3.5:0.8b` (bundled GGUF) | **Selected default**; vision+tools; thinking off |
| Local LLM (legacy) | Qwen3-4B-Instruct | Ollama `qwen3:4b-instruct` | Retained; opt-in |
| Local runtime | Ollama ≥0.40 | https://ollama.com | Vendor binary; system 0.22 fallback on :11434 |
| Query normalization | SymSpell, RapidFuzz, dateparser, spaCy/custom rules, Pydantic | — | RapidFuzz via OCR stack; preprocess rules |
| Storage/search | SQLite, FTS5, R*Tree, vector index | https://www.sqlite.org/fts5.html | Present |
| Calculations | Python, Pandas, SQL, OpenPyXL | — | Lightweight numeric path; Pandas available via Docling |
| UI/API | FastAPI; optional MapLibre | https://fastapi.tiangolo.com/ | Present |

Exclusive lazy loading: `local_rag.models.registry`. Details: `reports/MODEL_INTEGRATION_REPORT.md`.

## 2026-12-11 — Demonstrated answering role

Qwen3.5:0.8b remains the only answering/planning model used in this pass. No model/dependency
was added. Current answering uses bounded task interpretation, source-aligned statement
selection and relevance review; deterministic backend tools own calculations. Free-form
inferred factual prose is not accepted on the model's own entailment judgment: an actual
minimal pilot approved an unsupported relationship. Broader semantic planning and actual
real-document questions remain partially verified/failed, as recorded in
`reports/general_question_pipeline.md`. This role restriction does not change the existing
opt-in model inventory or imply that all advertised candidate capabilities were demonstrated.
