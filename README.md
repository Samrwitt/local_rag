 # Local files — trip-aware personal search

Index files on this computer, interpret place/time, then search.  
Access is **all allowed** for the running user.

## Product rules

1. **Access** — no password/permission gate; treat the host user’s files as allowed.  
2. **Indexing** — start with **selected files**; later **auto-crawl** everything within authorization.  
3. **OCR** — not stored raw. Cafe/street text is **interpreted** into language, country, city, and roles.  
4. **Photos & videos** — photos use OCR/EXIF; videos use **metadata only** (no frame/speech). A query like *“my trip info to Italy in 2019”* should return related photo, video, receipt, hotel, booking, memo, etc.

## Run

```bash
cd /home/lenovo/local_rag
python3 -m local_rag serve
```

Open http://127.0.0.1:8765

### Desktop app (for another person’s PC)

```bash
python3 desktop_app.py --browser
# or
./scripts/run_shelf.sh
# Windows: scripts\run_shelf.bat
```

Share zip (strips `.env` + `data/index.sqlite`, vendors ONNX MiniLM when present):

```bash
./scripts/vendor_minilm_onnx.sh
./scripts/build_share_zip.sh
# → ~/Desktop/Shelf/ and ~/Desktop/Shelf-app.zip
```

One-click frozen apps (build **on each OS** — PyInstaller does not cross-compile):

```bash
./scripts/build_linux.sh          # → Shelf-linux.zip
# On Windows:  .\scripts\build_windows.ps1
```

See [packaging/README.md](packaging/README.md) and `START_HERE.txt`.

```bash
python3 -m local_rag index --files /path/to/a.pdf /path/to/b.jpg
python3 -m local_rag ask "my trip info to Italy in 2019"
python3 -m local_rag gemini-check
```

### Gemini (optional polish)

Local answers always work. To upgrade:

1. **In the app:** Settings → paste your Gemini key (stored under `~/.config/shelf/`, never in share zips), or  
2. Copy `.env.example` → `.env` and set `GEMINI_API_KEY`

Mode **Auto** uses Gemini when a key is set; otherwise local.

## How indexing works

| Kind | What we take | What we store |
|---|---|---|
| Text / PDF / DOCX | Text layer | Chunks + interpreted place/time when present |
| Photo | OCR (preprocessed Tesseract) + CLIP scene tags + EXIF/GPS | Interpreted country/city/language/roles + searchable card |
| Video | Container metadata + filename only | Same trip fields — **no** frame reading |

Place interpretation: `local_rag/place.py`  
Video extract: metadata-only path in `local_rag/extract.py`  
Selected vs folder crawl: `local_rag/pipeline.py`

## Architecture (v1 modular)

Local-first pipeline (SQLite + FTS5; no Qdrant yet):

```
UI/API → query router → retrieval → store
         indexing → crawl → processing → embedding → store
         optional LLM polish only (never required)
```

| Package | Role |
|---|---|
| `crawl/` | Recursive discovery, exclusions (`data/config/crawl.json`), permission soft-fail |
| `processing/` | Per-kind pipelines → `FileRecord` (extracted vs inferred enrichment) |
| `embedding/` | MiniLM text + optional CLIP |
| `store/` | SQLite files/chunks/FTS5/vectors/jobs |
| `retrieval/` | Filename, FTS keyword, dense, metadata, RRF, rerank |
| `router/` | file lookup / semantic / trip / metadata / calc / LLM-reason |
| `indexing/` | Incremental new/modified/moved/deleted + jobs queue |
| `llm/` | Optional Gemini / OpenAI-compatible polish |
| `ops/` | Caps, `EXTRACTOR_REV`, folder limits |

See [ARCHITECTURE.md](ARCHITECTURE.md) for principles and non-goals.

## Retrieval (no generative LLM required)

```
question
  → router
  → preprocess
  → dense + BM25 + FTS5
  → RRF hybrid
  → optional rerank
  → confidence / abstain
  → verified answer (curated KB and/or indexed files)
```

Trip search keeps **one strong chunk per file** first so Italy 2019 can surface receipt + hotel + video + memo together.

## Formats

Text, PDF, DOCX, PPTX, XLSX, common images (incl. HEIC when tools available), common videos (metadata only).

Indexing uses content hashing for duplicates, skips unchanged files, and continues when one file fails.

## Optional extras

- Curated Am/En QA KB: `data/kb/curated_qa.json`  
- KB eval: `python3 -m local_rag eval`  
- **Release gate (file search):** `PYTHONPATH=. python3 -m local_rag file-eval` — exits non-zero if P@5 / MRR / abstain miss targets in `data/eval/file_search_questions.json`  
- Place false-positive smoke: `PYTHONPATH=. python3 tests/test_place_false_positives.py`  
- Cross-file links: `python3 -m local_rag relations`  
- Embedding candidates / reranker: see `local_rag/settings.py`  
- Audit notes: `AUDIT.md` / `PROBLEMS.md`  

