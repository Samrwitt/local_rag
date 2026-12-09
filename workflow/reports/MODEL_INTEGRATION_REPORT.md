# Model integration report — 2026-12-09

## Hardware (measured)

| Resource | Value |
|---|---|
| CPU | 8 threads (i7-class), profile `medium` |
| GPU | None (CPU torch `2.15.0+cpu`) |
| RAM | 7.5 GiB total; ~1.6–2.9 GiB available under load |
| Disk free (after cleanup) | ~24–30 GiB (was 18 GiB; freed unused HF + pip cache) |

Policy: exclusive lazy load via `local_rag.models.registry` — unload before switching roles. ONNX MiniLM stays outside the exclusive registry so offline FTS/semantic search survives AI failures.

## Licenses & sources

| Component | Source | License | Status |
|---|---|---|---|
| Docling 2.157 | PyPI / docling-project | MIT | **Verified** on real DOCX + PDF invoice |
| PaddleOCR 2.10 + paddlepaddle 3.2 CPU | PyPI + paddle CPU index | Apache-2.0 | **Verified** on real PNG + synthetic invoice image |
| Tesseract + amh/tir tessdata | system + `models/tessdata` | Apache-2.0 | **Verified** eng+amh+tir langs |
| RapidOCR | via Docling | Apache-2.0 | Available as OCR fallback |
| Qwen3-Embedding-0.6B | Hugging Face | Apache-2.0 | **Verified** 1024-d multilingual vectors |
| Qwen3-Reranker-0.6B | Hugging Face | Apache-2.0 | **Verified** CausalLM yes/no scores |
| Florence-2 Base | Hugging Face + vendored `local_rag/vendor/florence2` | MIT | **Verified** captions on real photos under transformers 5.x (`SHELF_ENABLE_FLORENCE=1`) |
| SigLIP 2 Base | Hugging Face | Apache-2.0 | **Verified** 768-d image/text embeds |
| GeoCLIP 1.3 | PyPI | MIT | **Verified** estimate on photo; opt-in `SHELF_ENABLE_GEOCLIP=1` |
| Qwen3-4B-Instruct Q4_K_M | Ollama local | Apache-2.0 | **Verified** generate; default `DEFAULT_MODEL` |
| Qwen3-VL | — | — | **Deferred** per approval |

## Performance samples (CPU)

| Action | Result |
|---|---|
| Docling DOCX `code.docx` | ~5.5k chars, tables/structure markdown |
| Docling PDF invoice | 8419 chars, 5 tables |
| PaddleOCR synthetic invoice line | exact text recovery |
| Qwen3 embed 3 short texts | ~25 s cold load + encode; shape `(3,1024)` |
| Qwen3 rerank 3 candidates | Italy photos **0.98** vs grocery **0.0001** |
| SigLIP image embed | shape `(768,)` |
| GeoCLIP on `Pictures/1.jpg` | lat/lon ~9.03, 38.75 (low conf ~0.05) — marked inferred |
| Ollama `qwen3:4b-instruct` | “Hello!”; ~12 s including load |

## Integration points

- `local_rag/extract.py` — Docling for office/PDF; multi-OCR; Florence/GeoCLIP hooks
- `local_rag/embedder.py` — MiniLM default; Qwen via `SHELF_USE_QWEN_EMBED=1` / `SHELF_EMBED_BACKEND=qwen`
- `local_rag/rerank.py` — prefers Qwen3-Reranker when cached
- `local_rag/ollama.py` — default `qwen3:4b-instruct`
- `local_rag/models/*` — registry + per-model loaders

## Embedding benchmark (2026-12-09)

| Model | Cold start | Approx RSS | Decision |
|---|---|---|---|
| MiniLM ONNX | ~1.2 s | ~187 MB | **Default** |
| Qwen3-Embedding-0.6B | ~28 s | ~599 MB | Opt-in only |

## Remaining model limitations

1. Qwen embeddings are **1024-d** — existing MiniLM **384-d** indexes need reindex when switching (`SHELF_USE_QWEN_EMBED=1`).
2. RAM-constrained laptop: exclusive registry + query path must not keep Florence/OCR/Docling loaded during interactive search (verified).
3. GeoCLIP estimates are weak-confidence; keep opt-in.
4. Qwen3-VL deferred.
5. Florence OD / dense caption remain opt-in due to CPU load (~20s+ cold).
