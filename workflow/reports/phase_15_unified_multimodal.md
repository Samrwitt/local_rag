# Phase 15 — Unified multimodal local AI (Qwen3.5 via Ollama)

## Goal
Gemini-like local experience through **one** multimodal model, with fast deterministic retrieval preserved. Ship the model inside the app zip (no separate end-user download). Interactive first-run progress. Win/macOS/Linux build workflows.

## Existing assessment
- Multi-model stack (Florence, GeoCLIP, Qwen embed/rerank, 4B, etc.) was too heavy for 7.5 GiB / no GPU.
- System Ollama **0.22.1** could not pull Qwen3.5; vendored **0.40.21** on `:11435`.
- Registry pull of `qwen3.5:0.8b` stalled on the last layer; completed GGUF blobs were reused + `ollama create`.

## Solution
| Piece | Detail |
|---|---|
| Model | **`qwen3.5:0.8b`** (Q8 local verify; CI ships Q4_K_S + mmproj) |
| Service | `local_rag/local_ai.py` — think=off, adaptive ctx, stream, tools |
| Tools | `ai_tools.py` — search, metadata, document, image inspect, calculate |
| Routing | `needs_multimodal()` skips count/filename/calc |
| Defaults | Heavy models off; MiniLM/FTS/Tesseract/native parsers kept |
| Bundle | `vendor/ai-model/{model,mmproj}.gguf` + Modelfile |
| First-run | UI step **Local AI** + `/api/ai/setup` → `setup_ai.ensure_bundled_model` |
| Packaging | Linux/Windows/macOS build scripts + Actions vendor GGUF |

## Measurements (this laptop, 2026-12-09/10)

| Metric | Qwen3.5-0.8B | Qwen3-4B-instruct |
|---|---|---|
| Summarize-style latency | ~8.5 s avg (quality set) | ~19.3 s (one-shot) |
| Warmup / first token path | warmup ~7 s; stream TTFT ~1.8 s | — |
| Grounded answers (6 cases) | 6/6 content hits | — |
| Structured extract | dates/names/amounts correct | — |
| Broken English | Understood meeting/budget ask | — |
| Amharic ask | Understood; answered in English (grounded) | — |
| Peak RSS (Python client) | ~55 MiB | — |
| Bundle size | ~1.0 GiB (Q8+mmproj local) | — |

Selection: **qwen3.5:0.8b** for normal operation (faster + lighter than 4B; 2B deferred).

## Tests
```bash
PYTHONPATH=. .venv/bin/python -m unittest tests.test_local_ai_unified -v   # 5 OK
SHELF_OLLAMA_HOST=127.0.0.1:11435 SHELF_LOCAL_AI_THINKING=0 \
  PYTHONPATH=. .venv/bin/python scripts/bench_qwen35_multimodal.py
# quality: data/bench_qwen35_quality.json
```

## OS workflows
- `.github/workflows/build-linux.yml` (new)
- `.github/workflows/build-windows.yml` — vendors AI model before zip
- `.github/workflows/build-macos.yml` — vendors AI model before zip

End users: unzip → open Shelf → first-run shows Local AI progress (offline copy/register) → index → chat. No separate model download step.

## Limitations
- System Ollama 0.22 still on `:11434` (needs sudo to replace); Shelf uses vendor `:11435`.
- Official registry pull of the third blob remains flaky on this network; packaging uses GGUF files.
- 2B not measured yet.
- Old heavyweight integrations disabled by default, not deleted.

## Modified / new files (high level)
`local_ai.py`, `ai_tools.py`, `setup_ai.py`, `ollama.py`, `hardware.py`, `server.py`, `answer.py`, `desktop_app.py`, `static/index.html`, packaging + build scripts, three OS workflows, benches under `data/`.
