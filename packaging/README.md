# Shipping Shelf to another PC

Shelf runs **on their computer** and only sees **their** files.

## Do not ship

- Your `.env` (secrets / Gemini key)
- Your `data/index.sqlite` (personal search index)
- Anything under `~/.config/shelf/` (their machine gets its own settings)

`scripts/build_share_zip.sh` and the PyInstaller builders strip these automatically.

## Easiest share: source zip (Python required once)

```bash
./scripts/vendor_minilm_onnx.sh      # once — ONNX MiniLM for offline search
./scripts/build_share_zip.sh
```

Writes:

- `~/Desktop/Shelf/` — ready folder  
- `~/Desktop/Shelf-app.zip` — what to send  

First run needs network for a small `pip` install (`onnxruntime`, etc. — **no torch**).
Search works offline when `models/all-MiniLM-L6-v2-onnx` is in the zip.

## One-click apps (no system Python)

PyInstaller **cannot cross-compile**. Build on each OS.

### Linux (this machine)

```bash
./scripts/vendor_minilm_onnx.sh
./scripts/build_linux.sh
```

Produces `dist/Shelf/` and `~/Desktop/Shelf-linux.zip`.
Strangers unzip → double-click `Shelf` or `Shelf.desktop`.

### Windows (must run on Windows)

```powershell
.\scripts\build_windows.ps1
```

Produces `dist\Shelf\` and `Desktop\Shelf-windows.zip`.
Strangers unzip → double-click `Shelf.exe` or `Run-Shelf.bat`.

### macOS (GitHub Actions or a Mac)

```bash
# On a Mac:
./scripts/build_macos.sh
# Or: Actions → “Build macOS Shelf” → Run workflow
```

Produces `Shelf-macos-arm64.zip` (Apple Silicon) and `Shelf-macos-intel.zip`.
Strangers unzip → double-click `Run-Shelf.command`. Install Ollama once if prompted.

## Local AI (required for full answers)

Shelf ships a **unified multimodal model** (`qwen3.5:0.8b`) inside the zip — no separate model download for users.

1. Put the Ollama binary in `vendor/ollama/` (`ollama` / `ollama.exe`) and the GGUF pack in `vendor/ai-model/` (`model.gguf`, optional `mmproj.gguf`, `Modelfile`).
   - Local: `scripts/vendor_ollama.sh` + place/reuse GGUFs, then `scripts/vendor_ai_model.sh`
   - CI: `scripts/ci_vendor_ai_model.py` during Windows / macOS / Linux workflows
2. On first launch the UI shows **Local AI** progress while Shelf copies/registers the bundled weights offline.
3. Settings → **Set up / repair AI** re-runs that flow.
4. Overview / metadata / counts / calc stay extractive (no LLM). Deep document questions use the multimodal model with tools.
5. Heavyweight models (Florence, GeoCLIP, PaddleOCR, Qwen embed/rerank, etc.) stay available but **off by default**.
6. Cloud Gemini stays under Advanced only — not the default pitch.

## Release check

```bash
PYTHONPATH=. python3 -m local_rag file-eval
```

## Notes

- Trash / clear in the app wipes the search cache only — never their real files.
- Prefer the build scripts over hand-zipping the project folder.
- Optional: `SHELF_EMBED_QUANT=1` uses the smaller INT8 ONNX model; default FP32 matches the old torch index.
- Optional: `SHELF_ENABLE_CLIP=1` turns photo CLIP back on (needs torch — not for the lean beta zip).
