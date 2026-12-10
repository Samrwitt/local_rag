#!/usr/bin/env bash
# Build a macOS one-click onedir app (PyInstaller). Must run on macOS.
# Usage:
#   ./scripts/build_macos.sh
#   ./scripts/build_macos.sh /tmp/Shelf-macos.zip
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_ZIP="${1:-$HOME/Desktop/Shelf-macos.zip}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script must run on macOS (PyInstaller cannot cross-compile)."
  exit 1
fi

if [[ ! -f models/all-MiniLM-L6-v2-onnx/model.onnx && ! -f models/all-MiniLM-L6-v2-onnx/model.int8.onnx ]]; then
  echo "Vendoring ONNX MiniLM first…"
  ./scripts/vendor_minilm_onnx.sh
fi

PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  python3 -m venv "$ROOT/.venv"
  PY="${ROOT}/.venv/bin/python"
fi

"$PY" -m pip install -q -U pip
"$PY" -m pip install -q fastapi "uvicorn>=0.27" "pillow>=10" "numpy>=1.26" "watchdog>=4.0" \
  "onnxruntime>=1.17" "tokenizers>=0.15"
"$PY" -m pip install -q pyinstaller
"$PY" -c "import fastapi, uvicorn, onnxruntime, tokenizers, local_rag.server, local_rag.embedder"

"$PY" -m PyInstaller --noconfirm --clean "$ROOT/packaging/Shelf.spec"

APP="$ROOT/dist/Shelf"
if [[ ! -x "$APP/Shelf" ]]; then
  echo "Build failed: $APP/Shelf missing"
  exit 1
fi

mkdir -p "$APP/data"
: > "$APP/data/selected_files.txt"
rm -f "$APP/data/index.sqlite" "$APP/data/index.sqlite-wal" "$APP/data/index.sqlite-shm" 2>/dev/null || true
rm -f "$APP/.env" 2>/dev/null || true
[[ -f "$ROOT/.env.example" ]] && cp -a "$ROOT/.env.example" "$APP/.env.example"

rm -rf "$APP/_internal/onnx" "$APP/_internal"/onnx-*.dist-info \
  "$APP/_internal/onnxscript" "$APP/_internal"/onnxscript-*.dist-info 2>/dev/null || true
rm -f "$APP/_internal/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" 2>/dev/null || true

# Optional: ship a Darwin Ollama binary when present (not cross-copied from Linux).
if [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
  mkdir -p "$APP/vendor/ollama"
  cp -a "$ROOT/vendor/ollama/ollama" "$APP/vendor/ollama/ollama"
  chmod +x "$APP/vendor/ollama/ollama"
  echo "Bundled Ollama → $APP/vendor/ollama/ollama"
else
  echo "Warning: vendor/ollama/ollama missing — Mac users install Ollama once from ollama.com."
fi

# Bundle multimodal model (same weights on every OS).
if [[ -f "$ROOT/vendor/ai-model/model.gguf" ]]; then
  mkdir -p "$APP/vendor/ai-model"
  cp -a "$ROOT/vendor/ai-model/model.gguf" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/mmproj.gguf" ]] && cp -a "$ROOT/vendor/ai-model/mmproj.gguf" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/Modelfile" ]] && cp -a "$ROOT/vendor/ai-model/Modelfile" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/manifest.json" ]] && cp -a "$ROOT/vendor/ai-model/manifest.json" "$APP/vendor/ai-model/"
  echo "Bundled AI model → $APP/vendor/ai-model ($(du -sh "$APP/vendor/ai-model" | awk '{print $1}'))"
else
  echo "Warning: vendor/ai-model/model.gguf missing — CI should vendor before packaging."
fi

# Double-clickable launcher for Finder.
cat > "$APP/Run-Shelf.command" <<'EOF'
#!/bin/bash
cd "$(dirname "$0")"
# Clear Gatekeeper quarantine on first run (unsigned beta builds).
xattr -dr com.apple.quarantine . 2>/dev/null || true
exec ./Shelf --browser "$@"
EOF
cat > "$APP/Run-Shelf.sh" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./Shelf --browser "$@"
EOF
chmod +x "$APP/Shelf" "$APP/Run-Shelf.sh" "$APP/Run-Shelf.command"

cp -a "$ROOT/START_HERE.txt" "$APP/START_HERE.txt" 2>/dev/null || true

mkdir -p "$(dirname "$OUT_ZIP")"
rm -f "$OUT_ZIP"
(
  cd "$ROOT/dist"
  zip -r -q "$OUT_ZIP" Shelf \
    -x "Shelf/**/__pycache__/*"
)

ARCH="$(uname -m)"
echo "Done."
echo "  Arch: $ARCH"
echo "  App:  $APP"
echo "  Zip:  $OUT_ZIP"
du -sh "$APP" "$OUT_ZIP" 2>/dev/null || true
echo "Mac testers: unzip → double-click Run-Shelf.command (or ./Shelf --browser)."
echo "If macOS blocks it: right-click → Open, or: xattr -cr /path/to/Shelf"
