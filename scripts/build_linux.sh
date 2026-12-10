#!/usr/bin/env bash
# Build a Linux one-click onedir app (PyInstaller). Must run on Linux.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f models/all-MiniLM-L6-v2-onnx/model.onnx && ! -f models/all-MiniLM-L6-v2-onnx/model.int8.onnx ]]; then
  echo "Vendoring ONNX MiniLM first…"
  ./scripts/vendor_minilm_onnx.sh
fi

if [[ ! -x vendor/ollama/ollama ]]; then
  echo "Vendoring Ollama binary…"
  ./scripts/vendor_ollama.sh || echo "Warning: no Ollama binary — clients will need to install Ollama once."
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
# Ensure the freeze entry can import the stack before packaging (no torch).
"$PY" -c "import fastapi, uvicorn, onnxruntime, tokenizers, local_rag.server, local_rag.embedder"

"$PY" -m PyInstaller --noconfirm --clean "$ROOT/packaging/Shelf.spec"

APP="$ROOT/dist/Shelf"
if [[ ! -x "$APP/Shelf" ]]; then
  echo "Build failed: $APP/Shelf missing"
  exit 1
fi

# Writable data next to the binary (index, logs).
mkdir -p "$APP/data"
: > "$APP/data/selected_files.txt"
rm -f "$APP/data/index.sqlite" "$APP/data/index.sqlite-wal" "$APP/data/index.sqlite-shm" 2>/dev/null || true
# Never ship a real .env
rm -f "$APP/.env" 2>/dev/null || true
[[ -f "$ROOT/.env.example" ]] && cp -a "$ROOT/.env.example" "$APP/.env.example"

# Drop builder-only / optional weight files from the frozen tree.
rm -rf "$APP/_internal/onnx" "$APP/_internal"/onnx-*.dist-info \
  "$APP/_internal/onnxscript" "$APP/_internal"/onnxscript-*.dist-info 2>/dev/null || true
# Ship FP32 by default (index-compatible); INT8 stays in source models/ for opt-in rebuilds.
rm -f "$APP/_internal/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" 2>/dev/null || true

# Bundle Ollama next to the app so Shelf can start local AI without a system install.
if [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
  mkdir -p "$APP/vendor/ollama"
  cp -a "$ROOT/vendor/ollama/ollama" "$APP/vendor/ollama/ollama"
  chmod +x "$APP/vendor/ollama/ollama"
  if [[ -d "$ROOT/vendor/ollama/lib" ]]; then
    cp -a "$ROOT/vendor/ollama/lib" "$APP/vendor/ollama/lib"
  fi
  echo "Bundled Ollama → $APP/vendor/ollama/ollama"
else
  echo "Warning: vendor/ollama/ollama missing — AI setup will ask clients to install Ollama."
fi

# Bundle multimodal model weights (no separate download for end users).
if [[ -f "$ROOT/vendor/ai-model/model.gguf" ]]; then
  mkdir -p "$APP/vendor/ai-model"
  cp -a "$ROOT/vendor/ai-model/model.gguf" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/mmproj.gguf" ]] && cp -a "$ROOT/vendor/ai-model/mmproj.gguf" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/Modelfile" ]] && cp -a "$ROOT/vendor/ai-model/Modelfile" "$APP/vendor/ai-model/"
  [[ -f "$ROOT/vendor/ai-model/manifest.json" ]] && cp -a "$ROOT/vendor/ai-model/manifest.json" "$APP/vendor/ai-model/"
  echo "Bundled AI model → $APP/vendor/ai-model ($(du -sh "$APP/vendor/ai-model" | awk '{print $1}'))"
else
  echo "Warning: vendor/ai-model/model.gguf missing — run scripts/vendor_ai_model.sh before release."
fi

# Relocatable double-click helpers (work after unzip to any folder).
cat > "$APP/Shelf.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Shelf
Comment=Search your local files in plain language
Exec=bash -c 'cd "$(dirname "$(readlink -f "%k")")" && ./Shelf --browser'
Path=
Icon=folder
Terminal=false
Categories=Utility;Office;
StartupNotify=true
EOF
cat > "$APP/Run-Shelf.sh" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./Shelf --browser "$@"
EOF
chmod +x "$APP/Shelf" "$APP/Shelf.desktop" "$APP/Run-Shelf.sh"

cp -a "$ROOT/START_HERE.txt" "$APP/START_HERE.txt" 2>/dev/null || true

OUT_ZIP="${1:-$HOME/Desktop/Shelf-linux.zip}"
mkdir -p "$(dirname "$OUT_ZIP")"
rm -f "$OUT_ZIP"
(
  cd "$ROOT/dist"
  zip -r -q "$OUT_ZIP" Shelf \
    -x "Shelf/**/__pycache__/*"
)

echo "Done."
echo "  App: $APP"
echo "  Zip: $OUT_ZIP"
du -sh "$APP" "$OUT_ZIP" 2>/dev/null || true
echo "Double-click Shelf / Run-Shelf.sh / Shelf.desktop (or ./Shelf --browser)."
