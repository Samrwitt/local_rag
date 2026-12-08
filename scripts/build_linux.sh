#!/usr/bin/env bash
# Build a Linux one-click onedir app (PyInstaller). Must run on Linux.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -f models/all-MiniLM-L6-v2/config.json ]]; then
  echo "Vendoring MiniLM first…"
  ./scripts/vendor_minilm.sh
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
"$PY" -m pip install -q fastapi "uvicorn>=0.27" "pillow>=10" "numpy>=1.26" "watchdog>=4.0" "transformers>=4.40"
# CPU wheel keeps the stranger app smaller than a CUDA torch build.
"$PY" -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch
"$PY" -m pip install -q pyinstaller
# Ensure the freeze entry can import the stack before packaging.
"$PY" -c "import fastapi, uvicorn, torch, transformers, local_rag.server"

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

# Bundle Ollama next to the app so Shelf can start local AI without a system install.
if [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
  mkdir -p "$APP/vendor/ollama"
  cp -a "$ROOT/vendor/ollama/ollama" "$APP/vendor/ollama/ollama"
  chmod +x "$APP/vendor/ollama/ollama"
  echo "Bundled Ollama → $APP/vendor/ollama/ollama"
else
  echo "Warning: vendor/ollama/ollama missing — AI setup will ask clients to install Ollama."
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

ZIP="$HOME/Desktop/Shelf-linux.zip"
rm -f "$ZIP"
(
  cd "$ROOT/dist"
  zip -r -q "$ZIP" Shelf \
    -x "Shelf/**/__pycache__/*"
)

echo "Done."
echo "  App: $APP"
echo "  Zip: $ZIP"
echo "Double-click Shelf / Run-Shelf.sh / Shelf.desktop (or ./Shelf --browser)."
