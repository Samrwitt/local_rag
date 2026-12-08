#!/usr/bin/env bash
# Build a clean shareable Shelf zip for another person's PC.
# Never ships .env or data/index.sqlite. Vendors MiniLM when available.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Desktop/Shelf}"
ZIP="${2:-$HOME/Desktop/Shelf-app.zip}"

echo "Building share package → $DEST"

# Prefer offline ONNX MiniLM in the zip (skips HF/torch for strangers).
if [[ ! -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.onnx" && ! -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" ]]; then
  if [[ -x "$ROOT/scripts/vendor_minilm_onnx.sh" ]]; then
    echo "Vendoring ONNX MiniLM into models/…"
    "$ROOT/scripts/vendor_minilm_onnx.sh" || echo "Warning: ONNX MiniLM vendor skipped."
  fi
fi

rm -rf "$DEST"
mkdir -p "$DEST/data" "$DEST/scripts" "$DEST/packaging" "$DEST/static" "$DEST/models"

rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.env' \
  --exclude '.env.*' \
  --exclude 'data/index.sqlite' \
  --exclude 'data/index.sqlite-*' \
  --exclude 'data/shelf-launch.log' \
  --exclude 'data/config' \
  --exclude 'tests' \
  --exclude 'dist' \
  --exclude 'build' \
  "$ROOT/local_rag" "$DEST/"

rsync -a "$ROOT/static/" "$DEST/static/"
# Ship KB + eval suite; never ship a personal index or user config.
mkdir -p "$DEST/data"
rsync -a --delete \
  --exclude 'index.sqlite' \
  --exclude 'index.sqlite-*' \
  --exclude 'shelf-launch.log' \
  --exclude 'config' \
  --exclude '*.sqlite' \
  "$ROOT/data/" "$DEST/data/"

# Bundled ONNX embedding model (offline search, no torch).
mkdir -p "$DEST/models"
if [[ -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.onnx" || -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" ]]; then
  rsync -a --delete "$ROOT/models/all-MiniLM-L6-v2-onnx/" "$DEST/models/all-MiniLM-L6-v2-onnx/"
  cp -a "$ROOT/models/README.md" "$DEST/models/README.md" 2>/dev/null || true
else
  echo "ONNX MiniLM not bundled — run scripts/vendor_minilm_onnx.sh before shipping." > "$DEST/models/README.md"
fi

# Bundled Ollama for local AI (Linux binary when present).
mkdir -p "$DEST/vendor/ollama"
if [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
  cp -a "$ROOT/vendor/ollama/ollama" "$DEST/vendor/ollama/ollama"
  chmod +x "$DEST/vendor/ollama/ollama"
elif [[ -f "$ROOT/vendor/ollama/ollama.exe" ]]; then
  cp -a "$ROOT/vendor/ollama/ollama.exe" "$DEST/vendor/ollama/ollama.exe"
fi
cp -a "$ROOT/vendor/ollama/README.md" "$DEST/vendor/ollama/README.md" 2>/dev/null || true

cp -a "$ROOT/desktop_app.py" "$ROOT/requirements.txt" "$ROOT/README.md" "$ROOT/.env.example" "$DEST/"
cp -a "$ROOT/START_HERE.txt" "$DEST/" 2>/dev/null || true
cp -a "$ROOT/scripts/run_shelf.sh" "$ROOT/scripts/run_shelf.bat" "$DEST/scripts/"
cp -a "$ROOT/scripts/vendor_minilm.sh" "$DEST/scripts/" 2>/dev/null || true
cp -a "$ROOT/scripts/vendor_ollama.sh" "$DEST/scripts/" 2>/dev/null || true
cp -a "$ROOT/packaging/Shelf.desktop" "$ROOT/packaging/README.md" "$DEST/packaging/"
[[ -f "$ROOT/packaging/Shelf.spec" ]] && cp -a "$ROOT/packaging/Shelf.spec" "$DEST/packaging/" || true
[[ -f "$ROOT/AUDIT.md" ]] && cp -a "$ROOT/AUDIT.md" "$DEST/" || true
[[ -f "$ROOT/PROBLEMS.md" ]] && cp -a "$ROOT/PROBLEMS.md" "$DEST/" || true

# Empty index placeholders (search starts blank on their machine).
: > "$DEST/data/selected_files.txt"
rm -f "$DEST/data/index.sqlite" "$DEST/data/index.sqlite-wal" "$DEST/data/index.sqlite-shm"
rm -f "$DEST/.env"
rm -rf "$DEST/data/config" "$DEST/.shelf-user"

# One-click starters (double-click / Terminal).
cat > "$DEST/Run-Shelf.sh" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./scripts/run_shelf.sh "$@"
EOF
chmod +x "$DEST/Run-Shelf.sh" "$DEST/scripts/run_shelf.sh"
chmod +x "$DEST/scripts/vendor_minilm.sh" 2>/dev/null || true

# Windows double-click entry (same as scripts\run_shelf.bat).
cp -a "$ROOT/Run-Shelf.bat" "$DEST/Run-Shelf.bat" 2>/dev/null || cat > "$DEST/Run-Shelf.bat" <<'EOF'
@echo off
cd /d "%~dp0"
call "%~dp0scripts\run_shelf.bat" %*
EOF

cat > "$DEST/Shelf-START.sh" <<'EOF'
#!/usr/bin/env bash
# Double-click friendly: opens a terminal log if needed, then starts Shelf.
cd "$(dirname "$0")"
if [[ ! -x ./scripts/run_shelf.sh ]]; then
  chmod +x ./scripts/run_shelf.sh ./Run-Shelf.sh 2>/dev/null || true
fi
exec ./scripts/run_shelf.sh "$@"
EOF
chmod +x "$DEST/Shelf-START.sh"

# Desktop shortcut that points at this folder.
cat > "$DEST/Shelf.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Shelf
Comment=Search your local files in plain language
Exec=bash -c 'cd "$DEST" && ./scripts/run_shelf.sh'
Path=$DEST
Icon=folder
Terminal=false
Categories=Utility;Office;
StartupNotify=true
EOF
chmod +x "$DEST/Shelf.desktop"

# Final hygiene sweep (in case anything slipped past rsync).
find "$DEST" -name '.env' -type f -delete
find "$DEST" -name 'index.sqlite' -type f -delete
find "$DEST" -name 'index.sqlite-*' -type f -delete
find "$DEST" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

rm -f "$ZIP"
(
  cd "$(dirname "$DEST")"
  zip -r -q "$(basename "$ZIP")" "$(basename "$DEST")" \
    -x "$(basename "$DEST")/.venv/*" \
    -x "$(basename "$DEST")/**/__pycache__/*" \
    -x "$(basename "$DEST")/.env" \
    -x "$(basename "$DEST")/**/index.sqlite" \
    -x "$(basename "$DEST")/**/index.sqlite-*"
)

echo "Done."
echo "  Folder: $DEST"
echo "  Zip:    $ZIP"
if [[ -f "$DEST/models/all-MiniLM-L6-v2-onnx/model.onnx" || -f "$DEST/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" ]]; then
  echo "  MiniLM: ONNX bundled (offline search OK after pip install — no torch)"
else
  echo "  MiniLM: NOT bundled — run scripts/vendor_minilm_onnx.sh before shipping"
fi
echo "Tell them: unzip → open START_HERE.txt."
echo "Do NOT ship your .env or data/index.sqlite (this script already strips them)."
