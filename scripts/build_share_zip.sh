#!/usr/bin/env bash
# Build a clean shareable Shelf zip for another person's PC.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Desktop/Shelf}"
ZIP="${2:-$HOME/Desktop/Shelf-app.zip}"

echo "Building share package → $DEST"
rm -rf "$DEST"
mkdir -p "$DEST/data" "$DEST/scripts" "$DEST/packaging" "$DEST/static"

rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.env' \
  --exclude 'data/index.sqlite' \
  --exclude 'data/index.sqlite-*' \
  --exclude 'data/shelf-launch.log' \
  --exclude 'tests' \
  "$ROOT/local_rag" "$DEST/"

rsync -a "$ROOT/static/" "$DEST/static/"
# Ship KB + eval suite; never ship a personal index.
mkdir -p "$DEST/data"
rsync -a --delete \
  --exclude 'index.sqlite' \
  --exclude 'index.sqlite-*' \
  --exclude 'shelf-launch.log' \
  "$ROOT/data/" "$DEST/data/"
cp -a "$ROOT/desktop_app.py" "$ROOT/requirements.txt" "$ROOT/README.md" "$ROOT/.env.example" "$DEST/"
cp -a "$ROOT/START_HERE.txt" "$DEST/" 2>/dev/null || true
cp -a "$ROOT/scripts/run_shelf.sh" "$ROOT/scripts/run_shelf.bat" "$DEST/scripts/"
cp -a "$ROOT/packaging/Shelf.desktop" "$ROOT/packaging/README.md" "$DEST/packaging/"
[[ -f "$ROOT/AUDIT.md" ]] && cp -a "$ROOT/AUDIT.md" "$DEST/" || true
[[ -f "$ROOT/PROBLEMS.md" ]] && cp -a "$ROOT/PROBLEMS.md" "$DEST/" || true

# Empty index placeholders (search starts blank on their machine).
: > "$DEST/data/selected_files.txt"
rm -f "$DEST/data/index.sqlite" "$DEST/data/index.sqlite-wal" "$DEST/data/index.sqlite-shm"

# One-click starters (double-click / Terminal).
cat > "$DEST/Run-Shelf.sh" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./scripts/run_shelf.sh "$@"
EOF
chmod +x "$DEST/Run-Shelf.sh" "$DEST/scripts/run_shelf.sh"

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

rm -f "$ZIP"
(
  cd "$(dirname "$DEST")"
  zip -r -q "$(basename "$ZIP")" "$(basename "$DEST")" \
    -x "$(basename "$DEST")/.venv/*" \
    -x "$(basename "$DEST")/**/__pycache__/*"
)

echo "Done."
echo "  Folder: $DEST"
echo "  Zip:    $ZIP"
echo "Tell them: unzip → open START_HERE.txt → run from Terminal (not only double-click)."
