#!/usr/bin/env bash
# Copy a local Ollama binary into vendor/ollama/ for one-click Shelf builds.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST_DIR="$ROOT/vendor/ollama"
mkdir -p "$DEST_DIR"

SRC="${1:-}"
if [[ -z "$SRC" ]]; then
  if command -v ollama >/dev/null 2>&1; then
    SRC="$(command -v ollama)"
  elif [[ -x /usr/local/bin/ollama ]]; then
    SRC=/usr/local/bin/ollama
  elif [[ -x /usr/bin/ollama ]]; then
    SRC=/usr/bin/ollama
  else
    echo "No ollama binary found on PATH."
    echo "Install from https://ollama.com/download then re-run:"
    echo "  ./scripts/vendor_ollama.sh"
    echo "Or pass a path: ./scripts/vendor_ollama.sh /path/to/ollama"
    exit 1
  fi
fi

if [[ ! -f "$SRC" ]]; then
  echo "Not a file: $SRC"
  exit 1
fi

cp -a "$SRC" "$DEST_DIR/ollama"
chmod +x "$DEST_DIR/ollama"
echo "Vendored: $DEST_DIR/ollama"
du -sh "$DEST_DIR/ollama"
"$DEST_DIR/ollama" --version 2>&1 | head -3 || true
echo "Linux one-click builds will ship this binary."
echo "Windows: on a Windows PC, copy ollama.exe to vendor/ollama/ollama.exe before build_windows.ps1."
