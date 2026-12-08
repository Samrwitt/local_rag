#!/usr/bin/env bash
# Copy the local MiniLM snapshot into models/ so strangers can search offline.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/models/all-MiniLM-L6-v2"
HF_ID="sentence-transformers/all-MiniLM-L6-v2"
CACHE_ROOT="${HF_HOME:-$HOME/.cache/huggingface}/hub"
CACHE_DIR="$CACHE_ROOT/models--sentence-transformers--all-MiniLM-L6-v2"

echo "Vendoring MiniLM → $DEST"

if [[ ! -d "$CACHE_DIR/snapshots" ]]; then
  echo "HF cache missing for $HF_ID"
  echo "Download once (needs network):"
  echo "  PYTHONPATH=$ROOT python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('$HF_ID')\""
  exit 1
fi

SNAP="$(find "$CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
if [[ -z "$SNAP" || ! -e "$SNAP/config.json" ]]; then
  echo "No usable snapshot under $CACHE_DIR/snapshots"
  exit 1
fi

mkdir -p "$ROOT/models"
rm -rf "$DEST"
# Follow HF symlinks so the folder is self-contained.
mkdir -p "$DEST"
rsync -aL "$SNAP/" "$DEST/"

if [[ ! -f "$DEST/config.json" ]]; then
  echo "Vendor failed: config.json missing in $DEST"
  exit 1
fi

du -sh "$DEST"
echo "Done. Search will load from models/all-MiniLM-L6-v2 (no HF download)."
