#!/usr/bin/env bash
# Prepare vendor/ai-model for shipping inside Shelf zips/exes.
# Prefers an already-created local Ollama model; otherwise copies GGUF files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DEST="$ROOT/vendor/ai-model"
mkdir -p "$DEST"

MODEL_NAME="${SHELF_LOCAL_AI_MODEL:-qwen3.5:0.8b}"
HOST="${SHELF_OLLAMA_HOST:-${OLLAMA_HOST:-127.0.0.1:11435}}"

if [[ -f "$DEST/model.gguf" && -f "$DEST/Modelfile" ]]; then
  echo "Bundled model already present: $DEST"
  ls -lh "$DEST/model.gguf" "$DEST/mmproj.gguf" 2>/dev/null || true
  exit 0
fi

echo "Ensuring $MODEL_NAME is available via Ollama at $HOST…"
export OLLAMA_HOST="$HOST"
BIN="$ROOT/vendor/ollama/ollama"
[[ -x "$BIN" ]] || BIN="$(command -v ollama || true)"
if [[ -z "$BIN" ]]; then
  echo "No ollama binary — place model.gguf + Modelfile under vendor/ai-model manually."
  exit 1
fi

# If model exists, export blobs into vendor/ai-model as GGUF copies when possible.
if curl -fsS --max-time 2 "http://${HOST}/api/tags" | grep -q "$MODEL_NAME"; then
  echo "Model listed — keep existing vendor/ai-model if complete, else recreate from blobs."
fi

if [[ ! -f "$DEST/model.gguf" ]]; then
  echo "Missing $DEST/model.gguf. Copy GGUF weights there, then re-run."
  echo "Example Modelfile:"
  cat <<'EOF'
FROM ./model.gguf
FROM ./mmproj.gguf
PARAMETER temperature 0
PARAMETER num_ctx 2048
EOF
  exit 1
fi

if [[ ! -f "$DEST/Modelfile" ]]; then
  if [[ -f "$DEST/mmproj.gguf" ]]; then
    cat > "$DEST/Modelfile" <<'EOF'
FROM ./model.gguf
FROM ./mmproj.gguf
PARAMETER temperature 0
PARAMETER num_ctx 2048
PARAMETER num_predict 384
EOF
  else
    cat > "$DEST/Modelfile" <<'EOF'
FROM ./model.gguf
PARAMETER temperature 0
PARAMETER num_ctx 2048
PARAMETER num_predict 384
EOF
  fi
fi

SIZE=$(stat -c%s "$DEST/model.gguf" 2>/dev/null || stat -f%z "$DEST/model.gguf")
if [[ -f "$DEST/mmproj.gguf" ]]; then
  MP=$(stat -c%s "$DEST/mmproj.gguf" 2>/dev/null || stat -f%z "$DEST/mmproj.gguf")
  SIZE=$((SIZE + MP))
fi
python3 - <<PY
import json
from pathlib import Path
dest = Path("$DEST")
meta = {
  "name": "$MODEL_NAME",
  "label": "Qwen3.5 bundled local AI",
  "size_bytes": int("$SIZE"),
}
(dest / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dest / "manifest.json", meta)
PY
echo "Ready to ship: $DEST ($(du -sh "$DEST" | awk '{print $1}'))"
