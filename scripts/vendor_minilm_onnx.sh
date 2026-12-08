#!/usr/bin/env bash
# Ensure models/all-MiniLM-L6-v2-onnx exists (export from HF MiniLM if needed).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="$ROOT/models/all-MiniLM-L6-v2-onnx"
SRC="$ROOT/models/all-MiniLM-L6-v2"

if [[ -f "$ONNX/model.int8.onnx" || -f "$ONNX/model.onnx" ]]; then
  if [[ -f "$ONNX/tokenizer.json" ]]; then
    echo "ONNX MiniLM already present → $ONNX"
    du -sh "$ONNX"
    exit 0
  fi
fi

if [[ ! -f "$SRC/config.json" ]]; then
  echo "Source MiniLM missing — vendoring HF snapshot first…"
  "$ROOT/scripts/vendor_minilm.sh"
fi

PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

echo "Installing export deps (builder only)…"
"$PY" -m pip install -q onnxruntime onnx tokenizers "transformers>=4.40"
# Torch only for the one-time export.
"$PY" -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch || \
  "$PY" -m pip install -q torch

echo "Exporting ONNX MiniLM…"
"$PY" "$ROOT/scripts/export_minilm_onnx.py" --src "$SRC" --dest "$ONNX"

du -sh "$ONNX"
echo "Done. Runtime search uses $ONNX (no torch)."
