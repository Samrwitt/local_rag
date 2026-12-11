#!/usr/bin/env bash
# One-click Shelf launcher. Creates a venv and installs deps on first run if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$ROOT/data/ollama-models}"

LOG="$ROOT/data/shelf-launch.log"
mkdir -p "$ROOT/data"
chmod +x "$ROOT/Run-Shelf.sh" "$ROOT/scripts/run_shelf.sh" 2>/dev/null || true

# Keep logs on stderr (+ file), separate from helper command output.
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG" >&2; }

pause_if_needed() {
  # When launched by double-click, the window often closes before they can read errors.
  if [[ -t 0 ]]; then
    return
  fi
  echo
  echo "Shelf stopped. Read the message above, or open: $LOG"
  echo "Press Enter to close…"
  read -r _ || true
}

trap 'ec=$?; if [[ $ec -ne 0 ]]; then log "Failed (exit $ec). See START_HERE.txt"; pause_if_needed; fi' EXIT

pick_python() {
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    echo "$ROOT/.venv/bin/python"
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return
  fi
  echo ""
}

need_install() {
  local py="$1"
  ! "$py" -c "import fastapi, uvicorn, PIL, numpy" >/dev/null 2>&1
}

bootstrap() {
  local py
  py="$(pick_python)"
  if [[ -z "$py" ]]; then
    log "No python3 found."
    log "Install it, then retry:"
    log "  sudo apt update && sudo apt install -y python3 python3-venv python3-pip"
    log "Full steps: open START_HERE.txt in this folder."
    exit 1
  fi

  if need_install "$py"; then
    log "First run: setting up virtualenv + packages (needs network)…"
    if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
      if ! python3 -m venv "$ROOT/.venv"; then
        log "Could not create .venv. On Ubuntu/Debian install: sudo apt install -y python3-venv"
        exit 1
      fi
    fi
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
    pip install --upgrade pip
    pip install -r "$ROOT/requirements.txt"
    py="$ROOT/.venv/bin/python"
    log "Setup done."
  elif [[ -x "$ROOT/.venv/bin/python" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
    py="$ROOT/.venv/bin/python"
  fi

  if [[ ! -f "$ROOT/.env" && -f "$ROOT/.env.example" ]]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    log "Created .env from example — optional: set GEMINI_API_KEY, or use Settings in the app."
  fi

  if [[ -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.onnx" || -f "$ROOT/models/all-MiniLM-L6-v2-onnx/model.int8.onnx" ]]; then
    log "Bundled ONNX MiniLM found — search can run offline after packages install."
  else
    log "Note: models/all-MiniLM-L6-v2-onnx missing — run scripts/vendor_minilm_onnx.sh before shipping."
  fi

  if command -v ollama >/dev/null 2>&1 || [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
    log "Local AI (Ollama) found — Shelf will start it and ensure the model on launch."
  else
    log "Local AI: install Ollama from https://ollama.com/download (required for full answers)."
  fi

  # Prefer vendor Ollama ≥0.40 for Qwen3.5. If an older system daemon owns
  # :11434, run the vendor binary on :11435 instead.
  if [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
    VEND_VER="$("$ROOT/vendor/ollama/ollama" --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
    SYS_VER="$(curl -fsS --max-time 1 http://127.0.0.1:11434/api/version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
    NEED_NEW=0
    if [[ -n "$VEND_VER" ]]; then
      # Use vendor host when system is missing or older than 0.40.
      if [[ -z "$SYS_VER" ]]; then
        NEED_NEW=1
      else
        SYS_MAJOR="${SYS_VER%%.*}"
        SYS_MINOR="$(echo "$SYS_VER" | cut -d. -f2)"
        if [[ "$SYS_MAJOR" -lt 0 ]] || { [[ "$SYS_MAJOR" -eq 0 ]] && [[ "${SYS_MINOR:-0}" -lt 40 ]]; }; then
          NEED_NEW=1
        fi
      fi
    fi
    if [[ "$NEED_NEW" -eq 1 ]]; then
      export SHELF_OLLAMA_HOST="${SHELF_OLLAMA_HOST:-127.0.0.1:11435}"
      export OLLAMA_HOST="$SHELF_OLLAMA_HOST"
      if ! curl -fsS --max-time 1 "http://${SHELF_OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
        log "Starting vendor Ollama $VEND_VER on $SHELF_OLLAMA_HOST…"
        mkdir -p "$ROOT/data"
        nohup env OLLAMA_HOST="$SHELF_OLLAMA_HOST" \
          LD_LIBRARY_PATH="$ROOT/vendor/ollama/lib/ollama:${LD_LIBRARY_PATH:-}" \
          "$ROOT/vendor/ollama/ollama" serve >>"$ROOT/data/ollama-serve.log" 2>&1 &
        sleep 2
      fi
      log "Local AI host: $SHELF_OLLAMA_HOST (Qwen3.5-capable)"
    fi
  fi

  SHELF_PYTHON="$py"
}

# Run in this shell: command substitution discards the runtime host exports.
bootstrap
log "Starting Shelf with $SHELF_PYTHON"
# Clear EXIT trap so a clean exec does not look like failure.
trap - EXIT
exec "$SHELF_PYTHON" "$ROOT/desktop_app.py" --browser "$@"
