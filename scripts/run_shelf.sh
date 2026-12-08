#!/usr/bin/env bash
# One-click Shelf launcher. Creates a venv and installs deps on first run if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

LOG="$ROOT/data/shelf-launch.log"
mkdir -p "$ROOT/data"
chmod +x "$ROOT/Run-Shelf.sh" "$ROOT/scripts/run_shelf.sh" 2>/dev/null || true

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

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
    # Heavy ML stack — try install; app can still start for UI, search needs these.
    pip install torch transformers || log "Warning: torch/transformers install failed; search may not work until they install."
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

  if [[ ! -f "$ROOT/models/all-MiniLM-L6-v2/config.json" ]]; then
    log "Note: models/all-MiniLM-L6-v2 missing — dense search needs a HF cache or vendor_minilm.sh."
  else
    log "Bundled MiniLM found — search can run offline after packages install."
  fi

  if command -v ollama >/dev/null 2>&1 || [[ -x "$ROOT/vendor/ollama/ollama" ]]; then
    log "Local AI (Ollama) found — Shelf will start it and ensure the model on launch."
  else
    log "Local AI: install Ollama from https://ollama.com/download (required for full answers)."
  fi

  echo "$py"
}

PY="$(bootstrap)"
log "Starting Shelf with $PY"
# Clear EXIT trap so a clean exec does not look like failure.
trap - EXIT
exec "$PY" "$ROOT/desktop_app.py" --browser "$@"
