"""Built-in local AI runtime (Ollama).

Shelf treats this as a core product dependency — not an optional add-on.
On launch we try to: find Ollama (bundled or system) → start it → ensure the
default model is present → report ready status for the UI.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib import error, request

from local_rag.settings import ROOT

# Prefer SHELF_OLLAMA_HOST / OLLAMA_HOST so a newer vendor binary can run
# beside an older system daemon (e.g. 127.0.0.1:11435).
def _default_base_url() -> str:
    host = (
        os.environ.get("SHELF_OLLAMA_HOST")
        or os.environ.get("OLLAMA_HOST")
        or "127.0.0.1:11434"
    ).strip()
    if host.startswith("http://") or host.startswith("https://"):
        root = host.rstrip("/")
    else:
        root = "http://" + host.rstrip("/")
    if root.endswith("/v1"):
        return root
    return root + "/v1"


DEFAULT_BASE_URL = _default_base_url()
# Unified multimodal default (Qwen3.5). Falls back via _pick_model if missing.
DEFAULT_MODEL = os.environ.get("SHELF_LOCAL_AI_MODEL", "qwen3.5:0.8b").strip() or "qwen3.5:0.8b"
INSTALL_URL = "https://ollama.com/download"

_lock = threading.Lock()
_state: dict = {
    "phase": "idle",  # idle | starting | pulling | ready | needs_install | error
    "message": "",
    "reachable": False,
    "model_ready": False,
    "model": DEFAULT_MODEL,
    "models": [],
    "base_url": DEFAULT_BASE_URL,
    "binary": None,
    "error": None,
    "updated_at": 0.0,
}
_serve_proc: subprocess.Popen | None = None


def _host_root(base_url: str | None = None) -> tuple[str, str]:
    root = (base_url or DEFAULT_BASE_URL).rstrip("/")
    if root.endswith("/v1"):
        host = root[: -len("/v1")]
        chat_base = root
    else:
        host = root
        chat_base = root.rstrip("/") + "/v1"
    return host, chat_base


def find_ollama_binary() -> str | None:
    """Prefer a Shelf-bundled Ollama, then system PATH.

    Prefer ``vendor/ollama-new`` (newer binary for Qwen3.5) over legacy
    ``vendor/ollama`` when both exist.
    """
    names = ["ollama.exe", "ollama"] if os.name == "nt" else ["ollama"]
    candidates: list[Path] = []
    for base in (ROOT, Path(getattr(sys, "_MEIPASS", ROOT))):
        for name in names:
            candidates.extend(
                [
                    base / "vendor" / "ollama-new" / "bin" / name,
                    base / "vendor" / "ollama-new" / name,
                    base / "vendor" / "ollama" / "bin" / name,
                    base / "vendor" / "ollama" / name,
                    base / "ollama" / name,
                    base / name,
                ]
            )
    # Frozen app: next to the executable
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for name in names:
            candidates.extend(
                [
                    exe_dir / "vendor" / "ollama" / name,
                    exe_dir / "ollama" / name,
                    exe_dir / name,
                ]
            )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK if os.name != "nt" else os.F_OK):
            return str(path)
    which = shutil.which("ollama")
    return which


def probe_ollama(base_url: str | None = None, timeout: float = 1.5) -> dict:
    """Check whether Ollama is reachable and list models."""
    host, chat_base = _host_root(base_url)
    tags_url = host + "/api/tags"
    try:
        req = request.Request(tags_url, method="GET")
        with request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except error.URLError as exc:
        return {
            "ok": False,
            "reachable": False,
            "error": str(getattr(exc, "reason", exc)),
            "base_url": chat_base,
            "models": [],
            "binary": find_ollama_binary(),
            "install_url": INSTALL_URL,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "reachable": False,
            "error": str(exc),
            "base_url": chat_base,
            "models": [],
            "binary": find_ollama_binary(),
            "install_url": INSTALL_URL,
        }
    models = []
    for row in data.get("models") or []:
        name = (row.get("name") or row.get("model") or "").strip()
        if name:
            models.append(name)
    return {
        "ok": True,
        "reachable": True,
        "base_url": chat_base,
        "models": models[:40],
        "suggested_model": _pick_model(models),
        "binary": find_ollama_binary(),
        "install_url": INSTALL_URL,
    }


def _pick_model(models: list[str]) -> str:
    preferred = (
        "qwen3.5:0.8b",
        "qwen3.5:2b",
        "qwen3:4b-instruct",
        "qwen3:4b",
        "qwen2.5:3b",
        "qwen2.5:7b",
        "llama3.2:3b",
        "mistral:7b",
        "qwen2.5:1.5b",
        "llama3.2",
        "qwen2.5",
    )
    lower = {m.lower(): m for m in models}
    for want in preferred:
        if want in lower:
            return lower[want]
        for key, original in lower.items():
            if key.startswith(want) or want in key:
                return original
    return models[0] if models else DEFAULT_MODEL


def model_present(models: list[str], want: str) -> bool:
    want_l = (want or "").lower().strip()
    if not want_l:
        return False
    for name in models:
        n = name.lower()
        if n == want_l or n.startswith(want_l + ":") or want_l in n:
            return True
    return False


def ollama_configured(base_url: str | None = None) -> bool:
    return bool(probe_ollama(base_url).get("reachable"))


def _set_state(**kwargs) -> dict:
    with _lock:
        _state.update(kwargs)
        _state["updated_at"] = time.time()
        return dict(_state)


def get_ai_status() -> dict:
    with _lock:
        snap = dict(_state)
    snap["install_url"] = INSTALL_URL
    snap["default_model"] = DEFAULT_MODEL
    return snap


def start_ollama_serve(binary: str | None = None) -> bool:
    """Start `ollama serve` in the background if the API is down."""
    global _serve_proc
    binary = binary or find_ollama_binary()
    if not binary:
        return False
    probe = probe_ollama()
    if probe.get("reachable"):
        return True
    env = os.environ.copy()
    # Prefer env host; keep vendor lib path for the bundled binary.
    host = (
        os.environ.get("SHELF_OLLAMA_HOST")
        or os.environ.get("OLLAMA_HOST")
        or ""
    ).strip()
    if host:
        env["OLLAMA_HOST"] = host
    lib_dir = Path(binary).resolve().parent.parent / "lib" / "ollama"
    if not lib_dir.is_dir():
        lib_dir = Path(binary).resolve().parent / "lib" / "ollama"
    if lib_dir.is_dir():
        env["LD_LIBRARY_PATH"] = str(lib_dir) + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
    try:
        _serve_proc = subprocess.Popen(
            [binary, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
    except OSError:
        return False
    deadline = time.time() + 25
    while time.time() < deadline:
        if probe_ollama(timeout=1.0).get("reachable"):
            return True
        time.sleep(0.5)
    return bool(probe_ollama(timeout=1.0).get("reachable"))


def pull_model(model: str, binary: str | None = None, timeout: int = 3600) -> dict:
    """Pull a model via the Ollama CLI (shows progress in the CLI; we wait)."""
    binary = binary or find_ollama_binary()
    model = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not binary:
        return {"ok": False, "error": "ollama binary not found", "model": model}
    env = os.environ.copy()
    host = (
        os.environ.get("SHELF_OLLAMA_HOST")
        or os.environ.get("OLLAMA_HOST")
        or ""
    ).strip()
    if host:
        env["OLLAMA_HOST"] = host
    try:
        proc = subprocess.run(
            [binary, "pull", model],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "model download timed out", "model": model}
    except OSError as exc:
        return {"ok": False, "error": str(exc), "model": model}
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "pull failed").strip().splitlines()
        return {"ok": False, "error": err[-1] if err else "pull failed", "model": model}
    return {"ok": True, "model": model}


def ensure_runtime(
    *,
    model: str | None = None,
    base_url: str | None = None,
    pull_if_missing: bool = True,
) -> dict:
    """Make local AI ready: binary → serve → model.

    Safe to call from a background thread on app startup.
    """
    want = (model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    host, chat_base = _host_root(base_url)
    binary = find_ollama_binary()
    _set_state(
        phase="starting",
        message="Starting local AI…",
        model=want,
        base_url=chat_base,
        binary=binary,
        error=None,
        reachable=False,
        model_ready=False,
    )

    if not binary:
        return _set_state(
            phase="needs_install",
            message="Install Ollama once so Shelf can answer in full sentences.",
            error="ollama_not_installed",
        )

    if not probe_ollama(chat_base, timeout=1.0).get("reachable"):
        _set_state(phase="starting", message="Starting Ollama…", binary=binary)
        if not start_ollama_serve(binary):
            return _set_state(
                phase="error",
                message="Could not start Ollama. Open a terminal and run: ollama serve",
                error="serve_failed",
                binary=binary,
            )

    probe = probe_ollama(chat_base, timeout=2.0)
    models = probe.get("models") or []
    _set_state(
        reachable=True,
        models=models,
        binary=binary,
        base_url=probe.get("base_url") or chat_base,
    )

    if model_present(models, want):
        return _set_state(
            phase="ready",
            message="Local AI ready",
            model_ready=True,
            model=want,
            models=models,
        )

    if not pull_if_missing:
        return _set_state(
            phase="needs_install",
            message=f"Model {want} is missing. Shelf will download it on setup.",
            model_ready=False,
            error="model_missing",
        )

    _set_state(
        phase="pulling",
        message=f"Downloading {want} (first time only, needs internet)…",
        model_ready=False,
    )
    result = pull_model(want, binary=binary)
    if not result.get("ok"):
        return _set_state(
            phase="error",
            message=result.get("error") or "Model download failed",
            error=result.get("error"),
            model_ready=False,
        )

    probe = probe_ollama(chat_base, timeout=2.0)
    models = probe.get("models") or []
    ready = model_present(models, want)
    return _set_state(
        phase="ready" if ready else "error",
        message="Local AI ready" if ready else "Model pull finished but model not listed",
        model_ready=ready,
        model=want,
        models=models,
        reachable=True,
        error=None if ready else "model_missing_after_pull",
    )


def ensure_runtime_async(**kwargs) -> None:
    def run():
        try:
            ensure_runtime(**kwargs)
        except Exception as exc:  # noqa: BLE001
            _set_state(phase="error", message=str(exc), error=str(exc))

    threading.Thread(target=run, daemon=True).start()
