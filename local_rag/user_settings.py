"""Per-user Shelf settings stored outside the shareable project tree.

Prefs live under ~/.config/shelf/ (or %APPDATA%/Shelf on Windows) so
build_share_zip never ships them, even if someone zips by hand.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from local_rag.ollama import DEFAULT_BASE_URL, DEFAULT_MODEL

_lock = threading.Lock()

DEFAULTS = {
    "gemini_api_key": "",
    "gemini_model": "",
    # Product default: always use built-in local AI (Ollama). Extractive is fallback only.
    "answer_mode": "ollama",  # ollama | local | gemini
    "ollama_base_url": DEFAULT_BASE_URL,
    "ollama_model": DEFAULT_MODEL,
    # First-launch wizard (welcome → optional full index → chat).
    "onboarding_complete": False,
}


def settings_dir() -> Path:
    override = (os.environ.get("SHELF_CONFIG_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "Shelf"
    xdg = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
    if xdg:
        return Path(xdg) / "shelf"
    return Path.home() / ".config" / "shelf"


def settings_path() -> Path:
    return settings_dir() / "settings.json"


def _read() -> dict:
    path = settings_path()
    if not path.is_file():
        return dict(DEFAULTS)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(DEFAULTS)
    if not isinstance(data, dict):
        return dict(DEFAULTS)
    out = dict(DEFAULTS)
    out.update({k: data[k] for k in DEFAULTS if k in data})
    return out


def get_settings() -> dict:
    with _lock:
        return _read()


def save_settings(update: dict) -> dict:
    with _lock:
        current = _read()
        for key in DEFAULTS:
            if key in update and update[key] is not None:
                current[key] = update[key]
        current["gemini_api_key"] = str(current.get("gemini_api_key") or "").strip()
        current["gemini_model"] = str(current.get("gemini_model") or "").strip()
        current["ollama_base_url"] = (
            str(current.get("ollama_base_url") or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
        )
        current["ollama_model"] = (
            str(current.get("ollama_model") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        )
        mode = str(current.get("answer_mode") or "ollama").strip().lower()
        if mode in {"auto", "default", "llm"}:
            mode = "ollama"
        if mode not in {"local", "ollama", "gemini"}:
            mode = "ollama"
        current["answer_mode"] = mode
        current["onboarding_complete"] = bool(current.get("onboarding_complete"))
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return dict(current)


def public_settings() -> dict:
    """Safe for /api/info — never includes the raw Gemini key."""
    from local_rag.ollama import get_ai_status, probe_ollama

    data = get_settings()
    key = (data.get("gemini_api_key") or "").strip()
    ollama = probe_ollama(data.get("ollama_base_url") or DEFAULT_BASE_URL)
    ai = get_ai_status()
    return {
        "answer_mode": data.get("answer_mode") or "ollama",
        "gemini_model": data.get("gemini_model") or "",
        "gemini_key_set": bool(key),
        "gemini_key_hint": (f"…{key[-4:]}" if len(key) >= 4 else ("set" if key else "")),
        "ollama_base_url": data.get("ollama_base_url") or DEFAULT_BASE_URL,
        "ollama_model": data.get("ollama_model") or DEFAULT_MODEL,
        "ollama_reachable": bool(ollama.get("reachable") or ai.get("reachable")),
        "ollama_models": ollama.get("models") or ai.get("models") or [],
        "ollama_suggested_model": ollama.get("suggested_model") or DEFAULT_MODEL,
        "ai": ai,
        "settings_path": str(settings_path()),
        "onboarding_complete": bool(data.get("onboarding_complete")),
    }


def resolved_gemini_key(override: str | None = None) -> str:
    if override and str(override).strip():
        return str(override).strip()
    env = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env:
        return env
    return (get_settings().get("gemini_api_key") or "").strip()


def resolved_answer_mode(override: str | None = None) -> str:
    if override and str(override).strip():
        mode = str(override).strip().lower()
    else:
        mode = (get_settings().get("answer_mode") or "ollama").strip().lower()
    if mode in {"auto", "default", "llm", ""}:
        return "ollama"
    return mode


def resolved_ollama(base_url: str | None = None, model: str | None = None) -> tuple[str, str]:
    data = get_settings()
    url = (base_url or data.get("ollama_base_url") or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    mid = (model or data.get("ollama_model") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not url.endswith("/v1") and not url.endswith("/v1/"):
        # Keep OpenAI-compatible chat path.
        if url.rstrip("/").endswith("11434"):
            url = url.rstrip("/") + "/v1"
    return url, mid
