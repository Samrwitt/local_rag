"""Per-user Shelf settings stored outside the shareable project tree.

Gemini keys and UI prefs live under ~/.config/shelf/ (or %APPDATA%/Shelf on
Windows) so build_share_zip never ships them, even if someone zips by hand.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

_lock = threading.Lock()

DEFAULTS = {
    "gemini_api_key": "",
    "gemini_model": "",
    "answer_mode": "auto",  # auto | local | gemini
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
        # Normalize
        current["gemini_api_key"] = str(current.get("gemini_api_key") or "").strip()
        current["gemini_model"] = str(current.get("gemini_model") or "").strip()
        mode = str(current.get("answer_mode") or "auto").strip().lower()
        if mode not in {"auto", "local", "gemini"}:
            mode = "auto"
        current["answer_mode"] = mode
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return dict(current)


def public_settings() -> dict:
    """Safe for /api/info — never includes the raw key."""
    data = get_settings()
    key = (data.get("gemini_api_key") or "").strip()
    return {
        "answer_mode": data.get("answer_mode") or "auto",
        "gemini_model": data.get("gemini_model") or "",
        "gemini_key_set": bool(key),
        "gemini_key_hint": (f"…{key[-4:]}" if len(key) >= 4 else ("set" if key else "")),
        "settings_path": str(settings_path()),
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
        return str(override).strip().lower()
    return (get_settings().get("answer_mode") or "auto").strip().lower()
