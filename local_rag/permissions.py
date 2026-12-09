"""Local consent for Advanced access.

Covers file and folder actions the user asks for: rename, move, copy,
create folders, and arranging. Never deletes. Never implied — the user
must explicitly continue after seeing the terms summary.
"""

from __future__ import annotations

import json
from pathlib import Path

from local_rag.settings import DATA_DIR

PERMISSIONS_PATH = DATA_DIR / "config" / "permissions.json"

_DEFAULT = {
    "file_modify": False,
    "asked_file_modify": False,
    # Explicit opt-in before personal evidence is sent to cloud Gemini.
    "external_llm": False,
    "asked_external_llm": False,
}


def load_permissions() -> dict:
    if not PERMISSIONS_PATH.is_file():
        return dict(_DEFAULT)
    try:
        raw = json.loads(PERMISSIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(_DEFAULT)
    out = dict(_DEFAULT)
    out.update({k: bool(raw.get(k, out[k])) for k in _DEFAULT})
    return out


def save_permissions(update: dict) -> dict:
    current = load_permissions()
    for key in _DEFAULT:
        if key in update:
            current[key] = bool(update[key])
    PERMISSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PERMISSIONS_PATH.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    return current


def can_modify_files() -> bool:
    return bool(load_permissions().get("file_modify"))
