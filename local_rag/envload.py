"""Load `.env` from the project root without requiring python-dotenv."""

from __future__ import annotations

import os
from pathlib import Path

from local_rag.settings import ROOT


def load_dotenv(path: Path | None = None) -> Path | None:
    env_path = path or (ROOT / ".env")
    if not env_path.is_file():
        return None
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        # Always apply .env values so key rotations take effect on restart.
        if key:
            os.environ[key] = value
    return env_path
