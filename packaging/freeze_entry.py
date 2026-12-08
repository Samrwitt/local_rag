#!/usr/bin/env python3
"""PyInstaller entry — imports the server stack so Analysis sees all deps."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Eager imports for the freezer (and a quick sanity check when run directly).
import fastapi  # noqa: F401
import uvicorn  # noqa: F401
import numpy  # noqa: F401
from PIL import Image  # noqa: F401

import local_rag.server  # noqa: F401
import local_rag.embedder  # noqa: F401

from desktop_app import main

if __name__ == "__main__":
    raise SystemExit(main())
