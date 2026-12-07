"""Resource limits — indexing must not thrash the machine."""

from __future__ import annotations

import os

EXTRACTOR_REV = "14"
DEFAULT_MAX_FILES = int(os.environ.get("SHELF_MAX_FILES", "400"))
DEFAULT_MAX_FILE_BYTES = int(os.environ.get("SHELF_MAX_FILE_BYTES", str(80 * 1024 * 1024)))
FOLDER_INDEX_CAP = int(os.environ.get("SHELF_FOLDER_CAP", "80"))
MAX_CHUNKS = int(os.environ.get("SHELF_MAX_CHUNKS", "40"))
ENABLE_CLIP_ON_FOLDER = os.environ.get("SHELF_CLIP_ON_FOLDER", "0") == "1"
