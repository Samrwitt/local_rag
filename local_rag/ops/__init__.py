"""Operational limits, defaults, and shared constants."""

from __future__ import annotations

from local_rag.ops.limits import (
    CHUNK_BATCH_SIZE,
    CONTENT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES,
    EMBED_BATCH_SIZE,
    EXTRACTOR_REV,
    FOLDER_INDEX_CAP,
    MAX_CHUNKS,
    PROCESS_BATCH_SIZE,
    PROCESS_TIMEOUT_S,
    PROCESS_WORKERS,
)

__all__ = [
    "CHUNK_BATCH_SIZE",
    "CONTENT_MAX_FILE_BYTES",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_FILES",
    "EMBED_BATCH_SIZE",
    "EXTRACTOR_REV",
    "FOLDER_INDEX_CAP",
    "MAX_CHUNKS",
    "PROCESS_BATCH_SIZE",
    "PROCESS_TIMEOUT_S",
    "PROCESS_WORKERS",
]
