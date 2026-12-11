"""Resource limits — indexing must not thrash the machine.

Discovery is unlimited by default. Processing runs in bounded batches.
"""

from __future__ import annotations

import os

EXTRACTOR_REV = "16"


def prefer_native_documents() -> bool:
    # An explicit deep-parser opt-in wins; otherwise honor the hardware-selected
    # fast profile instead of loading Docling before native Office/PDF parsers.
    deep=os.environ.get('SHELF_ENABLE_DOCLING','').strip().lower()
    if deep in {'1','true','yes','on'}:return False
    return os.environ.get('SHELF_FAST_INDEX','0').strip().lower() in {'1','true','yes','on'}


def extraction_revision(path) -> str:
    from pathlib import Path
    suffix=Path(path).suffix.lower()
    mode='fast-native' if prefer_native_documents() else ('docling-off' if os.environ.get('SHELF_ENABLE_DOCLING')=='0' else 'deep-preferred')
    if suffix in {'.pdf','.docx','.pptx','.xlsx','.xlsm'}:
        base='20-pptx-paragraphs' if suffix=='.pptx' else ('20-xlsx-format' if suffix in {'.xlsx','.xlsm'} else '20-written-coverage')
        return base+':'+mode
    return '17-written-coverage' if Path(path).suffix.lower() in {'.pdf', '.docx', '.xlsx', '.xlsm', '.pptx', '.txt', '.md', '.markdown', '.csv', '.json', '.html', '.htm', '.rst', '.log'} else EXTRACTOR_REV

# None / 0 = unlimited discovery. Prefer batching over hard caps.
def _optional_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in {"", "0", "none", "unlimited", "-1"}:
        return None
    return int(raw)


DEFAULT_MAX_FILES = _optional_int("SHELF_MAX_FILES", None)  # unlimited discovery
# Content extraction size soft limit (metadata still registered for larger files).
CONTENT_MAX_FILE_BYTES = int(os.environ.get("SHELF_CONTENT_MAX_FILE_BYTES", str(500 * 1024 * 1024)))
# Legacy alias — discovery no longer skips by this; processing may.
DEFAULT_MAX_FILE_BYTES = CONTENT_MAX_FILE_BYTES
FOLDER_INDEX_CAP = _optional_int("SHELF_FOLDER_CAP", None)  # unlimited unless set
# Soft batch size for embedding / progress, not a hard document truncate.
CHUNK_BATCH_SIZE = int(os.environ.get("SHELF_CHUNK_BATCH", "64"))
MAX_CHUNKS = _optional_int("SHELF_MAX_CHUNKS", None)  # None = keep all chunks (batched embed)
PROCESS_BATCH_SIZE = int(os.environ.get("SHELF_PROCESS_BATCH", "32"))
EMBED_BATCH_SIZE = int(os.environ.get("SHELF_EMBED_BATCH", "32"))
PROCESS_WORKERS = max(1, int(os.environ.get("SHELF_PROCESS_WORKERS", "2")))
PROCESS_TIMEOUT_S = int(os.environ.get("SHELF_PROCESS_TIMEOUT", "180"))
ENABLE_CLIP_ON_FOLDER = os.environ.get("SHELF_CLIP_ON_FOLDER", "0") == "1"
SAMPLE_HASH_BYTES = int(os.environ.get("SHELF_SAMPLE_HASH_BYTES", str(2_000_000)))
FULL_HASH_MAX_BYTES = int(os.environ.get("SHELF_FULL_HASH_MAX_BYTES", str(2 * 1024 * 1024 * 1024)))
