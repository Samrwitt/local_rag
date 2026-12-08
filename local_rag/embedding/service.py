"""Embed FileRecord chunks; optional CLIP for images."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from local_rag.embedder import embed_query as _embed_query
from local_rag.embedder import embed_texts as _embed_texts
from local_rag.processing.models import FileRecord


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return _embed_texts(texts, batch_size=batch_size)


def embed_query(text: str) -> np.ndarray:
    return _embed_query(text)


def embed(record: FileRecord) -> FileRecord:
    """Attach dense vectors (+ CLIP when image) onto a FileRecord in place."""
    chunks = list(record.chunks or [])
    if not chunks and (record.text or record.interpreted):
        chunks = [record.interpreted or record.text]
    if chunks:
        record.vectors = list(_embed_texts(chunks))
        record.chunks = chunks
    if record.kind == "image":
        try:
            from local_rag.vision import clip_image_embedding

            clip_vec = clip_image_embedding(Path(record.path))
            if clip_vec is not None:
                record.clip_vector = np.asarray(clip_vec, dtype=np.float32)
        except Exception as exc:
            record.warnings.append(f"CLIP embed skipped: {exc}")
    return record
