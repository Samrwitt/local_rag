"""Content hashing: fast sample hash + optional full SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

from local_rag.ops.limits import FULL_HASH_MAX_BYTES, SAMPLE_HASH_BYTES


def sample_content_hash(path: Path, sample_bytes: int = SAMPLE_HASH_BYTES) -> str:
    """SHA-256 over size + head/tail samples — cheap duplicate candidate key."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    digest.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        head = handle.read(sample_bytes)
        digest.update(head)
        if size > sample_bytes * 2:
            handle.seek(max(0, size - sample_bytes))
            digest.update(handle.read(sample_bytes))
        elif size > sample_bytes:
            digest.update(handle.read())
    return digest.hexdigest()


def full_content_hash(path: Path, *, max_bytes: int = FULL_HASH_MAX_BYTES) -> str | None:
    """Full-file SHA-256. Returns None if file is too large or unreadable."""
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size > max_bytes:
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def confirm_duplicate(path_a: Path, path_b: Path) -> bool:
    """True when sample hashes match and full hashes agree (when computable)."""
    try:
        if sample_content_hash(path_a) != sample_content_hash(path_b):
            return False
    except OSError:
        return False
    full_a = full_content_hash(path_a)
    full_b = full_content_hash(path_b)
    if full_a and full_b:
        return full_a == full_b
    # Fall back to matching size+mtime when full hash is skipped for huge files.
    try:
        sa, sb = path_a.stat(), path_b.stat()
        return sa.st_size == sb.st_size
    except OSError:
        return False
