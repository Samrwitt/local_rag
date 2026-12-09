"""Content hashing: fast sample hash + optional full SHA-256 verification.

Also provides a lightweight perceptual image hash (aHash) via Pillow — no
extra dependency — so near-duplicate photos can be linked while keeping
separate paths.
"""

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
    """True only when full SHA-256 confirms an exact duplicate.

    Sample hashes (size + head/tail) shortlist candidates. Files that share
    size and head/tail but differ in the middle must NOT be confirmed.
    If a full hash cannot be computed, return False (unconfirmed) — never
    treat size-alone or sample-alone as proof.
    """
    try:
        if sample_content_hash(path_a) != sample_content_hash(path_b):
            return False
    except OSError:
        return False
    full_a = full_content_hash(path_a)
    full_b = full_content_hash(path_b)
    if not full_a or not full_b:
        return False
    return full_a == full_b


def perceptual_image_hash(path: Path, *, hash_size: int = 8) -> str | None:
    """Average-hash (aHash) hex string for images. None if unreadable/non-image."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError:
        return None
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
            pixels = list(img.getdata())
    except (OSError, UnidentifiedImageError, ValueError):
        return None
    if not pixels:
        return None
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if p >= avg else "0" for p in pixels)
    # Pack to hex
    value = int(bits, 2)
    width = (hash_size * hash_size + 3) // 4
    return f"{value:0{width}x}"


def hamming_distance_hex(a: str, b: str) -> int:
    """Hamming distance between two equal-length hex perceptual hashes."""
    if not a or not b or len(a) != len(b):
        return 64
    try:
        x = int(a, 16) ^ int(b, 16)
    except ValueError:
        return 64
    return int(x.bit_count()) if hasattr(x, "bit_count") else bin(x).count("1")


def similar_image(path_a: Path, path_b: Path, *, max_distance: int = 5) -> bool:
    """True when perceptual hashes are close (near-duplicate photos)."""
    ha = perceptual_image_hash(path_a)
    hb = perceptual_image_hash(path_b)
    if not ha or not hb:
        return False
    return hamming_distance_hex(ha, hb) <= max_distance
