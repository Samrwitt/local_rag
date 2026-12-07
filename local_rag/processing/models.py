"""Standardized file record: extracted vs inferred attributes stay distinct."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FileRecord:
    """Canonical output of a processing pipeline before embed/store."""

    path: str
    name: str
    kind: str
    size: int = 0
    mtime_ns: int = 0
    inode: int | None = None
    content_hash: str | None = None
    fingerprint: str | None = None
    captured_at: str | None = None
    time_source: str | None = None
    country: str | None = None
    city: str | None = None
    language: str | None = None
    roles: list[str] = field(default_factory=list)
    venues: list[str] = field(default_factory=list)
    place_source: str | None = None
    lat: float | None = None
    lon: float | None = None
    category: str | None = None
    device: str | None = None
    duration: float | None = None
    text: str = ""
    interpreted: str = ""
    chunks: list[str] = field(default_factory=list)
    vectors: list[Any] = field(default_factory=list)
    clip_vector: Any = None
    enrichment: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    ocr_used: bool = False
    status: str = "active"
    chars: int = 0
    preview: str = ""
