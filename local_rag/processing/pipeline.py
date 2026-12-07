"""Kind-aware processing: documents / images / AV / other → FileRecord."""

from __future__ import annotations

import os
from pathlib import Path

from local_rag.evidence import attribute, pack_attributes
from local_rag.extract import extract, kind_for
from local_rag.ops.limits import EXTRACTOR_REV
from local_rag.processing.models import FileRecord
from local_rag.settings import MODEL_ID


def _stat_fields(path: Path) -> tuple[int, int, int | None]:
    try:
        st = path.stat()
        inode = getattr(st, "st_ino", None)
        return int(st.st_size), int(st.st_mtime_ns), int(inode) if inode is not None else None
    except OSError:
        return 0, 0, None


def _category_for(kind: str | None) -> str:
    if kind in {"pdf", "docx", "pptx", "xlsx", "text"}:
        return "document"
    if kind == "image":
        return "image"
    if kind in {"video", "audio"}:
        return "media"
    return "other"


def _enrichment_from_extracted(extracted) -> dict:
    """Normalize enrichment to extracted-vs-inferred AttributeEvidence maps."""
    existing = dict(extracted.enrichment or {})
    attrs = []
    if extracted.country:
        attrs.append(
            attribute(
                "country",
                extracted.country,
                method=extracted.place_source or "place",
                confidence=0.85 if extracted.place_source else 0.5,
                observed=bool(extracted.place_source and "gps" in (extracted.place_source or "").lower()),
                evidence=extracted.place_source or "",
            )
        )
    if extracted.city:
        attrs.append(
            attribute(
                "city",
                extracted.city,
                method=extracted.place_source or "place",
                confidence=0.8,
                observed=False,
                evidence=extracted.place_source or "",
            )
        )
    if extracted.captured_at:
        attrs.append(
            attribute(
                "captured_at",
                extracted.captured_at,
                method=extracted.time_source or "filesystem",
                confidence=0.9 if extracted.time_source == "exif" else 0.6,
                observed=extracted.time_source in {"exif", "ffprobe", "document"},
                evidence=extracted.time_source or "",
            )
        )
    if extracted.device:
        attrs.append(
            attribute(
                "device",
                extracted.device,
                method="container_meta",
                confidence=0.7,
                observed=True,
                evidence="ffprobe/exif",
            )
        )
    packed = pack_attributes(attrs) if attrs else {}
    # Preserve any richer enrichment already produced by extract/place.
    for key, value in existing.items():
        if key not in packed:
            packed[key] = value
    packed["_category"] = _category_for(extracted.kind)
    packed["_extractor_rev"] = EXTRACTOR_REV
    packed["_model"] = MODEL_ID
    return packed


def process(path: Path | str) -> FileRecord:
    """Run the appropriate pipeline for one file. Never modifies the source."""
    path = Path(path)
    kind = kind_for(path)
    size, mtime_ns, inode = _stat_fields(path)
    if kind is None:
        return FileRecord(
            path=str(path),
            name=path.name,
            kind="other",
            size=size,
            mtime_ns=mtime_ns,
            inode=inode,
            category="other",
            warnings=["unsupported type"],
            enrichment={"_category": "other", "_observed": False},
        )

    extracted = extract(path)
    enrichment = _enrichment_from_extracted(extracted)
    return FileRecord(
        path=str(path),
        name=path.name,
        kind=extracted.kind,
        size=size,
        mtime_ns=mtime_ns,
        inode=inode,
        captured_at=extracted.captured_at,
        time_source=extracted.time_source,
        country=extracted.country,
        city=extracted.city,
        language=extracted.language,
        roles=list(extracted.roles or []),
        venues=list(extracted.venues or []),
        place_source=extracted.place_source,
        lat=extracted.lat,
        lon=extracted.lon,
        category=_category_for(extracted.kind),
        device=extracted.device,
        duration=extracted.duration,
        text=extracted.text or "",
        interpreted=extracted.interpreted or "",
        enrichment=enrichment,
        warnings=list(extracted.warnings or []),
        ocr_used=bool(extracted.ocr_used),
        chars=len(extracted.text or ""),
        preview=(extracted.interpreted or extracted.text or "")[:280],
    )
