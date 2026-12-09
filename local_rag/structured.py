"""Lightweight structured field extraction with text-span provenance."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass
class FieldHit:
    name: str
    value: str
    start: int
    end: int
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


_MONEY = re.compile(
    r"(?P<cur>\$|€|£|USD|EUR|GBP|ETB)\s?(?P<amt>\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2})?|\d+[.,]\d{2})"
    r"|(?P<amt2>\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2})?|\d+[.,]\d{2})\s?(?P<cur2>USD|EUR|GBP|ETB|\$|€|£)",
    re.I,
)
_DATE = re.compile(
    r"\b((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b"
    r"|\b(\d{1,2})[-/.](\d{1,2})[-/.]((?:19|20)\d{2})\b"
    r"|\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.I,
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3}[\s-]?\d{3,4}\b")


def extract_structured_fields(text: str, *, limit: int = 40) -> list[FieldHit]:
    """Pull money/dates/emails/phones with character offsets into the source text."""
    if not text:
        return []
    hits: list[FieldHit] = []
    for match in _MONEY.finditer(text):
        cur = match.group("cur") or match.group("cur2") or ""
        amt = match.group("amt") or match.group("amt2") or ""
        value = f"{cur} {amt}".strip()
        hits.append(
            FieldHit("money", value, match.start(), match.end(), match.group(0)[:80])
        )
        if len(hits) >= limit:
            return hits
    for match in _DATE.finditer(text):
        hits.append(
            FieldHit("date", match.group(0), match.start(), match.end(), match.group(0)[:80])
        )
        if len(hits) >= limit:
            return hits
    for match in _EMAIL.finditer(text):
        hits.append(
            FieldHit("email", match.group(0), match.start(), match.end(), match.group(0))
        )
        if len(hits) >= limit:
            return hits
    for match in _PHONE.finditer(text):
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 7:
            continue
        hits.append(FieldHit("phone", raw.strip(), match.start(), match.end(), raw[:40]))
        if len(hits) >= limit:
            return hits
    return hits


def structured_enrichment(text: str) -> dict:
    hits = extract_structured_fields(text)
    by_name: dict[str, list[dict]] = {}
    for hit in hits:
        by_name.setdefault(hit.name, []).append(hit.to_dict())
    return {"structured_fields": by_name, "structured_count": len(hits)}
