"""Organize assistant answers for ordinary users.

Lead with the fact. Keep a short source line. Strip model chatter and raw
metadata pipes — the UI already shows clickable source cards.
"""

from __future__ import annotations

import re
from pathlib import Path

_VERBOSE_START = re.compile(
    r"^(?:based on|according to|from the (?:provided )?(?:document|source|file|text))",
    re.I,
)
_SOURCE_META_LINE = re.compile(
    r"^\s*\[?\d+\]?\s*.+\.(?:jpg|jpeg|png|pdf|docx?|txt|heic)\s*\|.+$",
    re.I,
)
_PIPE_META = re.compile(
    r"\|\s*(?:document|image|photo|pdf|text)\s*\|.+$",
    re.I,
)
_LEADING_PAREN_CITE = re.compile(r"^\([^)]*\)[,:\s]*")


def primary_source_name(hits: list[dict] | None) -> str | None:
    for hit in hits or []:
        name = hit.get("name") or (Path(hit["path"]).name if hit.get("path") else None)
        if name:
            return str(name)
    return None


def organize_answer(
    answer: str,
    *,
    question: str | None = None,
    sources: list[dict] | None = None,
) -> str:
    """Return a shorter, clearer answer. Safe no-op on empty input."""
    from local_rag.question_intent import classify_question
    factual = classify_question(question or '').intent in {'information_extraction', 'language_identification', 'attribute_identification'}
    raw = (answer or "").strip()
    if not raw:
        return raw

    lines = [ln.rstrip() for ln in raw.splitlines()]
    # Drop trailing citation lines that dump kind/date/country pipes.
    while lines and (
        not lines[-1].strip()
        or _SOURCE_META_LINE.match(lines[-1])
        or _PIPE_META.search(lines[-1])
    ):
        lines.pop()
    # Drop orphan blank lines at end again.
    while lines and not lines[-1].strip():
        lines.pop()

    body = "\n".join(lines).strip()
    # Verbose model prose → keep the sentence with the bold fact (or the last sentence).
    if factual and _VERBOSE_START.match(body):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
        bolded = [s for s in sentences if "**" in s]
        pick = bolded[-1] if bolded else (sentences[-1] if sentences else body)
        pick = _LEADING_PAREN_CITE.sub("", pick).strip()
        # "…, the passport expires on **…**." → "The passport expires on **…**."
        pick = re.sub(
            r"^.*?\b((?:the|your|it|this|that)\b.+)$",
            r"\1",
            pick,
            count=1,
            flags=re.I,
        )
        if pick:
            pick = pick[0].upper() + pick[1:]
        body = pick
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    src = primary_source_name(sources)
    # If the answer never mentions a file and we have one, add a clean source line.
    if src and src.lower() not in body.lower():
        # Avoid duplicating an existing "Source:" footer.
        if not re.search(r"(?m)^source:", body, re.I):
            body = f"{body}\n\nSource: {src}"

    return body.strip()


def format_fact_answer(
    lead: str,
    *,
    source_name: str | None = None,
    note: str | None = None,
) -> str:
    """Standard shape: fact first, optional note, one source line."""
    parts = [lead.strip()]
    if note:
        parts.append(note.strip())
    if source_name:
        parts.append(f"Source: {source_name}")
    return "\n\n".join(p for p in parts if p)
