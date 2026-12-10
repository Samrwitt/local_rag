"""Route a natural-language query to the right Shelf capability."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from local_rag.file_actions import is_confirm, looks_like_rename_instruction
from local_rag.permissions import can_modify_files
from local_rag.place import parse_trip_query
from local_rag.preprocess import prepare_query


CALC_PATTERNS = (
    r"\b(calculate|compute|sum|average|mean|total of|how much is)\b",
    r"\b\d+\s*[\+\-\*/×÷]\s*\d+\b",
    r"\b(spreadsheet formula|pivot)\b",
)

DELETE_PATTERNS = (
    r"\b(delete|deleting|deleted|remove|removing|removed)\b.{0,40}\b(file|files)\b",
    r"\b(can you|could you|please)\b.{0,30}\b(delete|remove)\b",
)

RENAME_MOVE_PATTERNS = (
    r"\bundo\s+(?:the\s+)?last\b",
    r"\b(rename|renaming|renamed)\b",
    r"\b(move|moving|moved)\b.{0,40}\b(file|files|folder|folders)\b",
    r"\b(copy|copying|copied|duplicate|duplicating)\b.{0,40}\b(file|files|folder|folders)\b",
    r"\b(create|creating|make|making|new)\b.{0,40}\b(folder|directory|directories)\b",
    r"\b(arrange|arranging|organize|organising|organizing|sort|sorting|put away|tidy)\b.{0,40}\b(file|files|folder|folders)\b",
    r"\b(edit|editing|modify|modifying|overwrite)\b.{0,40}\b(file|files|document)\b",
    r"\b(can you|could you|please)\b.{0,40}\b(rename|move|copy|organize|organise|arrange|create)\b",
    r"\bchange (the )?names?\b",
    r"\b(same (name )?form|same naming|consistent names?|naming (scheme|pattern|convention))\b",
)

FILE_LOOKUP_PATTERNS = (
    r"\b(find|open|locate|where is|show me)\b.*\.(pdf|docx?|xlsx?|pptx?|jpe?g|png|mp4|txt)\b",
    r"\b(named|called|filename|file named)\b",
    r'"[^"]+\.[a-z0-9]{2,5}"',
)

LLM_REASON_PATTERNS = (
    r"\b(summarize|rewrite|draft|translate|explain like|brainstorm)\b",
    r"\b(write me|compose|generate)\b",
)


@dataclass
class RouteResult:
    intent: str
    question: str
    filters: dict = field(default_factory=dict)
    message: str | None = None
    use_retrieval: bool = True
    use_llm: bool = False
    needs_access: bool = False
    access_kind: str | None = None


def route(query: str, *, previous_intent: str | None = None) -> RouteResult:
    """Classify query intent. Default path stays retrieval-first."""
    raw = (query or "").strip()
    prepared = prepare_query(raw)
    trip = parse_trip_query(raw)
    text = prepared.normalized
    if previous_intent in {'file_rename', 'file_action_guided', 'needs_file_access'} and text in {'cancel', 'no', 'stop', 'never mind', 'nevermind'}:
        return RouteResult(intent='file_rename', question=raw, use_retrieval=False, use_llm=False)

    filters: dict = {}
    if trip.get("country"):
        filters["country"] = trip["country"]
    if trip.get("year"):
        filters["year"] = trip["year"]
    if trip.get("city"):
        filters["city"] = trip["city"]

    if any(re.search(pat, text, re.I) for pat in CALC_PATTERNS):
        return RouteResult(
            intent="unsupported_calc",
            question=raw,
            filters=filters,
            message="Calculations are not supported yet — I only search your indexed files.",
            use_retrieval=False,
            use_llm=False,
        )

    if any(re.search(pat, text, re.I) for pat in DELETE_PATTERNS):
        return RouteResult(
            intent="unsupported_delete",
            question=raw,
            filters=filters,
            message=(
                "Shelf won’t delete your files — that stays in your own file manager, "
                "so nothing is removed by accident."
            ),
            use_retrieval=False,
            use_llm=False,
        )

    rename_followup = previous_intent in {"file_rename", "file_action_guided", "needs_file_access"} and (
        is_confirm(raw) or looks_like_rename_instruction(raw)
    )
    if any(re.search(pat, text, re.I) for pat in RENAME_MOVE_PATTERNS) or rename_followup:
        if can_modify_files():
            return RouteResult(
                intent="file_rename",
                question=raw,
                filters=filters,
                use_retrieval=False,
                use_llm=False,
            )
        return RouteResult(
            intent="needs_file_access",
            question=raw,
            filters=filters,
            message=(
                "I can help with that, but it needs Advanced access first. "
                "Advanced access lets Shelf rename, move, copy, create folders, "
                "and arrange files or folders when you ask — always on this computer, "
                "and never by deleting anything. You can turn it off anytime in Add."
            ),
            use_retrieval=False,
            use_llm=False,
            needs_access=True,
            access_kind="file_modify",
        )

    if any(re.search(pat, text, re.I) for pat in FILE_LOOKUP_PATTERNS):
        return RouteResult(
            intent="file_lookup",
            question=raw,
            filters=filters,
            use_retrieval=True,
        )

    if trip.get("trip") or (trip.get("country") and trip.get("year")):
        return RouteResult(
            intent="trip_search",
            question=raw,
            filters=filters,
            use_retrieval=True,
        )

    if filters.get("country") or filters.get("city") or filters.get("year"):
        return RouteResult(
            intent="metadata_filter",
            question=raw,
            filters=filters,
            use_retrieval=True,
        )

    if any(re.search(pat, text, re.I) for pat in LLM_REASON_PATTERNS):
        return RouteResult(
            intent="llm_reason",
            question=raw,
            filters=filters,
            use_retrieval=True,
            use_llm=True,
        )

    return RouteResult(
        intent="semantic_search",
        question=raw,
        filters=filters,
        use_retrieval=True,
    )
