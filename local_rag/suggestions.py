"""Contextual follow-up suggestions for verified answers (no generative LLM)."""

from __future__ import annotations

from pathlib import Path


def build_followup_suggestions(result: dict, *, limit: int = 4) -> list[str]:
    """Return short, actionable next steps grounded in the current result."""
    suggestions: list[str] = []
    sources = result.get("sources") or []
    intent = (result.get("intent") or "").lower()
    abstained = bool(result.get("abstained"))
    trip = result.get("trip_hints") or {}
    country = trip.get("country") if isinstance(trip, dict) else None
    year = trip.get("year") if isinstance(trip, dict) else None

    if abstained:
        suggestions.extend(
            [
                "Try naming a file or folder you remember",
                "Ask how many photos or documents you have",
            ]
        )
        return suggestions[:limit]

    if sources:
        top = sources[0]
        name = top.get("name") or (Path(top["path"]).name if top.get("path") else "this file")
        suggestions.append(f"Open {name}")
        if top.get("country") or country:
            place = top.get("country") or country
            suggestions.append(f"Show more files from {place}")
        when = (top.get("captured_at") or "")[:4]
        if when.isdigit() or year:
            suggestions.append(f"What else is from {when or year}?")
        if any((s.get("kind") or "").startswith(("image", "video")) for s in sources[:3]):
            suggestions.append("Show related photos")
        elif intent in {"library_stats", "count"}:
            suggestions.append("List my PDFs")
        else:
            suggestions.append("Summarize the key numbers in these files")

    # De-dupe while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for item in suggestions:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out
