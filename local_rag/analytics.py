"""SQL-backed library statistics for exact metadata questions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from local_rag import store


def library_stats(*, allowed_paths: set[str] | None = None) -> dict:
    """Counts, sizes, kind/country/year distributions with coverage notes."""
    rows = store.list_files()
    if allowed_paths is not None:
        rows = [r for r in rows if r.get("path") in allowed_paths]
    kinds = Counter((r.get("kind") or "other") for r in rows)
    countries = Counter((r.get("country") or "unknown") for r in rows)
    years = Counter()
    total_size = 0
    with_size = 0
    with_country = 0
    with_date = 0
    durations = []
    for r in rows:
        size = r.get("size")
        if size is not None:
            try:
                total_size += int(size)
                with_size += 1
            except (TypeError, ValueError):
                pass
        if r.get("country"):
            with_country += 1
        captured = r.get("captured_at") or ""
        if captured:
            with_date += 1
            years[captured[:4]] += 1
        if r.get("duration") is not None:
            try:
                durations.append(float(r["duration"]))
            except (TypeError, ValueError):
                pass
    n = len(rows) or 1
    return {
        "file_count": len(rows),
        "total_size_bytes": total_size,
        "kinds": dict(kinds),
        "countries": dict(countries.most_common(20)),
        "years": dict(sorted(years.items(), reverse=True)[:20]),
        "duration_seconds_total": sum(durations) if durations else 0.0,
        "duration_count": len(durations),
        "coverage": {
            "size": round(with_size / n, 3),
            "country": round(with_country / n, 3),
            "date": round(with_date / n, 3),
        },
    }


def format_stats_answer(stats: dict) -> str:
    lines = [
        f"Shelf currently has {stats['file_count']} indexed files "
        f"(about {_friendly_bytes(stats['total_size_bytes'])} with known sizes).",
    ]
    if stats.get("kinds"):
        top = ", ".join(f"{k}: {v}" for k, v in Counter(stats["kinds"]).most_common(6))
        lines.append(f"By type — {top}.")
    if stats.get("countries"):
        places = ", ".join(f"{k}: {v}" for k, v in list(stats["countries"].items())[:5])
        lines.append(f"By country — {places}.")
    cov = stats.get("coverage") or {}
    lines.append(
        f"Coverage: dates {cov.get('date', 0):.0%}, "
        f"countries {cov.get('country', 0):.0%}, "
        f"sizes {cov.get('size', 0):.0%}."
    )
    return " ".join(lines)


def _friendly_bytes(n: int) -> str:
    val = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024
    return f"{n} B"
