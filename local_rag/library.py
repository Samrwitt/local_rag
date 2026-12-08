"""Virtual file library — organize by type/topic/date/location without moving files."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from local_rag import store

KIND_LABELS = {
    "image": "Photos",
    "video": "Videos",
    "audio": "Audio",
    "pdf": "PDFs",
    "docx": "Documents",
    "pptx": "Presentations",
    "xlsx": "Spreadsheets",
    "text": "Notes",
}


def _year(captured_at: str | None) -> str:
    if captured_at and len(captured_at) >= 4 and captured_at[:4].isdigit():
        return captured_at[:4]
    return "Unknown year"


def _folder(path: str) -> str:
    parent = Path(path).parent.name or Path(path).parent.as_posix()
    return parent or "Other"


def _topic(file: dict) -> str:
    roles = [r.strip() for r in (file.get("roles") or "").split(",") if r.strip()]
    if roles:
        return roles[0].replace("_", " ").title()
    cat = (file.get("category") or "").strip()
    if cat:
        return cat.title()
    return KIND_LABELS.get(file.get("kind") or "", "Other")


def build_library(files: list[dict] | None = None) -> dict:
    rows = files if files is not None else store.list_files()
    by_type: dict[str, list] = defaultdict(list)
    by_topic: dict[str, list] = defaultdict(list)
    by_year: dict[str, list] = defaultdict(list)
    by_location: dict[str, list] = defaultdict(list)
    by_folder: dict[str, list] = defaultdict(list)

    cards = []
    for row in rows:
        card = {
            "path": row.get("path"),
            "name": row.get("name") or Path(row.get("path") or "").name,
            "kind": row.get("kind"),
            "kind_label": KIND_LABELS.get(row.get("kind") or "", (row.get("kind") or "File").title()),
            "captured_at": (row.get("captured_at") or "")[:10] or None,
            "country": row.get("country"),
            "city": row.get("city"),
            "category": row.get("category"),
            "size": row.get("size"),
            "preview": row.get("preview"),
            "folder": _folder(row.get("path") or ""),
            "topic": _topic(row),
            "year": _year(row.get("captured_at")),
        }
        cards.append(card)
        by_type[card["kind_label"]].append(card)
        by_topic[card["topic"]].append(card)
        by_year[card["year"]].append(card)
        loc = ", ".join(x for x in [card["city"], card["country"]] if x) or "No location"
        by_location[loc].append(card)
        by_folder[card["folder"]].append(card)

    def pack(groups: dict[str, list]) -> list[dict]:
        return [
            {"label": label, "count": len(items), "files": items}
            for label, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))
        ]

    return {
        "total": len(cards),
        "files": cards,
        "by_type": pack(by_type),
        "by_topic": pack(by_topic),
        "by_date": pack(by_year),
        "by_location": pack(by_location),
        "by_folder": pack(by_folder),
        "filter_options": {
            "kinds": sorted({c["kind"] for c in cards if c.get("kind")}),
            "years": sorted({c["year"] for c in cards if c["year"] != "Unknown year"}, reverse=True),
            "countries": sorted({c["country"] for c in cards if c.get("country")}),
            "cities": sorted({c["city"] for c in cards if c.get("city")}),
            "categories": sorted({c["category"] for c in cards if c.get("category")}),
            "folders": sorted({c["folder"] for c in cards if c.get("folder")}),
        },
    }


def filter_library(
    *,
    kind: str | None = None,
    year: str | None = None,
    country: str | None = None,
    city: str | None = None,
    category: str | None = None,
    folder: str | None = None,
    size_min: int | None = None,
    size_max: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    files: list[dict] | None = None,
) -> list[dict]:
    lib = build_library(files)
    out = []
    for card in lib["files"]:
        if kind and kind != "any" and card.get("kind") != kind:
            continue
        if year and card.get("year") != str(year):
            continue
        if country and (card.get("country") or "").lower() != country.lower():
            continue
        if city and (card.get("city") or "").lower() != city.lower():
            continue
        if category and (card.get("category") or "").lower() != category.lower():
            continue
        if folder and folder.lower() not in (card.get("folder") or "").lower() and folder.lower() not in (card.get("path") or "").lower():
            continue
        size = card.get("size")
        if size_min is not None and (size is None or int(size) < size_min):
            continue
        if size_max is not None and (size is None or int(size) > size_max):
            continue
        when = card.get("captured_at") or ""
        if date_from and when and when < date_from:
            continue
        if date_to and when and when > date_to:
            continue
        out.append(card)
    return out
