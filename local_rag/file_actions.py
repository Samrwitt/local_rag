"""Permission-gated file organization helpers (Advanced access).

Rename is implemented today. Move, copy, create-folder, and arrange share the
same Advanced access (file_modify) gate. Never deletes.
"""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from local_rag.permissions import can_modify_files
from local_rag import store

_lock = threading.Lock()
_pending: dict[str, list["RenameOp"]] = {}

SAFE_NAME = re.compile(r"^[^\\/]+$")
FILE_EXT = r"pdf|docx?|xlsx?|pptx?|txt|md|jpe?g|png|gif|webp|mp4|mov|mkv|webm|mp3|wav"
FILENAME_RE = rf"[\w.\- ()[\]]+\.(?:{FILE_EXT})"
FILENAME_TOKEN = re.compile(rf"(?P<name>{FILENAME_RE})", re.I)

STOP_TOKENS = {
    "rename", "renaming", "files", "file", "same", "form", "format", "name", "names",
    "pattern", "please", "with", "using", "found", "them", "their", "type", "content",
    "like", "the", "are", "in", "of", "to", "as", "my", "folder", "folders",
}

# Maps filename clues → short content slug for name_content style.
CONTENT_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"recommend", re.I), "recommendation"),
    (re.compile(r"\bcv\b|resume", re.I), "cv"),
    (re.compile(r"transcript", re.I), "transcript"),
    (re.compile(r"cost\s*-?\s*shar|costsharing", re.I), "costsharing"),
    (re.compile(r"passport", re.I), "passport"),
    (re.compile(r"statement|purpose|\bsop\b", re.I), "statement"),
    (re.compile(r"tempo", re.I), "tempo"),
    (re.compile(r"\bgr8\b|grade\s*8|grade8", re.I), "gr8"),
    (re.compile(r"invoice|receipt", re.I), "invoice"),
    (re.compile(r"photo|img|image|picture", re.I), "photo"),
    (re.compile(r"download|copy", re.I), "document"),
]


@dataclass
class RenameOp:
    path: str
    old_name: str
    new_name: str

    def to_dict(self) -> dict:
        return asdict(self)


def set_pending(session_id: str | None, ops: list[RenameOp]) -> None:
    sid = session_id or "default"
    with _lock:
        _pending[sid] = list(ops)


def get_pending(session_id: str | None) -> list[RenameOp]:
    sid = session_id or "default"
    with _lock:
        return list(_pending.get(sid) or [])


def clear_pending(session_id: str | None) -> None:
    sid = session_id or "default"
    with _lock:
        _pending.pop(sid, None)


def _indexed_files() -> list[dict]:
    return [f for f in store.list_files() if f.get("path") and f.get("name")]


def _slug(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", (text or "").lower())
    return re.sub(r"_+", "_", text).strip("_")


def _folder_hint(query: str) -> str | None:
    q = (query or "").lower()
    # Quoted or explicit "in X" / "from X"
    m = re.search(r"\b(?:in|from|under|inside)\s+(?:the\s+)?([a-z0-9 _/-]{3,40?}?)(?:\s+folder)?(?:\.|,|$)", q)
    if m:
        hint = m.group(1).strip(" ./")
        hint = re.sub(r"\b(rename|them|files|and)\b.*$", "", hint).strip()
        if hint and hint not in STOP_TOKENS:
            return hint
    for label in (
        "school files", "documents", "downloads", "desktop", "pictures", "videos", "home",
    ):
        if label in q:
            return label
    return None


def _filter_by_folder(files: list[dict], folder_hint: str | None) -> list[dict]:
    if not folder_hint:
        return files
    hint = folder_hint.lower().replace(" ", "")
    out = []
    for row in files:
        path = (row.get("path") or "").lower()
        parts = path.replace("\\", "/").split("/")
        joined = "".join(parts)
        if hint in joined.replace(" ", "") or any(hint in p.replace(" ", "") for p in parts):
            out.append(row)
            continue
        # soft: each word of hint appears in path
        words = [w for w in folder_hint.lower().split() if len(w) > 2]
        if words and all(w in path for w in words):
            out.append(row)
    return out


def _infer_content_slug(filename: str) -> str:
    stem = Path(filename).stem
    for pattern, slug in CONTENT_RULES:
        if pattern.search(stem) or pattern.search(filename):
            return slug
    # Fallback: last meaningful token of the stem (skip filler words only).
    filler = {"copy", "final", "new", "old", "edited", "scan", "img", "image", "photo", "file", "document"}
    parts = [p for p in re.split(r"[_\-\s.]+", stem) if p and p.lower() not in filler]
    if not parts:
        return "file"
    return _slug(parts[-1])[:24] or "file"


_STYLE_WORDS = {"name", "content", "type", "format", "form", "pattern", "file", "files"}


def _example_person_and_content(query: str) -> tuple[str | None, str | None]:
    """From 'like alex_invoice' → ('alex', 'invoice')."""
    q = query or ""
    # Prefer explicit examples after "like" / "e.g."
    for m in re.finditer(
        r"(?:like|e\.g\.|eg\.?|example)\s+([a-z][a-z0-9]+)[_ ]([a-z][a-z0-9]+)",
        q,
        re.I,
    ):
        person, content = m.group(1).lower(), m.group(2).lower()
        if person in _STYLE_WORDS or content in _STYLE_WORDS:
            continue
        return person, content
    # Any person_content token that isn't the abstract style phrase.
    for m in re.finditer(r"\b([a-z]{3,})_([a-z]{3,})\b", q.lower()):
        person, content = m.group(1), m.group(2)
        if person in _STYLE_WORDS or content in _STYLE_WORDS | STOP_TOKENS:
            continue
        if person in STOP_TOKENS:
            continue
        return person, content
    return None, None


def _is_name_content_style(query: str) -> bool:
    q = (query or "").lower()
    if re.search(r"name[_\s-]*content|content\s*type|firstname|person_name", q):
        return True
    person, content = _example_person_and_content(query)
    return bool(person and content)


def _match_files(query: str, files: list[dict]) -> list[dict]:
    q = (query or "").lower()
    folder_hint = _folder_hint(query)
    pool = _filter_by_folder(files, folder_hint)
    person, _ = _example_person_and_content(query)

    hits = []
    for row in pool:
        name = (row.get("name") or "").lower()
        path = (row.get("path") or "").lower()
        stem = Path(name).stem.lower()
        if person and person in name:
            hits.append(row)
            continue
        if name in q or stem in q:
            hits.append(row)
            continue
        tokens = [t for t in re.findall(r"[a-z0-9]{4,}", q) if t not in STOP_TOKENS]
        if tokens and any(t in name or t in path for t in tokens):
            hits.append(row)

    # If user scoped a folder and we have files there, use them when person matches
    # or when the query is clearly about that folder's set.
    if not hits and folder_hint and pool:
        if person:
            hits = [r for r in pool if person in (r.get("name") or "").lower()]
        if not hits and _is_name_content_style(query):
            hits = list(pool)

    if not hits and person:
        hits = [r for r in files if person in (r.get("name") or "").lower()]

    seen = set()
    out = []
    for row in hits:
        p = row["path"]
        if p in seen:
            continue
        seen.add(p)
        out.append(row)
    return out


def _sanitize_new_name(name: str, old_path: str) -> str | None:
    name = (name or "").strip().strip('"').strip("'")
    name = name.replace("\\", "").replace("/", "")
    if not name or not SAFE_NAME.match(name):
        return None
    if "." not in name:
        ext = Path(old_path).suffix
        if ext:
            name = name + ext
    if name.startswith("."):
        return None
    return name


def _parse_explicit_pairs(query: str, files: list[dict]) -> list[RenameOp]:
    """Catch: rename old.pdf to new.pdf | old.pdf -> new.pdf | old.pdf as new.pdf"""
    ops = []
    patterns = [
        re.compile(
            rf"(?:rename\s+)?(?P<old>{FILENAME_RE})\s+(?:to|as|->|→)\s+(?P<new>{FILENAME_RE})",
            re.I,
        ),
        re.compile(
            r"rename\s+(?P<old>.+?)\s+(?:to|as)\s+(?P<new>.+?)(?:\.|$|,|;)",
            re.I,
        ),
    ]
    by_name = {(f.get("name") or "").lower(): f for f in files}
    for pat in patterns:
        for match in pat.finditer(query):
            old_raw = match.group("old").strip().strip('"').strip("'")
            new_raw = match.group("new").strip().strip('"').strip("'")
            # Skip name_content style examples without extensions.
            if "." not in old_raw and "." not in new_raw:
                continue
            target = by_name.get(old_raw.lower())
            if not target:
                for f in files:
                    if (f.get("name") or "").lower() == old_raw.lower() or (f.get("path") or "").lower().endswith(
                        "/" + old_raw.lower()
                    ):
                        target = f
                        break
            if not target:
                candidates = [f for f in files if old_raw.lower() in (f.get("name") or "").lower()]
                if len(candidates) == 1:
                    target = candidates[0]
            if not target:
                continue
            new_name = _sanitize_new_name(new_raw, target["path"])
            if not new_name or new_name == target["name"]:
                continue
            ops.append(RenameOp(path=target["path"], old_name=target["name"], new_name=new_name))
    return ops


def _parse_name_content_batch(query: str, files: list[dict]) -> list[RenameOp]:
    """Rename to person_content.ext using a user-given example pattern."""
    if not (_is_name_content_style(query) or _folder_hint(query)):
        # Still allow if query has rename + folder + like example
        if not re.search(r"\brename\b", query or "", re.I):
            return []
    person, example_content = _example_person_and_content(query)
    matched = _match_files(query, files)
    if not matched:
        return []
    if not person:
        # Infer person from majority filename prefix.
        counts: dict[str, int] = {}
        for row in matched:
            stem = Path(row["name"]).stem
            first = re.split(r"[_\-\s]", stem)[0].lower()
            if first and first not in STOP_TOKENS and first.isalpha():
                counts[first] = counts.get(first, 0) + 1
        person = max(counts, key=counts.get) if counts else "file"

    ops = []
    used: dict[str, int] = {}
    for row in matched:
        content = _infer_content_slug(row["name"])
        # If example content was given and this file is the recommendation letter, prefer that slug.
        if example_content and example_content in (row.get("name") or "").lower().replace(" ", ""):
            content = example_content
        base = f"{person}_{content}"
        n = used.get(base, 0) + 1
        used[base] = n
        ext = Path(row["name"]).suffix.lower()
        new_stem = base if n == 1 else f"{base}_{n}"
        new_name = f"{new_stem}{ext}"
        if new_name.lower() == (row.get("name") or "").lower():
            continue
        # Avoid collisions with other planned names.
        existing = {(f.get("name") or "").lower() for f in files}
        planned = {op.new_name.lower() for op in ops}
        while new_name.lower() in existing or new_name.lower() in planned:
            n += 1
            used[base] = n
            new_name = f"{base}_{n}{ext}"
        ops.append(RenameOp(path=row["path"], old_name=row["name"], new_name=new_name))
    return ops


def _parse_pattern_batch(query: str, files: list[dict]) -> list[RenameOp]:
    """Numbered prefix pattern from user text (prefix_01.ext)."""
    q = query.strip()
    stem = None
    pattern_match = re.search(
        r"(?:pattern|using pattern|prefix)\s+[\"']?([A-Za-z0-9_\- ]+)[\"']?",
        q,
        re.I,
    )
    if pattern_match:
        stem = pattern_match.group(1)
    if not stem:
        return []

    stem = stem.strip().replace(" ", "_")
    stem = re.sub(r"_+$", "", stem)
    if stem.lower() in STOP_TOKENS or len(stem) < 3:
        return []

    matched = _match_files(q, files)
    if not matched:
        if re.search(r"\b(photos?|images?|pictures?)\b", q, re.I):
            matched = [f for f in files if f.get("kind") == "image"]
        elif re.search(r"\b(pdfs?|documents?)\b", q, re.I):
            matched = [f for f in files if f.get("kind") in {"pdf", "docx", "text"}]
        elif re.search(r"\bvideos?\b", q, re.I):
            matched = [f for f in files if f.get("kind") == "video"]
    if not matched:
        matched = _filter_by_folder(files, _folder_hint(query))
    if not matched:
        return []
    if len(matched) > 40:
        matched = matched[:40]

    ops = []
    width = max(2, len(str(len(matched))))
    for i, row in enumerate(matched, start=1):
        ext = Path(row["name"]).suffix
        new_name = f"{stem}_{i:0{width}d}{ext}"
        if new_name == row["name"]:
            continue
        ops.append(RenameOp(path=row["path"], old_name=row["name"], new_name=new_name))
    return ops


def is_confirm(query: str) -> bool:
    q = (query or "").strip().lower()
    return q in {
        "yes", "y", "ok", "okay", "confirm", "do it", "go ahead", "apply",
        "rename now", "yes rename", "yes please", "sure", "proceed",
    } or bool(re.fullmatch(r"(yes[,.]?\s*)+(please|do it|rename)?", q))


def looks_like_rename_instruction(query: str) -> bool:
    """True for rename / organize follow-ups that should stay on the file-action path."""
    q = query or ""
    if re.search(
        r"\b(rename|renaming|move|moving|copy|copying|arrange|arranging|"
        r"organize|organising|organizing|create folder|make folder|"
        r"change (the )?names?|naming pattern|same form|content type)\b",
        q,
        re.I,
    ):
        return True
    if FILENAME_TOKEN.search(q) and re.search(r"\b(to|as|->)\b", q, re.I):
        return True
    if _is_name_content_style(q):
        return True
    return False


def plan_renames(query: str) -> list[RenameOp]:
    files = _indexed_files()
    ops = _parse_explicit_pairs(query, files)
    if ops:
        by_path = {op.path: op for op in ops}
        return list(by_path.values())
    ops = _parse_name_content_batch(query, files)
    if ops:
        return ops
    return _parse_pattern_batch(query, files)


def _rename_help_tips() -> str:
    """Build coaching tips from the user's indexed files (no hardcoded demos)."""
    files = _indexed_files()
    if not files:
        return (
            "Add some files first, then try:\n"
            "• rename oldname.pdf to newname.pdf\n"
            "• files in <folder>, rename like firstname_doctype"
        )
    sample = files[0]
    name = sample.get("name") or "file.pdf"
    stem = Path(name).stem
    # Suggest a content-style name from the sample itself.
    person = re.split(r"[_\-\s]", stem)[0] or "name"
    content = _infer_content_slug(name)
    folder = Path(sample.get("path") or "").parent.name or "that folder"
    return (
        "Try something like:\n"
        f"• rename {name} to {_slug(person)}_{content}{Path(name).suffix.lower() or '.pdf'}\n"
        f"• files in {folder}, rename like {_slug(person)}_{content}\n"
        "Then I’ll list the new names for you to confirm."
    )


def apply_renames(ops: list[RenameOp]) -> dict:
    if not can_modify_files():
        return {
            "ok": False,
            "error": "Advanced access is off. Turn on Advanced access first.",
            "applied": [],
            "failed": [],
        }
    applied = []
    failed = []
    for op in ops:
        src = Path(op.path)
        if not src.is_file():
            failed.append({"path": op.path, "error": "File not found"})
            continue
        new_name = _sanitize_new_name(op.new_name, op.path)
        if not new_name:
            failed.append({"path": op.path, "error": "Invalid new name"})
            continue
        dest = src.with_name(new_name)
        if dest.exists():
            failed.append({"path": op.path, "error": f"Already exists: {new_name}"})
            continue
        try:
            src.rename(dest)
        except OSError as exc:
            failed.append({"path": op.path, "error": str(exc)})
            continue
        store.move_file_path(str(src), str(dest), name=new_name)
        applied.append(
            {"old_path": str(src), "new_path": str(dest), "old_name": op.old_name, "new_name": new_name}
        )
    if applied:
        try:
            from local_rag.vector_index import invalidate

            invalidate()
        except Exception:
            pass
    return {"ok": not failed or bool(applied), "applied": applied, "failed": failed}


def handle_rename_query(query: str, *, session_id: str | None = None) -> dict:
    """Return an answer payload for rename intents (plan or apply)."""
    if not can_modify_files():
        return {
            "intent": "needs_file_access",
            "answer": (
                "I can help with that, but it needs Advanced access first. "
                "Advanced access covers renaming, moving, copying, creating folders, "
                "and arranging files or folders when you ask. It does not delete anything."
            ),
            "needs_access": True,
            "access_kind": "file_modify",
            "abstained": True,
            "sources": [],
            "rename_plan": [],
            "needs_confirm": False,
        }

    if is_confirm(query):
        pending = get_pending(session_id)
        if not pending:
            tip = _rename_help_tips()
            return {
                "intent": "file_rename",
                "answer": "There’s nothing waiting to rename.\n" + tip,
                "abstained": True,
                "sources": [],
                "rename_plan": [],
                "needs_confirm": False,
            }
        result = apply_renames(pending)
        clear_pending(session_id)
        if result["applied"]:
            lines = ["Done — renamed:"]
            for item in result["applied"]:
                lines.append(f"• {item['old_name']} → {item['new_name']}")
            if result["failed"]:
                lines.append("Some could not be renamed:")
                for item in result["failed"]:
                    lines.append(f"• {Path(item['path']).name}: {item['error']}")
            return {
                "intent": "file_rename",
                "answer": "\n".join(lines),
                "abstained": False,
                "sources": [],
                "rename_plan": [],
                "needs_confirm": False,
                "rename_result": result,
            }
        err = result["failed"][0]["error"] if result["failed"] else "Rename failed"
        return {
            "intent": "file_rename",
            "answer": f"Could not rename: {err}",
            "abstained": True,
            "sources": [],
            "rename_plan": [],
            "needs_confirm": False,
            "rename_result": result,
        }

    ops = plan_renames(query)
    if not ops:
        return {
            "intent": "file_rename",
            "answer": "I couldn’t build a file-change plan from that.\n" + _rename_help_tips(),
            "abstained": True,
            "sources": [],
            "rename_plan": [],
            "needs_confirm": False,
        }

    set_pending(session_id, ops)
    lines = ["Here’s the planned change for those files:"]
    for i, op in enumerate(ops[:20], start=1):
        lines.append(f"{i}. {op.old_name} → {op.new_name}")
    if len(ops) > 20:
        lines.append(f"…and {len(ops) - 20} more")
    lines.append("Say “yes” or press Apply changes to continue.")
    return {
        "intent": "file_rename",
        "answer": "\n".join(lines),
        "abstained": False,
        "sources": [
            {
                "path": op.path,
                "name": op.old_name,
                "kind": None,
                "text": f"Will become: {op.new_name}",
                "source_type": "document",
                "match_reasons": ["File change plan"],
            }
            for op in ops[:8]
        ],
        "rename_plan": [op.to_dict() for op in ops],
        "needs_confirm": True,
    }
