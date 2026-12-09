"""Deterministic conversation manager — session memory, intent, follow-ups."""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from local_rag import kb
from local_rag.preprocess import normalize_text, prepare_query

_lock = threading.Lock()
_sessions: dict[str, "Session"] = {}

FOLLOWUP_SHORT = re.compile(
    r"^(how|what|why|when|where|can|could|እንዴት|ምን|ለምን|መቼ)",
    re.I,
)

# Pronoun / continuation cues that should stick to the last focused file(s).
FILE_FOLLOWUP = re.compile(
    r"\b("
    r"it|its|itself|that|this|them|those|"
    r"the (video|file|photo|picture|image|clip|document|pdf|one)|"
    r"how long|how big|how large|duration|length|"
    r"what('s| is) the content|what('s| is) (it|that|this)|"
    r"tell me more|more about|and the content|what about (it|that|this)|"
    r"summarize|summary|main points|key points|tl;?dr"
    r")\b",
    re.I,
)

# Fresh topics that should NOT reuse the previous file focus.
# Match raw + normalized ("what's" → "what s" after normalize).
NEW_TOPIC = re.compile(
    r"\b("
    r"what('s|s| is) in (this|the) (chat|folder|library)|"
    r"what files|list (all )?(my )?files|overview|"
    r"another|different|other (file|video|photo)|"
    r"all (the )?(videos?|photos?|files?)|"
    r"\bcv\b|resume|recommendation letter|costsharing|cost sharing|"
    r"transcript|passport|yolo|vggt"
    r")\b",
    re.I,
)

# Explicit file mention — switch away from prior focus.
NAMED_FILE = re.compile(
    r"\b[\w.\-]+\.(pdf|docx?|xlsx?|pptx?|txt|md|mp4|mov|mkv|webm|jpe?g|png|gif|webp|py)\b",
    re.I,
)

# Curated health-KB intents must not stick across file-chat turns.
KB_STICKY_BLOCKLIST = frozenset(
    {
        "menstrual_pain",
        "pain_management",
        "emergency_escalation",
    }
)

FILEISH_HINT = re.compile(
    r"\b(file|files|folder|photo|photos|picture|image|pdf|document|chat|library|"
    r"indexed|attached|video|invoice|receipt|trip|vacation)\b",
    re.I,
)


@dataclass
class Session:
    session_id: str
    previous_intent: str | None = None
    previous_category: str | None = None
    previous_entry_id: str | None = None
    previous_language: str | None = None
    # Last files the assistant talked about — used for "it" / "how long" follow-ups.
    focus_paths: list[str] = field(default_factory=list)
    focus_names: list[str] = field(default_factory=list)
    focus_kinds: list[str] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


def get_or_create(session_id: str | None = None) -> Session:
    with _lock:
        if session_id and session_id in _sessions:
            session = _sessions[session_id]
            session.updated_at = time.time()
            return session
        sid = session_id or str(uuid.uuid4())
        session = Session(session_id=sid)
        _sessions[sid] = session
        return session


def classify_intent(question: str) -> str | None:
    """Keyword / curated-question overlap intent classifier (no LLM)."""
    kb.load_entries()
    prepared = prepare_query(question)
    q_tokens = set(prepared.expanded_terms)
    best_intent = None
    best_score = 0.0
    for row in kb.question_rows():
        row_tokens = set(normalize_text(row["question"]).split())
        if not row_tokens:
            continue
        overlap = len(q_tokens & row_tokens) / len(row_tokens)
        if overlap > best_score:
            best_score = overlap
            best_intent = row.get("intent")
    return best_intent if best_score >= 0.34 else None


def _focus_label(session: Session) -> str:
    if session.focus_names:
        return session.focus_names[0]
    if session.focus_paths:
        return Path(session.focus_paths[0]).name
    return "that file"


def resolve_followup(question: str, session: Session, *, prefer_files: bool = False) -> dict:
    """Expand short follow-ups using previous topic / focused files."""
    prepared = prepare_query(question)
    intent = classify_intent(question)
    resolved = prepared.raw
    used_context = False
    focus_paths: list[str] = []
    fileish_q = prefer_files or bool(FILEISH_HINT.search(prepared.normalized or prepared.raw or ""))

    # Don't let health-KB intents hijack file chats.
    if fileish_q and intent in KB_STICKY_BLOCKLIST:
        intent = None

    # Only treat as "short follow-up" when the question is actually brief.
    # Starting with "what" alone is not enough (that matches almost every query).
    short = len(prepared.tokens) <= 6
    sticky = session.previous_intent
    if sticky in KB_STICKY_BLOCKLIST and fileish_q:
        sticky = None

    norm = prepared.normalized or prepared.raw or ""
    named = [m.group(0) for m in NAMED_FILE.finditer(prepared.raw or "")]
    focus_names_l = {n.lower() for n in session.focus_names}
    # User named a different file → new topic, don't stick to prior focus.
    names_new_file = bool(named) and not any(n.lower() in focus_names_l for n in named)

    # Fresh topic on raw or normalized text (apostrophes break "what's" → "what s").
    is_new_topic = bool(NEW_TOPIC.search(norm) or NEW_TOPIC.search(prepared.raw or ""))

    # File chats: keep talking about the last mentioned file(s).
    if (
        prefer_files
        and session.focus_paths
        and not is_new_topic
        and not names_new_file
    ):
        wants_follow = bool(FILE_FOLLOWUP.search(norm) or FILE_FOLLOWUP.search(prepared.raw or "")) or (
            short
            and bool(FOLLOWUP_SHORT.search(norm) or FOLLOWUP_SHORT.search(prepared.raw or ""))
            and sticky in {"file_lookup", "file_metadata", "file_content", "file_followup"}
        )
        # Pronoun / continuation about duration/content after a focused file.
        if re.search(
            r"\b(how long|duration|length|what is (the )?content|what about (it|that|this)|tell me more)\b",
            norm,
            re.I,
        ):
            wants_follow = True
        # "tell me about <something new>" is a new lookup, not a sticky follow-up.
        if re.search(r"\btell me about\b", norm, re.I) and not re.search(
            r"\btell me about (it|that|this|them|those)\b", norm, re.I
        ):
            wants_follow = False
        # If they named the same focused file again, keep context.
        if named and any(n.lower() in focus_names_l for n in named):
            wants_follow = True
        if wants_follow:
            label = _focus_label(session)
            resolved = f"{prepared.raw} [referring to {label}]"
            used_context = True
            focus_paths = list(session.focus_paths)
            if re.search(r"\b(how long|duration|length|how big|size|when|date)\b", norm, re.I):
                intent = "file_metadata"
            elif re.search(r"\b(content|about|summarize|summary|what (is|does))\b", norm, re.I):
                intent = "file_content"
            else:
                intent = intent or "file_followup"

    if short and sticky and not intent and not fileish_q and not used_context:
        # Template: previous menstrual pain + "how can I relieve" style follow-up.
        if sticky == "menstrual_pain":
            if any(tok in prepared.normalized for tok in ["relieve", "help", "stop", "ማስታገስ", "ማርገብ", "ምን ማድረግ"]):
                intent = "pain_management"
                resolved = (
                    "የወር አበባ ህመምን እንዴት ማርገብ እችላለሁ?"
                    if prepared.language == "am"
                    else "How can menstrual pain be relieved?"
                )
                used_context = True
        if not used_context and session.previous_category:
            resolved = f"{session.previous_category}: {prepared.raw}"
            used_context = True
            intent = intent or sticky

    if intent is None and not fileish_q:
        intent = sticky
    if fileish_q and intent in KB_STICKY_BLOCKLIST:
        intent = None

    return {
        "session_id": session.session_id,
        "raw_question": prepared.raw,
        "resolved_question": resolved,
        "language": prepared.language,
        "intent": intent,
        "used_context": used_context,
        "focus_paths": focus_paths,
        "previous_intent": session.previous_intent,
        "previous_entry_id": session.previous_entry_id,
    }


def remember(
    session: Session,
    *,
    intent: str | None,
    category: str | None,
    entry_id: str | None,
    language: str | None,
    question: str,
    answer_preview: str,
    sources: list[dict] | None = None,
) -> None:
    # Never persist curated health-KB intents (they bleed into file chats).
    if intent in KB_STICKY_BLOCKLIST:
        session.previous_intent = None
        session.previous_category = None
        session.previous_entry_id = None
    else:
        session.previous_intent = intent or (
            session.previous_intent if session.previous_intent not in KB_STICKY_BLOCKLIST else None
        )
        session.previous_category = category or session.previous_category
        session.previous_entry_id = entry_id or session.previous_entry_id
    session.previous_language = language or session.previous_language

    # Update file focus from answer sources (deduped). Skip broad overviews.
    if sources and intent not in {"chat_overview", "greeting"}:
        paths: list[str] = []
        names: list[str] = []
        kinds: list[str] = []
        seen: set[str] = set()
        for src in sources:
            path = (src.get("path") or "").strip()
            name = (src.get("name") or (Path(path).name if path else "")).strip()
            key = path or name.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            if path:
                paths.append(path)
            if name:
                names.append(name)
            kinds.append((src.get("kind") or "").lower())
            if len(paths) >= 5:
                break
        if paths or names:
            session.focus_paths = paths
            session.focus_names = names
            session.focus_kinds = kinds

    session.turns.append(
        {
            "question": question,
            "intent": intent,
            "entry_id": entry_id,
            "focus": list(session.focus_names[:3]),
            "answer_preview": (answer_preview or "")[:200],
            "ts": time.time(),
        }
    )
    session.turns = session.turns[-20:]
    session.updated_at = time.time()
