"""On-demand content inspection for answer generation.

Prefer cached chunks / OCR. Only process the strongest few candidates.
"""

from __future__ import annotations

from local_rag.performance import timed

import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger("local_rag.content_inspect")

_ETHIOPIC = re.compile(r"[\u1200-\u137F]")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")


def detect_text_language(text: str) -> dict[str, Any]:
    """Lightweight language ID for English / Amharic / mixed (no heavy model)."""
    raw = text or ""
    if not raw.strip():
        return {"language": "unknown", "confidence": 0.0, "ethiopic_ratio": 0.0, "latin_ratio": 0.0}
    ethiopic = len(_ETHIOPIC.findall(raw))
    latin = len(_LATIN_WORD.findall(raw))
    total = ethiopic + latin
    if total == 0:
        return {"language": "unknown", "confidence": 0.0, "ethiopic_ratio": 0.0, "latin_ratio": 0.0}
    e_ratio = ethiopic / total
    l_ratio = latin / total
    if e_ratio >= 0.55 and l_ratio >= 0.25:
        lang, conf = "multilingual", min(0.95, 0.5 + min(e_ratio, l_ratio))
    elif e_ratio >= 0.4:
        lang, conf = "amharic", min(0.95, 0.55 + e_ratio * 0.4)
    elif l_ratio >= 0.4:
        lang, conf = "english", min(0.95, 0.55 + l_ratio * 0.4)
    else:
        lang, conf = "unknown", 0.3
    return {
        "language": lang,
        "confidence": round(conf, 2),
        "ethiopic_ratio": round(e_ratio, 3),
        "latin_ratio": round(l_ratio, 3),
        "ethiopic_chars": ethiopic,
        "latin_words": latin,
    }


def _cached_text(hit: dict) -> str:
    parts = []
    for key in ("text", "preview", "question", "answer_en"):
        p = (hit.get(key) or "").strip()
        if not p:
            continue
        # Skip size-only image stubs — they create false ID matches (e.g. "268843 bytes").
        if key == "preview" and re.fullmatch(
            r"(image|photo|picture|video|audio)\s*[·•\-–]?\s*\d+\s*bytes?",
            p,
            re.I,
        ):
            continue
        parts.append(p)
    return "\n".join(parts).strip()


def _load_chunks_for_path(path: str, limit: int = 8) -> str:
    try:
        from local_rag.store import sqlite_store as store

        with store.connect() as conn:
            rows = conn.execute(
                "SELECT text FROM chunks WHERE path=? ORDER BY rowid LIMIT ?",
                (path, limit),
            ).fetchall()
        return "\n".join((r["text"] or "").strip() for r in rows if r["text"]).strip()
    except Exception as exc:  # noqa: BLE001
        log.debug("chunk load failed for %s: %s", path, exc)
        return ""


def _ocr_image(path: Path) -> str:
    """CPU-friendly OCR via existing Shelf OCR stack (Rapid/Tesseract preferred)."""
    try:
        # Prefer Tesseract/Rapid — avoid loading Paddle on the interactive path.
        import os

        prev = os.environ.get("SHELF_ENABLE_PADDLEOCR")
        os.environ["SHELF_ENABLE_PADDLEOCR"] = "0"
        try:
            from local_rag.models.ocr_engine import run_best_ocr

            text, _err, _engine = run_best_ocr(path)
            if text:
                return text.strip()
        finally:
            if prev is None:
                os.environ.pop("SHELF_ENABLE_PADDLEOCR", None)
            else:
                os.environ["SHELF_ENABLE_PADDLEOCR"] = prev
    except Exception as exc:  # noqa: BLE001
        log.debug("run_best_ocr failed: %s", exc)
    try:
        from local_rag.vision import run_ocr

        text, _err = run_ocr(path)
        return (text or "").strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("OCR failed for %s: %s", path, exc)
        return ""


def _quick_document_text(path: Path, limit: int = 6000) -> str:
    """Native parsers via extract.extract — no heavy Docling on interactive path."""
    try:
        import os

        # Keep interactive path light.
        prev = os.environ.get("SHELF_ENABLE_DOCLING")
        os.environ["SHELF_ENABLE_DOCLING"] = "0"
        try:
            from local_rag.extract import extract

            record = extract(path)
        finally:
            if prev is None:
                os.environ.pop("SHELF_ENABLE_DOCLING", None)
            else:
                os.environ["SHELF_ENABLE_DOCLING"] = prev
        text = getattr(record, "text", None) or getattr(record, "preview", None) or ""
        return (str(text) or "")[:limit]
    except Exception as exc:  # noqa: BLE001
        log.debug("doc extract failed %s: %s", path, exc)
        return ""


def enrich_hit(hit: dict, *, want_language: bool = False, force: bool = False) -> dict:
    """Return a copy of hit with text filled from cache / on-demand OCR or parse.

    Performance rule: use cached chunks first. Never re-OCR/parse when enough
    text is already indexed. Images stay metadata + OCR text only (no vision LLM).
    """
    out = dict(hit)
    path = (out.get("path") or "").strip()
    kind = (out.get("kind") or out.get("source_type") or "").lower()
    text = _cached_text(out)
    if path and len(text) < 80:
        chunked = _load_chunks_for_path(path)
        if chunked:
            text = (text + "\n" + chunked).strip() if text else chunked
    p = Path(path) if path else None
    # force only lowers the threshold slightly — never bypasses a rich cache.
    min_chars = 80 if force else 40
    if want_language:
        min_chars = max(min_chars, 80)
    if p and p.is_file() and len(text) < min_chars:
        if kind in {"image", "photo", "picture"} or p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".tif",
            ".tiff",
            ".heic",
            ".bmp",
        }:
            ocr = _ocr_image(p)
            if ocr:
                text = (text + "\n" + ocr).strip() if text else ocr
                out["ocr_on_demand"] = True
        elif kind in {"document", "pdf", "docx", "text"} or p.suffix.lower() in {
            ".pdf",
            ".docx",
            ".doc",
            ".txt",
            ".md",
            ".rtf",
            ".odt",
        }:
            doc = _quick_document_text(p)
            if doc:
                text = (text + "\n" + doc).strip() if text else doc
                out["extract_on_demand"] = True
    out["text"] = text[:8000]
    if want_language or out.get("need_language"):
        out["language_detection"] = detect_text_language(out["text"])
        if out["language_detection"]["language"] != "unknown":
            # Surface for the LLM in-band.
            lang = out["language_detection"]["language"]
            conf = out["language_detection"]["confidence"]
            out["text"] = (
                f"[Detected document language: {lang} (confidence {conf})]\n" + out["text"]
            )
    return out


def enrich_hits_for_question(
    question: str,
    hits: list[dict],
    *,
    max_files: int = 3,
) -> list[dict]:
    """Enrich top candidates only — keep interactive latency bounded."""
    from local_rag.question_intent import classify_question

    plan = classify_question(question)
    if not hits:
        return []
    # Prefer strong title matches first.
    ranked = sorted(
        hits,
        key=lambda h: (
            -float(h.get("title_match") or h.get("name_overlap") or 0.0),
            -float(h.get("score") or h.get("confidence") or 0.0),
        ),
    )
    # Dedupe by path *and* basename so copies of passport.jpg aren't OCR'd twice.
    seen_paths: set[str] = set()
    seen_names: set[str] = set()
    unique: list[dict] = []
    for h in ranked:
        path = (h.get("path") or "").strip()
        name = (h.get("name") or Path(path).name).lower()
        if path and path in seen_paths:
            continue
        if name and name in seen_names:
            continue
        if path:
            seen_paths.add(path)
        if name:
            seen_names.add(name)
        unique.append(h)

    # Extraction/visual: OCR at most 1 image (+ optional 1 doc). Language: up to 2 docs.
    budget = max_files
    if plan.intent in {"information_extraction", "visual_understanding"}:
        budget = min(budget, 2)
    elif plan.needs_language_id:
        budget = min(budget, 2)

    out: list[dict] = []
    ocr_used = 0
    for hit in unique[: max(budget, 1)]:
        kind = (hit.get("kind") or hit.get("source_type") or "").lower()
        is_image = kind in {"image", "photo", "picture"}
        # Only force expensive OCR/parse when needed and within budget.
        force = plan.needs_content
        if is_image and ocr_used >= 1 and plan.intent == "information_extraction":
            force = False
        enriched = enrich_hit(
            hit,
            want_language=plan.needs_language_id,
            force=force,
        )
        if enriched.get("ocr_on_demand"):
            ocr_used += 1
        out.append(enriched)
    for hit in unique[len(out) : len(out) + 2]:
        out.append(dict(hit))
    return out


def language_direct_answer(hits: list[dict]) -> str | None:
    """If language detection is confident, answer without the LLM."""
    from local_rag.answer_format import format_fact_answer

    for hit in hits:
        det = hit.get("language_detection") or detect_text_language(hit.get("text") or "")
        lang = det.get("language")
        conf = float(det.get("confidence") or 0)
        if lang in {"english", "amharic", "multilingual"} and conf >= 0.6 and (hit.get("text") or "").strip():
            name = hit.get("name") or Path(hit.get("path") or "").name or "that file"
            label = {
                "english": "English",
                "amharic": "Amharic",
                "multilingual": "both English and Amharic (mixed)",
            }[lang]
            return format_fact_answer(
                f"It’s written in **{label}**.",
                source_name=name,
            )
    return None


_FIELD_FROM_WHAT_IS = re.compile(
    r"^\s*(?:what(?:\s+is|['’]s)|(?:can|could)\s+you\s+tell\s+me|tell\s+me)\s+"
    r"(?:my|the|his|her|their|this|that)\s+(.+?)\s*\??\s*$",
    re.I,
)
_FIELD_NAMED = re.compile(
    r"\b((?:passport|id|license|licence|phone|account|invoice|reference|serial|"
    r"tin|ssn|student\s*id|employee\s*id|policy)\s*(?:number|no\.?|#)?|"
    r"given\s+name|first\s+name|surname|family\s+name|last\s+name|(?:full\s+)?name|"
    r"date\s+of\s+(?:birth|expiry|expiration|issue)|(?:expiry|expiration)\s+date|"
    r"nationality|amount|total|email|address)\b",
    re.I,
)
_WHEN_DATE = re.compile(
    r"\bwhen\s+does\b.+\b(expir\w*|end|run\s+out)\b|"
    r"\bwhen\s+(?:was|is|was)\b.+\b(issued|born|signed)\b|"
    r"\b(expir(?:e|es|y|ing)|valid\s+until)\b",
    re.I,
)
_DATE_VALUE = re.compile(
    r"\b(\d{1,2}\s+(?:JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUN(?:E)?|"
    r"JUL(?:Y)?|AUG(?:UST)?|SEP(?:T(?:EMBER)?)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
    r"\s+\d{2,4})\b",
    re.I,
)
_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
# Strip doc context: "… in the passport", typos like "inn".
_DOC_CONTEXT = re.compile(
    r"\s+(?:(?:shown|printed|written|listed)\s+)?\b(?:in|inn|on|from|of|for)\s+(?:the\s+|my\s+|this\s+|that\s+)?"
    r"(?:passport|document|file|letter|photo|image|pdf|scan)\b.*$",
    re.I,
)
# Generic ID-like tokens near a label (letters+digits, not a year alone).
_IDISH = re.compile(r"\b([A-Z]{1,4}\d{5,}|\d{6,}[A-Z]{0,3})\b")
_EMAIL = re.compile(r"\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b", re.I)
_AMOUNT = re.compile(
    r"(?:ETB|USD|EUR|GBP|\$|birr)\s*[\d,]+(?:\.\d+)?|[\d,]+(?:\.\d+)?\s*(?:ETB|USD|EUR|GBP|birr)",
    re.I,
)
_BYTE_META = re.compile(r"\b\d+\s*bytes?\b", re.I)
_LABEL_NO = re.compile(r"(?:number|no\.?|#)\b", re.I)
_PERSON_NAME = re.compile(r"\b([A-Z][A-Za-z]{1,}(?:\s+[A-Z][A-Za-z]{1,}){0,3})\b")


def _normalize_field(field: str) -> str:
    f = re.sub(r"\s+", " ", (field or "").strip(" ?.!"))
    f = _DOC_CONTEXT.sub("", f).strip(" ?.!")
    f = re.sub(r"\binn\b", "in", f, flags=re.I)
    return f.strip()


def _requested_source_hits(question,hits):
    context=question.strip().rstrip('?.!')
    mentioned=[hit for hit in hits if hit.get('name') and re.search(r'(?<![\w.-])'+re.escape(hit['name'])+r'(?![\w.-])',context,re.I)]
    named=re.findall(r"""[^\s"']+\.(?:pdf|docx|pptx|xlsx|xlsm|csv|txt|md|png|jpe?g|tiff?|webp|bmp|gif|hei[cf])\b""",context,re.I)
    if named and any(not any(hit['name'].casefold().endswith(Path(name).name.casefold()) for hit in mentioned) for name in named):return []
    if mentioned:
        paths=[hit for hit in mentioned if hit.get('path') and hit['path'] in context]
        if paths:return paths
        by_name={}
        for hit in mentioned:by_name.setdefault(hit['name'].casefold(),set()).add(hit.get('path'))
        if any(len(paths)>1 for paths in by_name.values()):return []
        return mentioned
    return hits


def _question_field(question: str) -> str | None:
    q = (question or "").strip()
    q = re.sub(r'\s+\[referring to .*\]\s*$', '', q, flags=re.I)
    q=re.sub(r'''\s+(?:(?:shown|printed|written|listed)\s+)?(?:in|from|on)\s+(?:["'][^"']+\.[A-Za-z]{2,8}["']|[^\s?]+\.[A-Za-z]{2,8})[?!.]?\s*$''','',q,flags=re.I)
    from local_rag.preprocess import prepare_query
    prepared = prepare_query(q)
    if any(hint.startswith('spell_corrected:') for hint in prepared.intent_hints):
        q = prepared.normalized
    if _WHEN_DATE.search(q):
        if re.search(r"expir|valid\s+until|run\s+out", q, re.I):
            return "date of expiry"
        if re.search(r"\bborn|birth\b", q, re.I):
            return "date of birth"
        if re.search(r"\bissued\b", q, re.I):
            return "date of issue"
    m = _FIELD_FROM_WHAT_IS.search(q)
    if m:
        return _normalize_field(m.group(1)) or None
    from local_rag.question_intent import INTENT_EXTRACTION, classify_question
    m = _FIELD_NAMED.search(q) if classify_question(q).intent == INTENT_EXTRACTION else None
    if m:
        return _normalize_field(m.group(1)) or None
    return None


def _format_ocr_date(raw: str) -> str:
    """Turn OCR dates like '30 MAY 27' into '30 May 2027' when possible."""
    m = _DATE_VALUE.search(raw or "")
    if not m:
        return (raw or "").strip()
    day_s, mon_s, year_s = re.split(r"\s+", m.group(1).strip(), maxsplit=2)
    mon = _MONTHS.get(mon_s.lower()[:3]) or _MONTHS.get(mon_s.lower())
    try:
        day = int(day_s)
        year = int(year_s)
    except ValueError:
        return m.group(1).title()
    if year < 100:
        year += 2000 if year < 70 else 1900
    mon_name = mon_s[:1].upper() + mon_s[1:].lower()
    if len(mon_s) <= 3 and mon:
        # Prefer full-ish short month from OCR token.
        names = [
            "",
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ]
        mon_name = names[mon]
    return f"{day} {mon_name} {year}"


def _field_kind(field: str) -> str:
    f = (field or "").lower()
    if re.search(r"\b(email)\b", f):
        return "email"
    if re.search(r"\b(amount|total|fee|cost|paid)\b", f):
        return "amount"
    if re.search(
        r"\b(given\s+name|first\s+name|surname|family\s+name|last\s+name|full\s+name|\bname\b)\b",
        f,
    ):
        return "name"
    if re.search(r"\b(date|birth|issued|issue|expiry|expir|expiration)\b", f):
        return "date"
    if re.search(r"\b(number|no\.?|#|code|serial|reference|tin|ssn)\b", f) or re.search(
        r"\b(passport|license|licence|account|invoice|policy)\s*(number|no\.?|#)?\b", f
    ):
        if re.search(r"\b(number|no\.?|#|id|code|serial|reference|tin|ssn)\b", f):
            return "id"
        if re.search(r"\b(id)\b", f):
            return "id"
    if re.search(r"\b(nationality)\b", f):
        return "name"  # word value, not an ID
    return "generic"


def _label_patterns(field: str, *, kind: str) -> list[re.Pattern[str]]:
    """Build label matchers from the asked field (no document-type hardcoding)."""
    raw = (field or "").strip().lower()
    raw = re.sub(r"\b(number|no\.?|#)\b", " ", raw)
    stop = {"my", "his", "her", "their", "this", "that"}
    tokens = [t for t in re.split(r"[^a-z0-9]+", raw) if t and t not in stop]
    if not tokens:
        return []
    joined = r"[\s/_\-]*".join(re.escape(t) for t in tokens)
    if kind == "id":
        suffix = r"\s*(?:number|no\.?|#)" if re.search(r"\b(number|no)\b|#", field, re.I) else r"(?:\s*(?:number|no\.?|#))?"
        return [re.compile(rf"\b{joined}{suffix}\s*[:\-–]?\s*([A-Za-z0-9][A-Za-z0-9._/\-]{{2,}})", re.I)]
    if kind == 'generic':
        return [re.compile(rf'^\s*(?:Slide \d+:[ \t]*)?{joined}[ \t]*(?:[:–-]\s*|\n\s*)([^\r\n]{{1,600}})$', re.I | re.M)]
    # Name / generic: capture words after the label (same or next line).
    return [
        re.compile(
            rf"(?:{joined})\s*[:/\-–]?\s*(?:[A-Za-z0-9]{{1,12}}/)?\s*"
            rf"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){{0,3}})",
            re.I,
        ),
        re.compile(
            rf"(?:{joined})[^\n]{{0,40}}\n[^\nA-Z]*"
            rf"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){{0,3}})",
            re.I,
        ),
    ]


def _clean_person_name(raw: str) -> str | None:
    s = (raw or "").splitlines()[0].strip(" .,:;/")
    # Drop OCR junk prefixes like "19TThULe/SAMRAWIT KA"
    if "/" in s:
        s = s.split("/")[-1].strip()
    s = re.sub(r"^[^A-Za-z]+", "", s)
    # Stop before next field words glued by OCR.
    s = re.split(
        r"\b(?:In|Nationality|Sex|Date|Place|Passport|Type|Country|Authority)\b",
        s,
        maxsplit=1,
    )[0].strip()
    m = _PERSON_NAME.search(s)
    if not m:
        return None
    name = m.group(1).strip()
    if name.lower() in {
        "given",
        "name",
        "surname",
        "nationality",
        "passport",
        "ethiopia",
        "ethiopian",
        "eth",
        "female",
        "male",
        "type",
        "country",
        "code",
        "ep",
    }:
        return None
    if len(name) < 3:
        return None
    if any(ch.isdigit() for ch in name):
        return None
    return name.title() if name.isupper() else name


def _value_near_label(text: str, field: str) -> str | None:
    if not text or not field:
        return None
    field_l = field.lower()
    kind = _field_kind(field_l)
    if kind in {'email', 'amount'}:
        for pattern in _label_patterns(field, kind='generic'):
            for match in pattern.finditer(text):
                raw = match[1].strip()
                if kind == 'email' and _EMAIL.fullmatch(raw):
                    return raw
                if kind == 'amount' and re.fullmatch(r'(?:[A-Z]{3}|[$€£¥₹])?\s*[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:[A-Z]{3}|birr|[$€£¥₹])?',raw,re.I):
                    return raw
        if kind == 'email' and field_l.strip() == 'email':
            values = set(_EMAIL.findall(text))
            return next(iter(values)) if len(values) == 1 else None
        return None

    field_tokens = {t for t in re.split(r"[^a-z0-9]+", field_l) if len(t) > 1}

    def _ok_value(val: str) -> bool:
        v = (val or "").strip(" .,:;")
        if len(v) < 2:
            return False
        if v.lower() in {
            "number",
            "no",
            "name",
            "date",
            "type",
            "code",
            "p",
            "passport",
            "surname",
            "nationality",
            "given",
            "sex",
            "authority",
        }:
            return False
        if v.lower() in field_tokens:
            return False
        if kind == "id" and not any(ch.isdigit() for ch in v):
            return False
        if kind == "name" and any(ch.isdigit() for ch in v):
            return False
        return True

    def _id_candidates(window: str) -> list[str]:
        out: list[str] = []
        for m in _IDISH.finditer(window):
            val = m.group(1)
            if window[m.end() : m.end() + 6].lower().lstrip().startswith("byte"):
                continue
            if val.isdigit() and len(val) == 4 and 1900 <= int(val) <= 2100:
                continue
            if _ok_value(val):
                out.append(val)
        out.sort(
            key=lambda v: (
                0 if re.search(r"[A-Za-z]", v) and re.search(r"\d", v) else 1,
                -len(v),
            )
        )
        return out

    # Name fields: never fall back to passport/document IDs.
    if kind == "name":
        # MRZ first — more reliable than noisy OCR labels.
        mrz = re.search(
            r"P<[A-Z]{3}([A-Z]+)<<([A-Z]+(?:<[A-Z]+)*)",
            text,
        )
        if mrz:
            surname = mrz.group(1).replace("<", " ").strip().title()
            given = mrz.group(2).replace("<", " ").strip().title()
            if re.search(r"surname|family|last\s+name", field_l):
                return surname or None
            if re.search(r"given|first", field_l):
                return given or None
            if re.search(r"full\s+name|\bname\b", field_l):
                full = f"{given} {surname}".strip()
                return full or None
        for pat in _label_patterns(field, kind=kind):
            m = pat.search(text)
            if m:
                cleaned = _clean_person_name(m.group(1))
                if cleaned and _ok_value(cleaned):
                    return cleaned
        return None

    if kind == "id":
        for pat in _label_patterns(field, kind=kind):
            for match in pat.finditer(text):
                if _ok_value(match.group(1)):
                    return match.group(1).strip(" .,:;")
        return None

    if kind == "date":
        # Prefer a real date token near expiry/issue/birth labels.
        label_hints = []
        if re.search(r"expir", field_l):
            label_hints = [r"date\s+of\s+expir\w*", r"expir\w*\s*date", r"expir\w*"]
        elif re.search(r"birth", field_l):
            label_hints = [r"date\s+of\s+birth", r"birth\s*date", r"birth"]
        elif re.search(r"issue", field_l):
            label_hints = [r"date\s+of\s+issue", r"issue\s*date", r"issue"]
        else:
            label_hints = [re.escape(t) for t in field_l.split() if len(t) > 2]
        for hint in label_hints:
            for lm in re.finditer(hint, text, re.I):
                window = text[lm.end() : min(len(text), lm.end() + 120)].lstrip(" :/\t\r\n-–")
                dm = _DATE_VALUE.match(window)
                if dm:
                    return _format_ocr_date(dm.group(1))
        return None

    # Generic: label match only — no whole-document ID fallback.
    for pat in _label_patterns(field, kind=kind):
        m = pat.search(text)
        if m:
            val = m.group(1).strip(" .,:;")
            if kind == "name":
                val = _clean_person_name(val) or ""
            if val and _ok_value(val):
                return val
    return None


def extraction_direct_answer(question: str, hits: list[dict]) -> str | None:
    """Answer extraction from cached/OCR text without the LLM when evidence is clear."""
    from local_rag.answer_format import format_fact_answer

    field = _question_field(question)
    if not field:
        return None
    kind = _field_kind(field)
    for hit in _requested_source_hits(question,hits):
        text = (hit.get("text") or "").strip()
        if len(text) < 12:
            continue
        # Strip language banner if present.
        text_body = re.sub(r"^\[Detected document language:[^\]]+\]\s*", "", text)
        value = _value_near_label(text_body, field)
        if not value:
            continue
        from local_rag.fact_answers import _NUMBER
        # A vector of numbers needs its column labels; it is not one scalar fact.
        if re.fullmatch('(?:'+_NUMBER+r'\s+)+'+_NUMBER,value):continue
        name = hit.get("name") or Path(hit.get("path") or "").name or "a matching file"
        if kind == "date" and re.search(r"expir", field):
            lead = f"It expires on **{value}**."
        elif kind == "date" and re.search(r"birth", field):
            lead = f"The date of birth is **{value}**."
        elif kind == "date" and re.search(r"issue", field):
            lead = f"It was issued on **{value}**."
        elif kind == "id" or "number" in field:
            lead = f"Your {field} is **{value}**."
        elif kind == "name":
            lead = f"The {field} is **{value}**."
        else:
            lead = f"The {field} is **{value}**."
        return format_fact_answer(lead, source_name=name)
    return None


def hits_have_usable_text(hits: list[dict], *, min_chars: int = 80) -> bool:
    return any(len((h.get("text") or "").strip()) >= min_chars for h in hits or [])


_PASSPORT_ROWS = re.compile(
    r'^[ \t]*P[A-Z<][A-Z]{3}[A-Z<]{39}[ \t]*\r?\n'
    r'[ \t]*(?P<row>[A-Z0-9<]{44})[ \t]*$', re.M
)
_PASSPORT_NUMBER_FIELD = re.compile(r'passport\s+(?:number|no\.?|#)', re.I)


def _valid_check_digit(text: str, digit: str) -> bool:
    if not digit.isdigit():
        return False
    alphabet = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    weights = (7, 3, 1)
    return sum((0 if char == '<' else alphabet.index(char)) * weights[index % 3]
               for index, char in enumerate(text)) % 10 == int(digit)


def _passport_number_answer(question: str, hits: list[dict]) -> dict | None:
    """Read a two-line passport zone only when its check digits agree."""
    from local_rag.grounding import evidence_item, identity, source_cards

    field = _question_field(question) or ''
    if not _PASSPORT_NUMBER_FIELD.fullmatch(field):
        return None
    matches = {}
    for hit in _requested_source_hits(question, hits):
        text = hit.get('text') or ''
        for match in _PASSPORT_ROWS.finditer(text):
            row = match['row']
            number = row[:9].rstrip('<')
            if not re.fullmatch(r'[A-Z0-9]{3,9}', number) or not any(c.isdigit() for c in number):
                continue
            if not re.fullmatch(r'[A-Z]{3}[0-9]{7}[MF<][0-9]{7}', row[10:28]):
                continue
            composite = row[:10] + row[13:20] + row[21:43]
            if not all(_valid_check_digit(data, digit) for data, digit in (
                (row[:9], row[9]), (row[13:19], row[19]), (row[21:27], row[27]), (composite, row[43]),
            )):
                continue
            # Keep only the answering field in the evidence sent to the chat.
            start = match.start('row')
            proof = evidence_item(hit, number, start=start, end=start + len(number))
            matches[number] = (proof, 'checked_passport_zone')
        # An explicit number that disagrees with the checked zone is ambiguous.
        for pattern in _label_patterns(field, kind='id'):
            for match in pattern.finditer(text):
                value = match[1]
                if re.fullmatch(r'[A-Z0-9]{3,12}', value, re.I) and any(c.isdigit() for c in value):
                    proof = evidence_item(hit, match[0], start=match.start(), end=match.end())
                    matches.setdefault(value, (proof, 'label_extraction'))
    if len(matches) != 1:
        return None
    number, (proof, method) = next(iter(matches.items()))
    lead = 'Your' if re.search(r'\bmy\b', question, re.I) else 'The'
    answer = f'{lead} passport number is **{number}**.'
    claim = {'claim_id': identity(['passport_number', proof['evidence_id']]), 'kind': 'extracted',
             'method': method, 'field': 'passport number', 'value': number,
             'text': answer, 'evidence_ids': [proof['evidence_id']], 'source_ids': [proof['source_id']]}
    return {'answer': answer, 'claims': [claim], 'evidence': [proof], 'sources': source_cards([proof]),
            'abstained': False, 'grounding': {'valid': True, 'mode': 'deterministic_label_extraction', 'inferred': False}}


@timed('content_inspection')
def extraction_grounded_answer(question: str, hits: list[dict]) -> dict | None:
    """Bind deterministic label extraction to the actual window that reproduces it."""
    from local_rag.grounding import evidence_item, source_cards, identity
    from local_rag.fact_answers import numeric_fact_answer
    from local_rag.credential_answers import is_major_question, major_answer
    if is_major_question(question):
        return major_answer(question, hits)
    field = _question_field(question)
    if field and _PASSPORT_NUMBER_FIELD.fullmatch(field):
        return _passport_number_answer(question, hits)
    numeric=numeric_fact_answer(question,hits)
    if numeric:return numeric
    if not field:return None
    matches = {}
    for hit in _requested_source_hits(question,hits):
        answer=extraction_direct_answer(question,[hit])
        if not answer:continue
        answer=answer.partition('\n\nSource: ')[0]
        text=hit.get('text') or ''
        value=_value_near_label(re.sub(r'^\[Detected document language:[^\]]+\]\s*','',text),field)
        candidates=[]
        tokens=[token for token in re.findall(r'\w{3,}',field) if token.lower() not in {'the','what','does'}]
        pattern='|'.join(re.escape(token) for token in tokens)
        if pattern:
            for match in list(re.finditer(pattern,text,re.I))[:32]:
                start=max(0,text.rfind('\n',0,max(0,match.start()-120))+1)
                end=text.find('\n',min(len(text),match.end()+240))
                candidates.append((start,len(text) if end<0 else end))
        candidates.append((0,len(text)))
        for start,end in candidates:
            quote=text[start:end]
            if _value_near_label(quote,field)!=value:continue
            item=evidence_item(hit,quote,start=start,end=end)
            claim={'claim_id':identity(['extraction',item['evidence_id'],field,value]),'kind':'extracted',
                   'field':field,'value':value,'text':answer,'method':'label_extraction',
                   'evidence_ids':[item['evidence_id']],'source_ids':[item['source_id']]}
            matches.setdefault(value, {'answer':answer,'claims':[claim],'evidence':[item],'sources':source_cards([item]),
                    'grounding':{'valid':True,'mode':'deterministic_label_extraction','inferred':False},'abstained':False})
            break
    return next(iter(matches.values())) if len(matches)==1 else None


def image_transcription_answer(records: list[dict], *, max_chars: int = 1200) -> dict | None:
    """Return the actual image text when transcription is the requested task."""
    from local_rag.grounding import evidence_item, identity, source_cards

    images = [record for record in records if record.get('kind') == 'image' and record.get('text', '').strip()]
    if len({record['path'] for record in images}) != 1:
        return None
    evidence = []
    seen = set()
    remaining = max_chars
    incomplete = False
    for record in images:
        text = record['text'].strip()
        if text in seen:
            continue
        seen.add(text)
        if len(text) > remaining:
            incomplete = True
            text = text[:remaining].rsplit(None, 1)[0] if remaining > 0 else ''
        if not text:
            break
        offset = len(record['text']) - len(record['text'].lstrip())
        evidence.append(evidence_item(record, text, start=offset, end=offset + len(text)))
        remaining -= len(text)
        if incomplete:
            break
    if not evidence:
        return None
    answer = '\n\n'.join(item['quote'] for item in evidence)
    if incomplete:
        answer += '\n\nThere’s more text in the image.'
    claims = [{'claim_id': identity(['image_text', item['evidence_id']]), 'kind': 'directly_stated',
               'text': item['quote'], 'evidence_ids': [item['evidence_id']],
               'source_ids': [item['source_id']]} for item in evidence]
    return {'answer': answer, 'claims': claims, 'evidence': evidence, 'sources': source_cards(evidence),
            'abstained': False, 'answer_incomplete': incomplete,
            'grounding': {'valid': True, 'mode': 'image_transcription', 'inferred': False}}


@timed('content_inspection')
def language_grounded_answer(hits: list[dict]) -> dict | None:
    """Language is a derived classification, not a statement quoted from a file."""
    from local_rag.grounding import evidence_item, source_cards, identity
    for hit in hits:
        answer=language_direct_answer([hit])
        if not answer:continue
        text=hit.get('text') or ''
        detected=hit.get('language_detection') or detect_text_language(text)
        item=evidence_item({**hit,'record_digest':identity(text)},text[:600],start=0,end=min(600,len(text)))
        claim={'claim_id':identity(['language',item['evidence_id'],detected]),'kind':'inferred',
               'text':answer,'method':'script_and_word_language_detection','language':detected.get('language'),
               'confidence':detected.get('confidence'),'evidence_ids':[item['evidence_id']],
               'source_ids':[item['source_id']],'input_text_digest':identity(text)}
        return {'answer':answer+'\nLanguage identification is inferred from the indexed writing.',
                'claims':[claim],'evidence':[item],'sources':source_cards([item]),'abstained':False,
                'grounding':{'valid':True,'mode':'deterministic_language_classification','inferred':True}}
    return None
