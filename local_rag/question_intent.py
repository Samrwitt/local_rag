"""Question intent classification for Shelf answers.

Retrieval alone is not a final answer for extraction / language / visual asks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class QuestionPlan:
    intent: str
    needs_content: bool
    needs_llm: bool
    needs_vision: bool
    needs_language_id: bool
    is_retrieval_only: bool


# Intents the product understands.
INTENT_RETRIEVAL = "file_retrieval"
INTENT_EXTRACTION = "information_extraction"
INTENT_ATTRIBUTE = "attribute_identification"
INTENT_LANGUAGE = "language_identification"
INTENT_SUMMARIZE = "summarization"
INTENT_COMPARE = "comparison"
INTENT_COUNT = "counting"
INTENT_CALC = "calculation"
INTENT_REASONING = "reasoning"
INTENT_VISUAL = "visual_understanding"
INTENT_TRANSCRIPTION = "image_transcription"
INTENT_METADATA = "metadata"
INTENT_OVERVIEW = "overview"
INTENT_GREETING = "greeting"


_COUNT = re.compile(
    r"^\s*(how many|count|number of)\b.+\b(files?|photos?|images?|pdfs?|videos?|documents?)\b",
    re.I,
)
_CALC = re.compile(
    r"^\s*(\d+\s*[\+\-\*/×÷]\s*\d+|calculate|compute)\b|"
    r"^\s*what is\s+\d",
    re.I,
)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b", re.I)
_LANGUAGE = re.compile(
    r"\b(what|which)\s+language\b|"
    r"\blanguage\s+(is|of|on|in)\b|"
    r"\b(is|are)\s+(this|the|my|that)\b.+\b(in\s+)?(english|amharic|አማርኛ|arabic|french)\b|"
    r"\bwritten\s+in\b|"
    r"\b(english|amharic|አማርኛ)\s+or\s+(english|amharic|አማርኛ)\b",
    re.I,
)
_EXTRACTION = re.compile(
    r"\bwhat\s+is\s+(my|the|his|her|their|this|that)\s+\w[\w\s\-]{0,40}\b|"
    r"\b(passport|id|license|licence|phone|account|invoice|reference|serial|tin|ssn)\s*(number|no\.?|#)\b|"
    r"\b(extract|read|look up|lookup|get|give me)\b.+\b(number|name|date|amount|total|address|email|phone)\b|"
    r"\b(how much)\b.+\b(etb|birr|usd|\$|paid|owe|cost|fee|amount)\b|"
    r"\b(who\s+(is|signed|wrote|issued)|when\s+(was|is|did|does)\b.+\b(issued|signed|written|dated|expir\w*|due))\b|"
    r"\b(expir(?:e|es|ed|y|ing)|valid\s+until|date\s+of\s+(?:expiry|expiration|issue|birth))\b",
    re.I,
)
_ATTRIBUTE = re.compile(
    r"\b(what|which)\s+(type|kind|format|extension|size|resolution|page count|pages)\b|"
    r"\b(is|are)\s+(this|it|the file)\s+(a|an)\s+\w+",
    re.I,
)
_SUMMARIZE = re.compile(
    r"\b(summarize|summary|summarise|key points?|main (topics?|ideas?)|tl;?dr)\b|"
    r"\bwhat\s+(does|did|is)\b.+\b(say|about|talk about|cover|discuss)\b|"
    r"\btell me (what|about)\b|"
    r"\bexplain\b.+\b(doc|document|letter|file|pdf|note)\b",
    re.I,
)
_COMPARE = re.compile(
    r"\b(compare|difference|differences|vs\.?|versus|which (one|file) (is|has))\b",
    re.I,
)
_VISUAL = re.compile(
    r"\b(what\s+(do\s+you\s+)?see|describe\s+(this|the)\s+(image|photo|picture)|"
    r"who\s+is\s+in\s+(the|this)\s+(photo|image|picture)|"
    r"what\s+is\s+in\s+(the|this)\s+(photo|image|picture))\b",
    re.I,
)
_IMAGE_REF = r'(?:["\']?[^?\n]+\.(?:png|jpe?g|webp|tiff?|bmp|gif|hei[cf])["\']?|(?:this|that|the|my)\s+(?:image|photo|picture|screenshot|scan))'
_TRANSCRIPTION = re.compile(
    rf'^(?:please\s+)?(?:what\s+does\s+{_IMAGE_REF}\s+say|'
    rf'(?:transcribe|read|extract|show(?:\s+me)?)\s+(?:all\s+)?(?:the\s+)?text\s+(?:in|from|on)\s+{_IMAGE_REF}|'
    rf'(?:transcribe|read)\s+{_IMAGE_REF})\s*[?!.]*$', re.I,
)
_METADATA = re.compile(
    r"\b(when|what date|what year)\b.+\b(taken|created|modified|shot)\b|"
    r"\b(where|which (country|city))\b.+\b(taken|photo|gps)\b|"
    r"\b(camera|device|gps|exif)\b",
    re.I,
)
_RETRIEVAL = re.compile(
    r"^\s*(find|show|list|search|locate|open|where is)\b|"
    r"\b(do i have|is there|have i got)\b.+\b(file|photo|pdf|document|letter)\b|"
    r"\bfiles?\s+named?\b|"
    r"\b(show me|get me)\s+(the\s+)?(file|photo|pdf|document)s?\b",
    re.I,
)
_OVERVIEW = re.compile(
    r"\b(what('s| is) (in|inside)\b.+\b(folder|chat|library)\b|"
    r"\bgeneral (content|contents|overview)\b|"
    r"\bwhat('s| is) (this|these|those)\s*(all )?about\b)",
    re.I,
)
_CONTENT_GENERIC = re.compile(
    r"\b(content|contents|about|regarding|concerning)\b.+\b(letter|document|file|pdf|note|essay|cv|resume)\b|"
    r"\bon what\b|\babout what\b",
    re.I,
)


def classify_question(question: str) -> QuestionPlan:
    q = (question or "").strip()
    raw = re.sub(r'\s+\[referring to .*\]\s*$', '', q, flags=re.I)
    if _TRANSCRIPTION.fullmatch(raw):
        return QuestionPlan(INTENT_TRANSCRIPTION, True, False, True, False, False)
    from local_rag.preprocess import prepare_query
    prepared = prepare_query(q)
    if any(hint.startswith('spell_corrected:') for hint in prepared.intent_hints):
        q = prepared.normalized
    if not q:
        return QuestionPlan(INTENT_RETRIEVAL, False, False, False, False, True)
    if _GREETING.search(q) and len(q) < 40:
        return QuestionPlan(INTENT_GREETING, False, False, False, False, True)
    if _COUNT.search(q):
        return QuestionPlan(INTENT_COUNT, False, False, False, False, True)
    if _CALC.search(q) and not re.search(r"passport|letter|document|file|photo", q, re.I):
        return QuestionPlan(INTENT_CALC, False, False, False, False, True)
    if _LANGUAGE.search(q):
        return QuestionPlan(INTENT_LANGUAGE, True, True, False, True, False)
    if _VISUAL.search(q):
        return QuestionPlan(INTENT_VISUAL, True, True, True, False, False)
    # File-find / list asks before extraction so "find … passport" stays retrieval.
    if _RETRIEVAL.search(q) and not _EXTRACTION.search(q):
        return QuestionPlan(INTENT_RETRIEVAL, False, False, False, False, True)
    if _EXTRACTION.search(q):
        # "What is my passport number?" — needs OCR/content + LLM, not a file list.
        needs_vision = bool(re.search(r"\b(passport|id|license|licence|photo|image|receipt)\b", q, re.I))
        return QuestionPlan(INTENT_EXTRACTION, True, True, needs_vision, False, False)
    if _SUMMARIZE.search(q) or _CONTENT_GENERIC.search(q):
        return QuestionPlan(INTENT_SUMMARIZE, True, True, False, False, False)
    if _COMPARE.search(q):
        return QuestionPlan(INTENT_COMPARE, True, True, False, False, False)
    if _ATTRIBUTE.search(q):
        return QuestionPlan(INTENT_ATTRIBUTE, True, True, False, False, False)
    if _METADATA.search(q):
        return QuestionPlan(INTENT_METADATA, False, False, False, False, True)
    if _OVERVIEW.search(q):
        return QuestionPlan(INTENT_OVERVIEW, False, False, False, False, True)
    if _RETRIEVAL.search(q):
        return QuestionPlan(INTENT_RETRIEVAL, False, False, False, False, True)
    # Default: treat as content-seeking reasoning so we don't stop at filenames.
    return QuestionPlan(INTENT_REASONING, True, True, False, False, False)


def wants_content_inspection(question: str, result: dict | None = None) -> bool:
    plan = classify_question(question)
    if plan.needs_content:
        return True
    intent = ((result or {}).get("intent") or "").strip()
    if intent in {
        INTENT_EXTRACTION,
        INTENT_LANGUAGE,
        INTENT_SUMMARIZE,
        INTENT_COMPARE,
        INTENT_VISUAL,
        INTENT_ATTRIBUTE,
        INTENT_REASONING,
        "file_content",
    }:
        return True
    stages = (result or {}).get("stages") or {}
    return bool(stages.get("file_content") or stages.get("needs_content"))


def is_filename_list_answer(answer: str) -> bool:
    """Heuristic: extractive answers that only inventory files."""
    a = (answer or "").strip().lower()
    if not a:
        return True
    cues = (
        "here’s the best match",
        "here's the best match",
        "i found these",
        "i found this",
        "best match i found",
        "click a file name",
        "you can open it below",
        "እነዚህን",
        "አገኘሁ",
    )
    if any(c in a for c in cues):
        return True
    # Many numbered file lines, little analysis.
    lines = [ln for ln in a.splitlines() if ln.strip()]
    fileish = sum(
        1
        for ln in lines
        if re.search(r"\.(jpg|jpeg|png|pdf|docx?|xlsx?|txt|heic)\b", ln, re.I)
        or re.search(r"^\s*\d+\.\s+", ln)
    )
    if len(lines) >= 2 and fileish >= max(2, len(lines) - 1):
        return True
    return False


def answer_addresses_question(question: str, answer: str) -> bool:
    """False when an extraction/language ask got only a file list."""
    plan = classify_question(question)
    if plan.is_retrieval_only or not plan.needs_content:
        return True
    if is_filename_list_answer(answer):
        return False
    a = (answer or "").strip()
    if len(a) < 8:
        return False
    return True
