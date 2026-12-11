"""Multi-stage retrieval pipeline (no generative LLM).

Stages:
1. Query preprocessing
2. Conversational resolve (optional session)
3. Dense semantic search (KB + documents)
4. Lexical BM25 / n-grams
5. Hybrid RRF
6. Cross-encoder rerank (optional)
7. Confidence + safety validation
8. Verified answer selection
"""

from __future__ import annotations

from local_rag.performance import timed

import re
from pathlib import Path

import numpy as np


def re_search_generic_media(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(my|all|show|list|find)?\s*(videos?|photos?|pictures?|images?|documents?|files?|pdfs?)\b",
            normalized or "",
            re.I,
        )
    )


# Filler words that dilute filename/title matching in natural questions.
_TITLE_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "from", "with",
    "about", "what", "when", "where", "who", "how", "did", "do", "does", "is",
    "are", "was", "were", "my", "me", "i", "you", "your", "our", "this", "that",
    "these", "those", "into", "over", "under", "than", "then", "also", "any",
    "have", "has", "had", "write", "wrote", "written", "tell", "show", "find",
    "please", "can", "could", "would", "should", "there", "here", "attached",
    "attach", "file", "files", "folder", "chat", "library", "photo", "photos",
    "picture", "pictures", "image", "images", "pic", "document", "documents",
    "pdf", "pdfs", "video", "videos", "called", "named", "like", "looking",
    "look", "see", "got", "get", "want", "need", "some", "something", "one",
}


def _title_query_terms(text: str) -> set[str]:
    """Content-bearing tokens used for filename/title matching."""
    return {
        t
        for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower().replace("_", " ").replace("-", " "))
        if t not in _TITLE_STOP
    }


def title_match_score(query: str, filename: str, *, query_terms=None) -> float:
    """How well a filename/title matches the ask. Prefer exact title tokens.

    Examples:
      "is there a passport attached?" + passport.jpg → ~1.0
      "Messi photos" + Messi_Grayscale.png → high
      "passport" + tempo.jpg → 0.0
    """
    q_terms = _title_query_terms(query) if query_terms is None else query_terms
    if not q_terms or not filename:
        return 0.0
    stem = Path(filename).stem.lower().replace("_", " ").replace("-", " ")
    name_l = filename.lower()
    name_terms = set(re.findall(r"[a-z0-9]{3,}", stem))
    if not name_terms:
        return 0.0

    # Exact token hits in the filename (passport ∈ passport.jpg).
    hits = q_terms & name_terms
    # Also count query tokens that appear as substrings of the stem
    # (e.g. costsharing ∈ Samrawit_Kahsay_costsharing).
    for qt in q_terms:
        if len(qt) >= 4 and qt in stem.replace(" ", ""):
            hits.add(qt)

    if not hits:
        return 0.0

    # Full stem equals a query token → decisive.
    stem_compact = re.sub(r"[^a-z0-9]+", "", stem)
    for qt in q_terms:
        if stem_compact == qt or stem_compact.startswith(qt) and len(qt) >= 5:
            return 1.0

    # Fraction of distinctive query terms covered by the title, with a floor
    # when at least one strong title token matched.
    coverage = len(hits) / max(1, len(q_terms))
    strength = max(len(t) for t in hits) / 10.0
    return min(1.0, max(0.72, 0.55 * coverage + 0.45 * min(1.0, strength) + 0.25 * coverage))


def _apply_clip_boost(question: str, prepared, meta_by_id: dict, dense_scored: list) -> None:
    """If CLIP vectors exist, lift image chunks that match the query visually."""
    norm = (prepared.normalized or question or "").lower()
    visual = bool(
        re.search(r"\b(photo|photos|picture|pictures|image|images|pic|screenshot)\b", norm)
        or re.search(r"\b(mountains?|beach|food|hotel|landmark|street|cafe)\b", norm)
    )
    if not visual:
        return
    try:
        from local_rag.vision import clip_text_embedding

        qclip = clip_text_embedding(prepared.normalized or question)
    except Exception:
        return
    if qclip is None:
        return
    qclip = np.asarray(qclip, dtype=np.float32)
    try:
        with store.connect() as conn:
            rows = conn.execute(
                "SELECT path, clip_vector FROM files WHERE kind = 'image' AND clip_vector IS NOT NULL"
            ).fetchall()
    except Exception:
        return
    path_score = {}
    for row in rows:
        blob = row["clip_vector"]
        if not blob:
            continue
        vec = np.frombuffer(blob, dtype=np.float32)
        path_score[row["path"]] = float(vec @ qclip)
    if not path_score:
        return
    by_id = {doc_id: i for i, (doc_id, _) in enumerate(dense_scored)}
    for doc_id, meta in meta_by_id.items():
        if meta.get("kind") != "image":
            continue
        score = path_score.get(meta.get("path"))
        if score is None:
            continue
        meta["clip_score"] = score
        boost = 0.12 * max(0.0, score)
        if doc_id in by_id:
            old = dense_scored[by_id[doc_id]][1]
            dense_scored[by_id[doc_id]] = (doc_id, old + boost)
        else:
            dense_scored.append((doc_id, score + boost))


def _missing_trip_country_evidence(trip_hints: dict | None) -> bool:
    """True when the user asked for a trip/country that is not in the index."""
    hints = trip_hints or {}
    country = hints.get("country")
    if not country:
        return False
    # Require trip-ish wording OR an explicit year so plain "Italy" docs still search.
    if not (hints.get("trip") or hints.get("year")):
        return False
    want = str(country).lower()
    try:
        with store.connect() as conn:
            rows = conn.execute("SELECT country, path, name FROM files").fetchall()
    except Exception:
        return True
    for row in rows:
        if (row["country"] or "").lower() == want:
            return False
        blob = f"{row['path'] or ''} {row['name'] or ''}".lower()
        if want in blob or want.replace(" ", "") in blob.replace(" ", ""):
            return False
        # Common aliases for Italy / UK etc.
        if want == "italy" and re.search(r"\b(italy|italia|rome|roma|milan|florence)\b", blob):
            return False
        if want == "ethiopia" and re.search(r"\b(ethiopia|addis)\b", blob):
            return False
    return True

from local_rag import confidence, conversation, kb, store
from local_rag.explain import attach_explanations
from local_rag.hybrid import attach_meta, reciprocal_rank_fusion
from local_rag.lexical import BM25Index, LexDoc
from local_rag.place import parse_trip_query
from local_rag.preprocess import prepare_query
from local_rag.relations import expand_with_relations
from local_rag.rerank import rerank
from local_rag.settings import (
    MIN_CONFIDENCE,
    RERANK_TOP_K,
    RETRIEVE_CANDIDATES,
    RRF_K,
)


@timed('document_retrieval')
def _doc_candidates(
    question: str,
    prepared,
    k: int,
    trip_hints: dict | None = None,
    allowed_paths: set[str] | None = None,
    original_question: str | None = None,
) -> tuple[
    list[tuple[str, float]],
    list[tuple[str, float]],
    list[tuple[str, float]],
    list[tuple[str, float]],
    dict[str, dict],
]:
    """Dense + lexical + FTS5 + legacy hybrid over indexed document chunks."""
    from local_rag.embedder import embed_query
    from local_rag.vector_index import get_index

    meta_by_id: dict[str, dict] = {}
    dense_ranking: list[tuple[str, float]] = []
    lexical_ranking: list[tuple[str, float]] = []
    legacy_ranking: list[tuple[str, float]] = []
    fts_ranking: list[tuple[str, float]] = []
    hints = trip_hints or {}
    from local_rag.grounding import identity
    source_ids_by_path = {}
    from local_rag.question_intent import classify_question
    selected_single_file = allowed_paths is not None and len(allowed_paths) == 1 and classify_question(question).needs_content

    exact = re.fullmatch(r'''\s*(?:(?:please\s+)?(?:find|open|locate|show(?: me)?|where is)\s+(?:my\s+)?)?["']?([^"'/\\\n]+\.[A-Za-z0-9]{1,8})["']?[?!.]?\s*''', (original_question or prepared.raw or question), re.I)
    if exact:
        clauses = ['f.name = ? COLLATE NOCASE', "COALESCE(f.status,'active') != 'missing'"]
        params = [exact[1].strip()]
        if allowed_paths is not None:
            import json
            clauses.append('f.path IN (SELECT value FROM json_each(?))')
            params.append(json.dumps(sorted(allowed_paths)))
        for field in ('country', 'city'):
            if hints.get(field):
                clauses.append(f'f.{field} = ? COLLATE NOCASE')
                params.append(hints[field])
        if hints.get('year'):
            clauses.append('f.captured_at LIKE ?')
            params.append(str(hints['year']) + '%')
        with store.connect() as conn:
            exact_rows = conn.execute('SELECT f.*, c.id AS chunk_id, c.text AS chunk_text FROM files f LEFT JOIN chunks c ON c.path=f.path AND c.ordinal=0 WHERE ' + ' AND '.join(clauses), params).fetchall()
        for row in exact_rows:
            doc_id = f"doc:{row['chunk_id']}" if row['chunk_id'] is not None else 'file:' + row['path']
            meta_by_id[doc_id] = {**dict(row), 'id': doc_id, 'ordinal': 0, 'text': row['chunk_text'] or row['preview'] or row['name'],
                                  'question': row['name'], 'source_type': 'document', 'source_id': row['source_uid'] or identity(['file',row['path']]), 'source_uid':row['source_uid'],
                                  'legacy_score': 1.0, 'title_match': 1.0, 'name_overlap': 1.0, 'dense_score': 0.0}
            legacy_ranking.append((doc_id, 1.0))
        if legacy_ranking:
            return dense_ranking, lexical_ranking, legacy_ranking, fts_ranking, meta_by_id

    index = get_index(allowed_paths=allowed_paths)
    rows = index.rows
    if allowed_paths is not None:
        rows = [row for row in rows if row["path"] in allowed_paths]
    if not rows:
        return dense_ranking, lexical_ranking, legacy_ranking, fts_ranking, meta_by_id

    # Optional semantic retrieval must never gate filename, BM25 or FTS search.
    qvec = None
    dense_hits = {}
    try:
        qvec = embed_query(prepared.normalized or question).astype(np.float32)
        dense_hits = dict(index.scores(qvec))
    except Exception:
        qvec = None
    query_blob = prepared.normalized or question
    query_terms = _title_query_terms(query_blob)
    # Batch dense similarity (FAISS when installed and corpus is large enough).
    dense_scored = []
    name_scored = []
    name_cache = {}
    for row in rows:
        doc_id = f"doc:{row['id']}"
        text = row["text"] or ""
        if row['path'] not in name_cache:
            name=Path(row['path']).name
            name_cache[row['path']]=(name,title_match_score(query_blob,name,query_terms=query_terms))
        name,name_overlap=name_cache[row['path']]
        if row['path'] not in source_ids_by_path:source_ids_by_path[row['path']]=(row['source_uid'] if 'source_uid' in row.keys() else None) or identity(['file',row['path']])
        meta = {
            "id": doc_id,
            "source_type": "document",
            "path": row["path"],
            "name": name,
            "ordinal": row["ordinal"],
            "text": text,
            "question": text[:240],
            "kind": row["kind"],
            "captured_at": row["captured_at"],
            "country": row["country"],
            "city": row["city"],
            "roles": row["roles"],
            "source_id": source_ids_by_path[row['path']],
            "source_uid":source_ids_by_path[row['path']],
            "answer_en": text,
            "answer_am": text,
            "lang": prepared.language,
        }
        meta_by_id[doc_id] = meta
        if selected_single_file:
            meta['explicit_file_scope'] = True
            legacy_ranking.append((doc_id, 1.0))
        # Filename/title is a first-class signal (passport.jpg for "passport").
        meta["name_overlap"] = name_overlap
        meta["title_match"] = name_overlap
        if doc_id in dense_hits:
            cos = dense_hits[doc_id]
            # Soft metadata boosts for trip-style filters + filename overlap.
            boost = 0.0
            if hints.get("country") and (row["country"] or "").lower() == str(hints["country"]).lower():
                boost += 0.04
            if hints.get("year") and (row["captured_at"] or "").startswith(str(hints["year"])):
                boost += 0.03
            if hints.get("city") and (row["city"] or "").lower() == str(hints["city"]).lower():
                boost += 0.03
            if name_overlap >= 0.5:
                # Strong title hit should outrank weak semantic neighbors.
                boost += 0.18 + 0.22 * name_overlap
            elif name_overlap >= 0.35:
                boost += 0.10 * name_overlap
            dense_scored.append((doc_id, cos + boost))
            meta["dense_score"] = cos
        elif name_overlap >= 0.7 and row["ordinal"] == 0:
            # Title-only hit even if dense index missed this chunk id.
            dense_scored.append((doc_id, 0.55 + 0.4 * name_overlap))
            meta["dense_score"] = meta.get("dense_score") or 0.0
        if name_overlap >= 0.55 and row["ordinal"] == 0:
            name_scored.append((doc_id, name_overlap))
            meta["legacy_score"] = max(float(meta.get("legacy_score") or 0.0), 0.65 + 0.35 * name_overlap)

    # CLIP visual boost for image chunks when the query is photo-ish.
    _apply_clip_boost(question, prepared, meta_by_id, dense_scored)

    dense_scored.sort(key=lambda item: item[1], reverse=True)
    dense_ranking = dense_scored[:k]
    name_scored.sort(key=lambda item: item[1], reverse=True)

    bm25 = index.lexical_index(rows, allowed_paths)
    lex_hits = bm25.search(prepared.expanded_terms, prepared.char_ngrams, k=k)
    for doc_id, score, _meta in lex_hits:
        lexical_ranking.append((doc_id, score))
        if doc_id in meta_by_id:
            meta_by_id[doc_id]["bm25_score"] = score

    # Legacy hybrid ranker (filename + rare terms) as an extra RRF list.
    legacy_hits = store.search(
        question,
        qvec,
        k=k,
        trip_hints=hints or None,
        country=hints.get("country"),
        year=hints.get("year"),
        city=hints.get("city"),
        allowed_paths=allowed_paths,
        _snapshot_rows=rows,
    )
    path_to_ids: dict[str, list[str]] = {}
    for doc_id, meta in meta_by_id.items():
        path_to_ids.setdefault(meta["path"], []).append(doc_id)
    for hit in legacy_hits:
        for doc_id in path_to_ids.get(hit["path"], [])[:1]:
            legacy_ranking.append((doc_id, float(hit["score"])))
            meta_by_id[doc_id]["legacy_score"] = float(hit["score"])
    # Filename overlap list fills gaps when dense/legacy under-rank exact name matches.
    for doc_id, score in name_scored[:k]:
        if not any(doc_id == item[0] for item in legacy_ranking):
            legacy_ranking.append((doc_id, float(score)))

    # FTS5 keyword search over chunk text + filename.
    for hit in store.fts_search(question, k=k, allowed_paths=allowed_paths):
        for doc_id in path_to_ids.get(hit["path"], [])[:1]:
            fts_ranking.append((doc_id, float(hit["score"])))
            meta_by_id[doc_id]["fts_score"] = float(hit["score"])

    return dense_ranking, lexical_ranking, legacy_ranking, fts_ranking, meta_by_id


def _kb_candidates(prepared, k: int) -> tuple[list[tuple[str, float]], list[tuple[str, float]], dict[str, dict]]:
    rows = kb.question_rows()
    meta_by_id: dict[str, dict] = {}
    for row in rows:
        meta_by_id[row["row_id"]] = {
            "id": row["row_id"],
            "source_type": "kb",
            "entry_id": row["entry_id"],
            "question": row["question"],
            "text": row["question"],
            "lang": row["lang"],
            "intent": row["intent"],
            "category": row["category"],
            "answer_am": row["answer_am"],
            "answer_en": row["answer_en"],
            "source_id": row["source_id"],
            "safety": row["safety"],
        }

    # Dense over curated questions
    dense_ranking: list[tuple[str, float]] = []
    try:
        vectors = kb.dense_vectors()
    except Exception:
        vectors = []
    if len(vectors) and rows:
        from local_rag.embedder import embed_query

        try:
            qvec = embed_query(prepared.normalized or prepared.raw).astype(np.float32)
            sims = vectors @ qvec
            order = np.argsort(-sims)[:k]
        except Exception:
            order = []
        for idx in order:
            row = rows[int(idx)]
            score = float(sims[int(idx)])
            dense_ranking.append((row["row_id"], score))
            meta_by_id[row["row_id"]]["dense_score"] = score

    # Lexical BM25 over curated questions
    lexical_ranking: list[tuple[str, float]] = []
    for doc_id, score, _meta in kb.bm25_index().search(prepared.expanded_terms, prepared.char_ngrams, k=k):
        lexical_ranking.append((doc_id, score))
        if doc_id in meta_by_id:
            meta_by_id[doc_id]["bm25_score"] = score

    return dense_ranking, lexical_ranking, meta_by_id


def _file_dedupe_key(hit: dict) -> str:
    """Stable key so the same video isn't listed twice under slightly different paths."""
    path = (hit.get("path") or "").strip()
    if path:
        try:
            return str(Path(path).resolve()).lower()
        except Exception:
            return path.lower()
    name = (hit.get("name") or "").strip().lower()
    size = hit.get("size")
    return f"{name}::{size}" if name else str(hit.get("id") or hit.get("entry_id") or id(hit))


def _dedupe_hits(hits: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for hit in hits:
        key = _file_dedupe_key(hit)
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


def _diversify_by_file(hits: list[dict], k: int) -> list[dict]:
    """Prefer one strong chunk per file so trip queries surface mixed media."""
    primary: list[dict] = []
    seen: set[str] = set()
    rest: list[dict] = []
    for hit in hits:
        key = _file_dedupe_key(hit)
        if key and key not in seen:
            primary.append(hit)
            seen.add(key)
        else:
            rest.append(hit)
        if len(primary) >= k:
            break
    if len(primary) < k:
        primary.extend(rest[: k - len(primary)])
    return primary


def _friendly_folder(path: str) -> str:
    """Turn /home/user/Downloads/a.pdf into 'Downloads' for non-technical answers."""
    if not path:
        return ""
    parts = Path(path).parts
    # Prefer common personal folders when present.
    for label in ("Downloads", "Documents", "Desktop", "Pictures", "Videos", "School files"):
        if label in parts:
            return label
    parent = Path(path).parent.name
    return parent or "your files"


def _is_greeting(question: str) -> bool:
    q = (question or "").strip().lower()
    if not q or len(q) > 40:
        return False
    return bool(
        re.fullmatch(
            r"(hi|hello|hey|yo|sup|hiya|good\s+(morning|afternoon|evening))([!. ]*)?",
            q,
        )
    )


def _wants_library_stats(question: str) -> bool:
    q = (question or "").lower()
    patterns = (
        r"\bhow many\b.+\b(files?|pdfs?|photos?|images?|videos?|docs?|documents?)\b",
        r"\b(count|number) of\b.+\b(files?|pdfs?|photos?|images?|videos?)\b",
        r"\bhow much\b.+\b(pdf|storage|disk|space)\b",
        r"\btotal (size|storage|disk)\b",
        r"\b(stats|statistics|breakdown)\b.+\b(library|index|files?)\b",
        r"\bhow many pdf i have\b",
    )
    return any(re.search(pat, q) for pat in patterns)


def _library_stats_answer(files: list[dict] | None, question: str, language: str) -> tuple[str, list[dict]]:
    from local_rag.analytics import format_stats_answer, library_stats
    from local_rag.grounding import identity

    allowed = {f.get("path") for f in (files or []) if f.get("path")} if files is not None else None
    # Narrow by kind keywords when asked specifically.
    q = (question or "").lower()
    kind_map = {
        "pdf": "pdf",
        "photo": "image",
        "photos": "image",
        "image": "image",
        "images": "image",
        "video": "video",
        "videos": "video",
        "audio": "audio",
        "doc": "docx",
        "docs": "docx",
        "document": "docx",
        "documents": "docx",
    }
    want_kind = None
    for word, kind in kind_map.items():
        if re.search(rf"\b{re.escape(word)}\b", q):
            want_kind = kind
            break
    stats = library_stats(allowed_paths=allowed)
    if want_kind:
        count = int((stats.get("kinds") or {}).get(want_kind, 0))
        label = want_kind
        if language == "am":
            answer = f"በዚህ ክልል {count} የ{label} ፋይሎች ተመዝግበዋል።"
        else:
            answer = f"There are {count} indexed {label} file(s) in this scope."
        cov = stats.get("coverage") or {}
        if language == "am":
            answer += (
                f" አጠቃላይ ሽፋን — ቀን {cov.get('date', 0):.0%}፣ አገር {cov.get('country', 0):.0%}።"
            )
        else:
            answer += (
                f" Overall library coverage — dates {cov.get('date', 0):.0%}, "
                f"countries {cov.get('country', 0):.0%}."
            )
    else:
        answer = format_stats_answer(stats)
        if language == "am":
            answer = (
                f"በመረጃ ጎታው {stats['file_count']} ፋይሎች አሉ "
                f"(መጠን በግምት {_format_bytes(stats.get('total_size_bytes'))})።"
            )
    sources = [
        {
            "path": None,
            "name": "Indexed library",
            "text": answer,
            "source_type": "stats",
            "statistics": stats,
            "query_plan": {"kind":want_kind,"scope_digest":identity(sorted(allowed) if allowed is not None else None)},
        }
    ]
    return answer, sources


def _looks_like_general_knowledge(question: str) -> bool:
    """True for trivia / world-knowledge prompts that should not invent answers."""
    q = (question or "").strip().lower()
    if not q:
        return False
    # Explicit file cues override trivia detection (e.g. "capital of France in my notes").
    if re.search(
        r"\b(my|our)\b.+\b(file|files|folder|photo|photos|doc|docs|pdf|note|notes)\b"
        r"|\b(in|from)\b.+\b(my|our)\b.+\b(file|files|folder|library|chat|notes)\b"
        r"|\bfind\b.+\b(file|pdf|photo|document)\b"
        r"|\bcapitals\.json\b",
        q,
    ):
        return False
    patterns = (
        r"\bwhat is the capital of\b",
        r"\bwho (is|was|invented|discovered)\b",
        r"\bwhat is the (population|height|distance|speed) of\b",
        r"\bdefine\b.+\b(word|term|concept)?\b",
        r"\bmeaning of\b",
        r"\bwhen (was|did)\b.+\b(born|invented|founded|war)\b",
    )
    return any(re.search(pat, q) for pat in patterns)


def _general_knowledge_answer(language: str) -> str:
    if language == "am":
        return "አጠቃላይ የዓለም እውቀት ጥያቄዎችን አልመልስም። ስለ የእርስዎ ፋይሎች ይጠይቁ።"
    return (
        "I don't answer general world knowledge questions. "
        "Ask about your own files — for example a receipt, photo, or document name."
    )


def _wants_chat_overview(question: str) -> bool:
    """True for 'what's in this chat/folder' / list-all style questions."""
    q = (question or "").lower().strip()
    if _wants_file_metadata(q):
        return False
    patterns = (
        r"\b(what('s| is| are)|whats)\b.+\b(in (this|the) )?(folder|chat|library)\b",
        r"\b(general|overall|main)?\s*(content|contents|overview|summary)\b.+\b(files?|folder|chat)\b",
        r"\b(content|contents)\b.+\b(of|in)\b.+\b(files?|folder|chat)\b",
        r"\b(list|show|see)\b.+\b(all )?(my )?(the )?files\b",
        r"\bwhat files\b",
        r"\bfiles (do i|are|in this)\b",
        r"\bwhat('s| is) (stored|indexed|attached)\b",
        r"\bgive me (an )?overview\b",
        r"\bwhat (kind|kinds|type|types) of (files|content|contents)\b",
        # Vague “what’s this about / what’s here” → inventory, not doc body search.
        r"\bwhat('s| is) (this|it|that) (chat|folder|library|collection)?\s*(all )?about\b",
        r"\bwhat('s| is) (this|these|here)\b\??$",
        r"\bwhat('s| is) here\b",
        r"\bwhat do (i|we) have (here|in (this|the) (chat|folder))?\b",
        r"\b(describe|explain) (this|the) (chat|folder|library|collection)\b",
        r"\b(these|those) (files|photos|pictures|images)\b.+\babout\b",
        r"\babout (these|those|my) (files|photos|pictures|images)\b",
    )
    return any(re.search(pat, q) for pat in patterns)


def _chat_is_photo_heavy(files: list[dict] | None) -> bool:
    if not files:
        return False
    images = sum(1 for f in files if (f.get("kind") or "").lower() == "image")
    return images >= max(1, int(len(files) * 0.6))


def _wants_file_metadata(question: str) -> bool:
    """True when asking about dates, sizes, EXIF-ish fields, properties, tags."""
    q = (question or "").lower()
    patterns = (
        r"\bmeta ?data\b",
        r"\b(file )?properties\b",
        r"\bexif\b",
        r"\b(when|what date|which date|what year)\b.+\b(taken|modified|created|dated|from)\b",
        r"\b(taken|modified|created|dated)\b.+\b(when|date|year)\b",
        r"\bdates?\b.+\b(on|of|for)\b.+\b(photos?|files?|images?|videos?)\b",
        r"\b(how big|file sizes?|how large|disk space)\b",
        r"\b(sizes?|duration|lengths?)\b.+\b(files?|photos?|videos?|clips?)\b",
        r"\bhow long\b",
        r"\b(duration|length)\b.+\b(video|clip|file|it|this|that)?\b",
        r"\b(video|clip)\b.+\b(how long|duration|length)\b",
        r"\b(device|camera|location|gps|country|city)\b.+\b(files?|photos?|images?)\b",
        r"\b(where|which (country|city|place))\b.+\b(photos?|files?|taken)\b",
        r"\b(scene tags?|visual tags?|ocr)\b",
        r"\btell me about (the )?(file )?(metadata|properties|details)\b",
        r"\bdetails (about|on|for)\b.+\b(files?|photos?)\b",
    )
    return any(re.search(pat, q) for pat in patterns)


def _format_bytes(size: int | float | None) -> str:
    try:
        n = float(size or 0)
    except (TypeError, ValueError):
        return "unknown size"
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _scene_tags_from_preview(preview: str | None) -> str:
    text = preview or ""
    m = re.search(r"Visual scene tags(?:\s*\(inferred[^)]*\))?:\s*(.+)", text, re.I)
    if m:
        return m.group(1).strip()
    return ""


def _metadata_focus(question: str) -> str:
    q = (question or "").lower()
    if re.search(r"\b(size|sizes|how big|how large|disk)\b", q):
        return "size"
    if re.search(r"\b(dates?|when|taken|modified|created|year)\b", q):
        return "date"
    if re.search(r"\b(location|gps|country|city|where|place)\b", q):
        return "place"
    if re.search(r"\b(tag|scene|ocr|visual)\b", q):
        return "tags"
    if re.search(r"\b(duration|length|how long)\b", q):
        return "duration"
    return "all"


def _chat_metadata_answer(files: list[dict], question: str, language: str) -> tuple[str, list[dict]]:
    """Answer from structured file metadata already stored in SQLite."""
    if not files:
        msg = (
            "This chat doesn’t have any files yet, so there’s no metadata to show."
            if language != "am"
            else "ይህ ውይይት ፋይል የለውም።"
        )
        return msg, []

    focus = _metadata_focus(question)
    dates = sorted({(f.get("captured_at") or "")[:10] for f in files if f.get("captured_at")})
    time_sources = sorted({(f.get("time_source") or "unknown") for f in files})
    places = sorted(
        {
            ", ".join(p for p in (f.get("city"), f.get("country")) if p)
            for f in files
            if f.get("city") or f.get("country")
        }
    )
    places = [p for p in places if p]
    sizes = [int(f.get("size") or 0) for f in files]
    total_size = sum(sizes)
    by_kind: dict[str, int] = {}
    for f in files:
        kind = (f.get("kind") or "other").lower()
        by_kind[kind] = by_kind.get(kind, 0) + 1

    lines: list[str] = []
    if focus == "date":
        if dates:
            src = time_sources[0] if len(time_sources) == 1 else "mixed sources"
            src_label = {
                "file_modified": "file modified time",
                "exif": "photo EXIF",
                "filename": "the filename",
            }.get(src, src.replace("_", " "))
            if len(dates) == 1:
                lines.append(f"These files are dated {dates[0]} (from {src_label}).")
            else:
                lines.append(
                    f"Dates in this chat range from {dates[0]} to {dates[-1]} "
                    f"({len(dates)} distinct days, from {src_label})."
                )
        else:
            lines.append("Shelf doesn’t have dates recorded for these files yet.")
    elif focus == "size":
        biggest = max(files, key=lambda f: int(f.get("size") or 0))
        lines.append(
            f"Together these {len(files)} files are about {_format_bytes(total_size)}. "
            f"The largest is “{biggest.get('name') or 'a file'}” "
            f"({_format_bytes(biggest.get('size'))})."
        )
    elif focus == "place":
        if places:
            lines.append("Places linked to files in this chat: " + "; ".join(places[:8]) + ".")
        else:
            lines.append(
                "No country or city metadata is attached to these files "
                "(common for screenshots, downloads, or images without GPS)."
            )
    elif focus == "duration":
        timed = [f for f in files if f.get("duration")]
        if timed:
            if len(timed) == 1:
                f = timed[0]
                dur = _format_duration(f.get("duration")) or "unknown length"
                lines.append(
                    f"“{f.get('name') or 'That file'}” is about {dur}."
                )
            else:
                lines.append(f"Here’s how long {len(timed)} files are:")
                for f in timed[:6]:
                    dur = _format_duration(f.get("duration")) or "unknown"
                    lines.append(f"• {f.get('name')}: about {dur}")
        else:
            lines.append("Shelf doesn’t know the length of these files yet.")
    elif focus == "tags":
        tagged = [(f, _scene_tags_from_preview(f.get("preview"))) for f in files]
        tagged = [(f, t) for f, t in tagged if t]
        if tagged:
            lines.append("Visual scene tags Shelf found:")
            for f, tags in tagged[:8]:
                lines.append(f"• {f.get('name')}: {tags}")
        else:
            lines.append("No visual scene tags are stored for these files yet.")
    else:
        kind_bits = []
        for kind, n in sorted(by_kind.items(), key=lambda kv: (-kv[1], kv[0])):
            label = _friendly_kind(kind)
            if n != 1 and not label.endswith("s"):
                label = {
                    "photo": "photos",
                    "video": "videos",
                    "note": "notes",
                    "PDF": "PDFs",
                    "document": "documents",
                    "file": "files",
                }.get(label, label + "s")
            kind_bits.append(f"{n} {label}")
        lines.append(
            f"Here’s the metadata Shelf has for the {len(files)} files in this chat."
        )
        lines.append("Types: " + ", ".join(kind_bits) + ".")
        if dates:
            src = time_sources[0] if len(time_sources) == 1 else "mixed sources"
            src_label = {
                "file_modified": "file modified time",
                "exif": "photo EXIF",
            }.get(src, src.replace("_", " "))
            if len(dates) == 1:
                lines.append(f"Dates: {dates[0]} (from {src_label}).")
            else:
                lines.append(f"Dates: {dates[0]} → {dates[-1]} (from {src_label}).")
        lines.append(f"Total size: about {_format_bytes(total_size)}.")
        if places:
            lines.append("Places: " + "; ".join(places[:6]) + ".")
        else:
            lines.append("Places: none recorded.")
        lines.append("Sample with details:")

    # Sample rows always useful as sources / detail lines.
    sample = files[:8]
    if focus in {"all", "date", "size", "tags", "place", "duration"}:
        detail_lines = []
        for i, f in enumerate(sample, start=1):
            name = f.get("name") or "file"
            bits = [_friendly_kind(f.get("kind"))]
            if f.get("captured_at"):
                bits.append((f.get("captured_at") or "")[:10])
            if f.get("size"):
                bits.append(_format_bytes(f.get("size")))
            place = ", ".join(p for p in (f.get("city"), f.get("country")) if p)
            if place:
                bits.append(place)
            if f.get("device"):
                bits.append(f"device {f.get('device')}")
            if f.get("duration"):
                bits.append(f"duration {f.get('duration')}")
            tags = _scene_tags_from_preview(f.get("preview"))
            if tags and focus in {"all", "tags"}:
                bits.append(f"tags: {tags}")
            detail_lines.append(f"{i}. {name} — " + " · ".join(bits))
        if focus == "all":
            lines.extend(detail_lines)
        elif focus in {"date", "size"} and len(lines) < 4:
            lines.append("Examples:")
            lines.extend(detail_lines[:5])

    if len(files) > len(sample) and focus == "all":
        lines.append(f"…and {len(files) - len(sample)} more. Click a file name below to open one.")

    sources = [
        {
            **f,
            "source_type": "document",
            "text": (
                f"File: {f.get('name')}\n"
                f"Type: {f.get('kind')}\n"
                f"Time: {f.get('captured_at')} (from {f.get('time_source')})\n"
                f"Size: {_format_bytes(f.get('size'))}\n"
                f"Place: {', '.join(p for p in (f.get('city'), f.get('country')) if p) or 'unknown'}"
            ),
            "match_reasons": ["File metadata"],
        }
        for f in sample
    ]
    return "\n".join(lines), sources


def _wants_file_content(question: str) -> bool:
    """True when the user needs file *contents* inspected — not just a path list.

    Covers summarization, extraction (passport number…), language ID, visual asks,
    and generic “what does this say” questions. File-find / count / metadata stay False.
    """
    q = (question or "").lower()
    if _wants_chat_overview(q) or _wants_file_metadata(q):
        return False
    from local_rag.question_intent import classify_question

    plan = classify_question(question)
    if plan.needs_content:
        return True
    patterns = (
        r"\bwhat\s+(is|are|was|were)\b.+\b(on|about|for)\b",
        r"\bwhat\s+(does|did)\b.+\b(say|talk about|cover|discuss)\b",
        r"\b(about|regarding|concerning)\b.+\b(statement|sop|essay|letter|cv|resume|transcript|document|file)\b",
        r"\b(summarize|summary|summarise)\b",
        r"\b(topic|theme|focus|purpose)\b.+\b(of|in)\b",
        r"\b(content|contents)\b.+\b(of|in)\b",
        r"\btell me (what|about)\b",
        # Named-doc “what’s this about” stays content; bare “what’s this about” is overview.
        r"\bwhat('s| is) (it|this|that) about\b.+\b(file|pdf|doc|essay|sop|letter|cv|resume)\b",
        r"\bwhat('s| is) .{0,40}\b(file|pdf|document|essay|sop|letter|cv|resume)\b.{0,20}\babout\b",
        r"\bon what\b",
        r"\babout what\b",
    )
    return any(re.search(pat, q) for pat in patterns)


def _chat_overview_answer(files: list[dict], language: str) -> tuple[str, list[dict]]:
    """Summarize the files attached to this chat (no semantic match required)."""
    if not files:
        msg = (
            "This chat doesn’t have any files yet. "
            "Open Add, attach a file or folder to this chat, then ask again."
            if language != "am"
            else "ይህ ውይይት እስካሁን ፋይል የለውም። Add ን በመክፈት ፋይል ወይም አቃፊ ያክሉ።"
        )
        return msg, []

    by_kind: dict[str, list[dict]] = {}
    for row in files:
        kind = (row.get("kind") or "other").lower()
        by_kind.setdefault(kind, []).append(row)

    order = ["pdf", "docx", "text", "pptx", "xlsx", "image", "video", "audio", "other"]
    labels = {
        "image": ("photo", "photos"),
        "video": ("video", "videos"),
        "audio": ("audio file", "audio files"),
        "pdf": ("PDF", "PDFs"),
        "docx": ("document", "documents"),
        "pptx": ("presentation", "presentations"),
        "xlsx": ("spreadsheet", "spreadsheets"),
        "text": ("note", "notes"),
        "other": ("other file", "other files"),
    }
    kind_bits = []
    for kind in order:
        rows = by_kind.get(kind) or []
        if not rows:
            continue
        one, many = labels.get(kind, ("file", "files"))
        label = one if len(rows) == 1 else many
        kind_bits.append(f"{len(rows)} {label}")

    total = len(files)
    dates = sorted({(f.get("captured_at") or "")[:10] for f in files if f.get("captured_at")})
    places = sorted(
        {
            ", ".join(p for p in (f.get("city"), f.get("country")) if p)
            for f in files
            if f.get("city") or f.get("country")
        }
    )
    tag_counts: dict[str, int] = {}
    for f in files:
        tags = _scene_tags_from_preview(f.get("preview"))
        if not tags:
            continue
        for raw in re.split(r"[,;|/]+", tags):
            # Strip "people (36%)" → "people" so themes don't duplicate with %.
            tag = re.sub(r"\s*\(\d{1,3}%?\)\s*$", "", raw.strip().lower()).strip()
            tag = re.sub(r"\s+", " ", tag)
            if len(tag) < 3:
                continue
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    top_tags = [t for t, _ in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]

    # Filename cues often beat noisy CLIP tags for "what is this folder about?".
    name_blob = " ".join((f.get("name") or "") for f in files).lower()
    focus_hints: list[str] = []
    if re.search(r"grayscale|contrast|bit[_\s-]?plane|image[_\s-]?process", name_blob):
        focus_hints.append("image-processing demos (filters / grayscale / contrast)")
    if re.search(r"\bmessi\b", name_blob):
        focus_hints.append("Messi photo experiments")
    if any((f.get("name") or "").lower().endswith(".py") for f in files):
        focus_hints.append("Python scripts")
    if by_kind.get("video"):
        focus_hints.append("a short demo video")

    if language == "am":
        lines = [f"በዚህ ውይይት {total} ፋይሎች አሉ ({', '.join(kind_bits)})."]
    else:
        lines = [
            f"This chat has {total} file{'s' if total != 1 else ''}: "
            + ", ".join(kind_bits)
            + "."
        ]
        about_bits = []
        if focus_hints:
            about_bits.append("focused on " + "; ".join(focus_hints[:3]))
        if places:
            about_bits.append("places like " + "; ".join(places[:4]))
        if dates:
            if len(dates) == 1:
                about_bits.append(f"dated around {dates[0]}")
            else:
                about_bits.append(f"spanning {dates[0]} → {dates[-1]}")
        if top_tags and not focus_hints:
            about_bits.append("visual themes: " + ", ".join(top_tags))
        elif top_tags and focus_hints:
            about_bits.append("also tagged: " + ", ".join(top_tags[:3]))
        if about_bits:
            lines.append("Roughly, it’s " + "; ".join(about_bits) + ".")
        lines.append("Here’s a sample of what’s here:")

    # Prefer a diverse sample across kinds; skip duplicate display names.
    sample: list[dict] = []
    seen_names: set[str] = set()
    for kind in order:
        for row in by_kind.get(kind, []):
            name = (row.get("name") or "").lower()
            if name and name in seen_names:
                continue
            if name:
                seen_names.add(name)
            sample.append(row)
            if len([s for s in sample if (s.get("kind") or "").lower() == kind]) >= 3:
                break
        if len(sample) >= 8:
            break
    if len(sample) < 5:
        for row in files:
            name = (row.get("name") or "").lower()
            if name and name in seen_names:
                continue
            if name:
                seen_names.add(name)
            sample.append(row)
            if len(sample) >= 8:
                break

    for i, row in enumerate(sample[:8], start=1):
        hit = {
            **row,
            "source_type": "document",
            "text": row.get("preview") or f"File: {row.get('name')}",
        }
        lines.append(f"{i}. {_describe_hit(hit, sentence=True)}")

    if total > len(sample):
        lines.append(
            f"…and {total - len(sample)} more. Open Library to browse everything, "
            "or click a file name below."
            if language != "am"
            else f"…እና ሌሎች {total - len(sample)}።"
        )
    else:
        lines.append("Click a file name below to open one.")

    sources = [
        {
            **row,
            "source_type": "document",
            "text": row.get("preview") or f"File: {row.get('name')}",
            "match_reasons": ["Chat overview"],
        }
        for row in sample[:8]
    ]
    return "\n".join(lines), sources


def _is_metadata_card(text: str) -> bool:
    t = (text or "").strip()
    return t.startswith("File:") or t.startswith("Interpreted metadata")


def _body_text(hit: dict) -> str:
    """Readable body from a hit — includes OCR / scene tags on photos."""
    text = (hit.get("text") or hit.get("answer_en") or hit.get("preview") or "").strip()
    if not text or _is_metadata_card(text):
        return ""
    return text


def _has_usable_body(hit: dict) -> bool:
    text = _body_text(hit)
    if not text:
        return False
    kind = (hit.get("kind") or "").lower()
    if kind in {"video", "audio"}:
        return False
    # Photos count when OCR or scene tags left real words.
    words = re.findall(r"[A-Za-z\u1200-\u137F]{3,}", text)
    if kind == "image":
        return len(words) >= 4 or bool(_scene_tags_from_preview(text))
    return len(text) >= 40 or len(words) >= 8


def _pick_content_hits(question: str, hits: list[dict]) -> list[dict]:
    """Prefer chunks with real body/OCR text for content questions."""
    q_terms = {
        t
        for t in re.findall(r"[a-z0-9]{3,}", (question or "").lower())
        if t not in {"the", "and", "for", "what", "about", "my", "on", "is", "are", "does", "did"}
    }
    docs = []
    for idx, hit in enumerate(hits):
        kind = (hit.get("kind") or "").lower()
        if kind in {"video", "audio"}:
            continue
        if not _has_usable_body(hit):
            continue
        text = _body_text(hit)
        name = (hit.get("name") or Path(hit.get("path") or "").name).lower()
        name_l = name.replace("_", " ").replace("-", " ")
        name_score = sum(1 for t in q_terms if t in name_l)
        # Boost common SOP / essay markers in the filename.
        for marker in ("statement", "purpose", "sop", "essay", "recommendation", "transcript", "cv", "resume"):
            if marker in name_l and marker in q_terms:
                name_score += 2
        # Prefer docs with longer prose over thin OCR scraps when tied.
        length_bonus = min(3, len(text) // 400)
        if kind == "image":
            name_score -= 0  # keep photos eligible; docs still win on length
        ordinal = hit.get("ordinal")
        try:
            ordinal_key = int(ordinal) if ordinal is not None else idx
        except (TypeError, ValueError):
            ordinal_key = idx
        docs.append((name_score + length_bonus, -ordinal_key, hit))
    docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not docs:
        return [h for h in hits if _has_usable_body(h)][:3] or [
            h for h in hits if not _is_metadata_card(h.get("text") or "")
        ][:3] or hits[:1]
    # Keep chunks from the best-matching file first, in reading order.
    best_path = docs[0][2].get("path")
    same = [h for _, _, h in docs if h.get("path") == best_path]
    same.sort(key=lambda h: int(h["ordinal"]) if h.get("ordinal") is not None else 0)
    other = [h for _, _, h in docs if h.get("path") != best_path]
    return (same + other)[:5]


def _clean_excerpt(text: str) -> str:
    """Turn raw chunk text into readable prose."""
    cleaned = text or ""
    cleaned = re.sub(r"[#*_`]+", " ", cleaned)
    # Drop CLIP / OCR housekeeping lines from the prose summary.
    cleaned = re.sub(r"(?im)^Visual scene tags:\s*.+$", " ", cleaned)
    cleaned = re.sub(r"(?im)^(File:|Interpreted metadata).+$", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Drop leftover markdown section labels like "Overview :"
    cleaned = re.sub(r"^(Overview|Summary|Introduction)\s*[:.\-]\s*", "", cleaned, flags=re.I)
    return cleaned.strip()


def _extractive_about_summary(body: str, *, max_sentences: int = 4, max_chars: int = 680) -> str:
    """Pick informative sentences (no LLM) for 'what's this about?'."""
    compact = _clean_excerpt(body)
    if not compact:
        return ""
    # Also split on newlines common in OCR dumps.
    rough = re.split(r"(?<=[.!?])\s+|\n+", compact)
    sentences = []
    seen = set()
    stop = {
        "the", "and", "for", "with", "from", "this", "that", "have", "will",
        "your", "file", "page", "http", "https", "www",
    }
    for raw in rough:
        s = re.sub(r"\s+", " ", (raw or "").strip(" -\u2022\t"))
        if len(s) < 28:
            continue
        key = s.lower()[:80]
        if key in seen:
            continue
        # Skip pure UI / form noise.
        if re.fullmatch(r"[\d\W]+", s):
            continue
        words = re.findall(r"[A-Za-z\u1200-\u137F]{3,}", s)
        if len(words) < 4:
            continue
        content_words = [w for w in words if w.lower() not in stop]
        score = len(content_words) + min(8, len(s) // 40)
        # Prefer early document sentences slightly.
        score += max(0, 4 - len(sentences))
        sentences.append((score, s))
        seen.add(key)
    if not sentences:
        snippet = compact[:max_chars].rsplit(" ", 1)[0].strip() if len(compact) > max_chars else compact
        if snippet and snippet[-1] not in ".!?":
            snippet += "."
        return snippet
    sentences.sort(key=lambda item: item[0], reverse=True)
    # Restore roughly original order among the top picks.
    top = sentences[:max_sentences]
    top.sort(key=lambda item: compact.find(item[1]) if item[1] in compact else 10**9)
    snippet = " ".join(s for _, s in top).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "."
    if snippet and snippet[-1] not in ".!?":
        snippet += "."
    return snippet


def _friendly_kind(kind: str | None) -> str:
    return {
        "image": "photo",
        "video": "video",
        "audio": "audio file",
        "pdf": "PDF",
        "docx": "document",
        "pptx": "presentation",
        "xlsx": "spreadsheet",
        "text": "note",
        "other": "file",
    }.get((kind or "").lower(), "file")


def _sentence_case(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def _describe_hit(hit: dict, *, sentence: bool = False) -> str:
    """One natural phrase or sentence about a file hit."""
    name = hit.get("name") or Path(hit.get("path") or "").name or "an untitled file"
    kind = _friendly_kind(hit.get("kind"))
    folder = _friendly_folder(hit.get("path") or "")
    place = ", ".join(p for p in (hit.get("city"), hit.get("country")) if p)
    when = (hit.get("captured_at") or "")[:10]
    article = "an" if kind[:1].lower() in "aeiou" else "a"
    parts = [f"{article} {kind} called “{name}”"]
    if folder:
        parts.append(f"in your {folder} folder")
    if place:
        parts.append(f"linked with {place}")
    if when:
        parts.append(f"dated {when}")
    phrase = " ".join(parts)
    if sentence:
        return _sentence_case(phrase) + "."
    return phrase


def _content_file_answer(question: str, hits: list[dict], language: str) -> str:
    """Extractive 'what's this about?' from document / OCR text (no LLM)."""
    picked = _pick_content_hits(question, hits)
    if not picked:
        return _template_file_answer(question, hits, language)
    best = picked[0]
    name = best.get("name") or Path(best.get("path") or "").name or "that file"
    path = best.get("path")
    body_parts = []
    for hit in picked:
        if path and hit.get("path") != path:
            continue
        text = _body_text(hit)
        if text:
            body_parts.append(text)
    body = "\n".join(body_parts).strip()
    if not body:
        body = _body_text(best)
    if not body:
        return _template_file_answer(question, hits, language)

    snippet = _extractive_about_summary(body)
    tags = _scene_tags_from_preview(body) or _scene_tags_from_preview(best.get("preview"))
    place = ", ".join(p for p in (best.get("city"), best.get("country")) if p)
    when = (best.get("captured_at") or "")[:10]

    if not snippet and not tags:
        return _template_file_answer(question, hits, language)

    folder = _friendly_folder(best.get("path") or "")
    kind = _friendly_kind(best.get("kind"))
    if language == "am":
        where = f" በ{folder}" if folder else ""
        bits = snippet or tags
        return f"ከ“{name}”{where} የሚከተለውን አገኘሁ። {bits}"

    lead = f"Your {kind} “{name}”"
    if folder:
        lead += f" in {folder}"
    extras = []
    if place:
        extras.append(place)
    if when:
        extras.append(when)
    if extras:
        lead += f" ({'; '.join(extras)})"
    lead += " is mainly about this:"

    lines = [lead, "", snippet] if snippet else [lead]
    if tags:
        lines.append("")
        lines.append(f"Visual cues: {tags}.")
    lines.append("")
    lines.append("Click a file name below to open it and read the rest.")
    return "\n".join(lines).strip()


def _format_duration(seconds: float | int | None) -> str:
    try:
        sec = float(seconds)
    except (TypeError, ValueError):
        return ""
    if sec <= 0:
        return ""
    # Whole seconds for short clips; keep it conversational.
    if sec < 60:
        n = int(round(sec))
        return f"{n} second{'s' if n != 1 else ''}"
    mins = int(sec // 60)
    rem = int(round(sec - mins * 60))
    if mins < 60:
        if rem <= 0:
            return f"{mins} minute{'s' if mins != 1 else ''}"
        return f"{mins} minute{'s' if mins != 1 else ''} {rem} second{'s' if rem != 1 else ''}"
    hours = mins // 60
    mins = mins % 60
    if mins <= 0:
        return f"{hours} hour{'s' if hours != 1 else ''}"
    return f"{hours} hour{'s' if hours != 1 else ''} {mins} minute{'s' if mins != 1 else ''}"


def _friendly_date(value: str | None) -> str:
    raw = (value or "")[:10]
    if not raw or len(raw) < 8:
        return ""
    try:
        from datetime import date

        d = date.fromisoformat(raw)
        return f"{d.strftime('%b')} {d.day}, {d.year}"
    except Exception:
        return raw


def _focused_file_answer(files: list[dict], question: str, language: str) -> tuple[str, list[dict]]:
    """Plain-language answer about the remembered file(s). No tech dump."""
    files = _dedupe_hits(files)
    if not files:
        return "", []
    q = (question or "").lower()
    want_duration = bool(re.search(r"\b(how long|duration|length)\b", q))
    want_content = bool(re.search(r"\b(content|about|what (is|does)|summarize|summary|kind)\b", q))
    sources = [
        {
            **f,
            "source_type": "document",
            "text": f.get("preview") or f"File: {f.get('name')}",
            "score": 1.0,
        }
        for f in files[:5]
    ]
    lines: list[str] = []
    for f in files[:3]:
        name = f.get("name") or Path(f.get("path") or "").name or "that file"
        kind = (f.get("kind") or "").lower()
        friendly = _friendly_kind(kind)
        dur = _format_duration(f.get("duration"))
        size = _format_bytes(f.get("size")) if f.get("size") else ""
        when = _friendly_date(f.get("captured_at"))
        folder = _friendly_folder(f.get("path") or "")

        if kind in {"video", "audio"}:
            # One clear sentence users can read out loud.
            if dur:
                lead = f"“{name}” is a short {friendly} — about {dur}."
            elif want_duration:
                lead = f"“{name}” is a {friendly}, but Shelf doesn’t know how long it is yet."
            else:
                lead = f"“{name}” is a {friendly}."
            extras = []
            if size:
                extras.append(size)
            if when:
                extras.append(f"from {when}")
            if folder:
                extras.append(f"in your {folder} folder")
            if extras:
                lead = lead.rstrip(".") + " (" + ", ".join(extras) + ")."
            lines.append(lead)
            if want_content:
                lines.append(
                    "Shelf can tell you the length and file details, but it can’t describe "
                    "what’s happening on screen yet — open the file to watch it."
                )
        else:
            bits = [f"“{name}” is a {friendly}"]
            if size:
                bits.append(size)
            if when:
                bits.append(f"from {when}")
            if folder:
                bits.append(f"in your {folder} folder")
            lines.append(_sentence_case(", ".join(bits)) + ".")
            if want_content and kind not in {"image"}:
                preview = (f.get("preview") or "").strip()
                summary = _extractive_about_summary(preview, max_sentences=3, max_chars=420) if preview else ""
                # Skip OCR gibberish (few real words).
                words = re.findall(r"[A-Za-z]{3,}", summary or "")
                if summary and len(words) >= 8:
                    lines.append(summary)
                elif kind in {"pdf", "docx", "text"}:
                    lines.append("Open it below to read what’s inside.")
            elif want_content and kind == "image":
                lines.append("Open the photo below to view it.")
    if language == "am" and not lines:
        return "ስለዚያ ፋይል ተጨማሪ ዝርዝር አልተገኘም።", sources
    return "\n".join(lines).strip(), sources


def _template_file_answer(question: str, hits: list[dict], language: str) -> str:
    if not hits:
        return (
            "I couldn’t find a matching file for that. "
            "Try different words, or add more files to this chat."
            if language != "am"
            else "ተመሳሳይ ፋይል አላገኘሁም። ሌላ ቃል ይሞክሩ ወይም ለዚህ ውይይት ተጨማሪ ፋይሎች ያክሉ።"
        )
    shown = _dedupe_hits(hits)[:5]
    n = len(shown)
    if language == "am":
        lines = [f"እነዚህን {n} ፋይሎች አገኘሁ።"]
        for i, hit in enumerate(shown, start=1):
            lines.append(f"{i}. {_describe_hit(hit)}.")
        return "\n".join(lines)

    if n == 1:
        return (
            f"Here’s the best match I found: {_describe_hit(shown[0])}. "
            "You can open it below."
        )

    lines = [f"I found {n} files that match what you asked for."]
    for i, hit in enumerate(shown, start=1):
        lines.append(f"{i}. {_describe_hit(hit, sentence=True)}")
    lines.append("Open any result below to view the original file.")
    return "\n".join(lines)


@timed('retrieval')
def retrieve_verified(
    question: str,
    *,
    session_id: str | None = None,
    chat_id: str | None = None,
    k: int = 5,
    prefer_kb: bool = True,
    kind: str | None = None,
    country: str | None = None,
    year: str | None = None,
    city: str | None = None,
    allowed_paths: set[str] | None = None,
) -> dict:
    # chat_id is the durable conversation key; session_id kept for compat.
    sid = chat_id or session_id
    if allowed_paths is None and chat_id:
        allowed_paths = set(store.list_chat_paths(chat_id))
    session = conversation.get_or_create(sid)
    prefer_files = bool(allowed_paths) or bool(chat_id)
    resolved = conversation.resolve_followup(question, session, prefer_files=prefer_files)
    # Drop sticky KB health intents when this chat has files.
    if prefer_files and resolved.get("intent") in conversation.KB_STICKY_BLOCKLIST:
        resolved = {**resolved, "intent": None}
    prepared = prepare_query(
        resolved["resolved_question"],
        intent_hints=[resolved["intent"]] if resolved.get("intent") else None,
    )

    # Trivia with no file cue: abstain before coincidental filename hits (e.g. capitals.json).
    if _looks_like_general_knowledge(resolved.get("resolved_question") or question):
        gk_msg = _general_knowledge_answer(prepared.language)
        conversation.remember(
            session,
            intent="general_knowledge",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=gk_msg,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": gk_msg,
            "sources": [],
            "abstained": True,
            "confidence": 0.0,
            "language": prepared.language,
            "intent": "general_knowledge",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "general_knowledge": True},
        }

    if allowed_paths is not None and len(allowed_paths) == 0:
        empty_msg = (
            "This chat doesn’t have any files yet. "
            "Open Add, attach a file or folder to this chat, then ask again."
        )
        conversation.remember(
            session,
            intent="file_lookup",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=empty_msg,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": empty_msg,
            "sources": [],
            "abstained": True,
            "confidence": 0.0,
            "language": prepared.language,
            "intent": "file_lookup",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "empty_chat": True},
        }

    # Short greetings shouldn't run a failed semantic search.
    if _is_greeting(question):
        n = len(allowed_paths) if allowed_paths is not None else 0
        if allowed_paths is None:
            try:
                with store.connect() as conn:
                    n = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            except Exception:
                n = 0
        if n:
            greet = (
                f"Hi — this chat has {n} file{'s' if n != 1 else ''}. "
                "Ask what’s in the folder, name a file, or open Library to browse."
                if prepared.language != "am"
                else f"ሰላም — በዚህ ውይይት {n} ፋይሎች አሉ። ስለ ፋይሎቹ ይጠይቁ ወይም Library ይክፈቱ።"
            )
        else:
            greet = (
                "Hi — add a file or folder in Add, then ask me about it."
                if prepared.language != "am"
                else "ሰላም — በ Add ፋይል ወይም አቃፊ ያክሉ፣ ከዚያ ይጠይቁኝ።"
            )
        conversation.remember(
            session,
            intent="greeting",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=greet,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": greet,
            "sources": [],
            "abstained": False,
            "confidence": 1.0,
            "language": prepared.language,
            "intent": "greeting",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "greeting": True},
        }

    scoped_files = None
    if chat_id or allowed_paths is not None:
        scoped_files = store.list_files(chat_id=chat_id) if chat_id else store.list_files()
        if allowed_paths is not None:
            scoped_files = [f for f in scoped_files if f.get("path") in allowed_paths]

    # Explicit mutations must reach the confirmed action router, not a content follow-up.
    from local_rag.file_actions import looks_like_rename_instruction
    explicit_file_instruction=looks_like_rename_instruction(question)
    # Follow-up about the last mentioned file(s) — keep context across turns.
    focus_paths = list(resolved.get("focus_paths") or session.focus_paths or [])
    if not explicit_file_instruction and resolved.get("used_context") and focus_paths and scoped_files is not None:
        focus_set = {p.lower() for p in focus_paths}
        focus_files = [
            f
            for f in scoped_files
            if (f.get("path") or "").lower() in focus_set
            or (f.get("name") or "") in set(session.focus_names)
        ]
        focus_files = _dedupe_hits(focus_files)
        if focus_files:
            focus_answer, focus_sources = _focused_file_answer(
                focus_files, resolved["resolved_question"] or question, prepared.language
            )
            if focus_answer:
                conversation.remember(
                    session,
                    intent=resolved.get("intent") or "file_followup",
                    category=None,
                    entry_id=None,
                    language=prepared.language,
                    question=question,
                    answer_preview=focus_answer,
                    sources=focus_sources,
                )
                return {
                    "question": question,
                    "resolved_question": resolved["resolved_question"],
                    "answer": focus_answer,
                    "sources": focus_sources,
                    "abstained": False,
                    "confidence": 0.93,
                    "language": prepared.language,
                    "intent": resolved.get("intent") or "file_followup",
                    "session_id": session.session_id,
                    "chat_id": chat_id or session.session_id,
                    "llm_used": False,
                    "stages": {
                        "conversation": resolved,
                        "file_followup": True,
                        "focus_paths": focus_paths,
                    },
                }

    # Metadata / properties / dates / sizes from structured index fields.
    if _wants_file_metadata(resolved["resolved_question"] or question):
        files = scoped_files if scoped_files is not None else store.list_files()
        # If we already have a focused file, answer about that — not the whole chat.
        if focus_paths:
            focus_set = {p.lower() for p in focus_paths}
            focused = [
                f
                for f in files
                if (f.get("path") or "").lower() in focus_set
                or (f.get("name") or "") in set(session.focus_names)
            ]
            if focused:
                files = _dedupe_hits(focused)
        meta_answer, meta_sources = _chat_metadata_answer(
            files, resolved["resolved_question"] or question, prepared.language
        )
        conversation.remember(
            session,
            intent="file_metadata",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=meta_answer,
            sources=meta_sources,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": meta_answer,
            "sources": meta_sources,
            "abstained": not bool(meta_sources),
            "confidence": 0.92 if meta_sources else 0.0,
            "language": prepared.language,
            "intent": "file_metadata",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "file_metadata": True},
        }

    # Exact counts / size breakdowns via SQL stats (not semantic top-k).
    if _wants_library_stats(resolved["resolved_question"] or question) and not resolved.get(
        "used_context"
    ):
        scoped = scoped_files if scoped_files is not None else store.list_files()
        stats_answer, stats_sources = _library_stats_answer(
            scoped, resolved["resolved_question"] or question, prepared.language
        )
        conversation.remember(
            session,
            intent="library_stats",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=stats_answer,
            sources=stats_sources,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": stats_answer,
            "sources": stats_sources,
            "abstained": False,
            "confidence": 0.95,
            "language": prepared.language,
            "intent": "library_stats",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "library_stats": True},
            "claims":[{"kind":"calculated","method":"registry_aggregate","text":stats_answer,
                       "statistics":source['statistics'],"query_plan":source['query_plan'],"evidence_ids":[]}
                      for source in stats_sources],
            "grounding":{"valid":True,"mode":"registry_aggregate","inferred":False},
        }

    # "What's in this folder / general contents" → inventory of chat files.
    # Don't steal follow-ups that already resolved to a focused file.
    if _wants_chat_overview(resolved["resolved_question"] or question) and not resolved.get(
        "used_context"
    ):
        scoped = scoped_files if scoped_files is not None else store.list_files()
        overview, overview_sources = _chat_overview_answer(scoped, prepared.language)
        conversation.remember(
            session,
            intent="chat_overview",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=overview,
            sources=overview_sources,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": overview,
            "sources": overview_sources,
            "abstained": not bool(overview_sources),
            "confidence": 0.9 if overview_sources else 0.0,
            "language": prepared.language,
            "intent": "chat_overview",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {"conversation": resolved, "chat_overview": True},
        }

    kind_filter = kind if kind and kind != "any" else None
    # Infer media type from wording when the UI filter is still "All types".
    if not kind_filter:
        norm = (resolved.get("resolved_question") or question or "").lower()
        if re.search(r"\b(videos?|clips?|footage|mp4|mov|mkv)\b", norm):
            kind_filter = "video"
        elif re.search(r"\b(photos?|pictures?|images?|jpegs?|pngs?)\b", norm):
            kind_filter = "image"
    trip_hints = parse_trip_query(resolved["resolved_question"])
    if country:
        trip_hints["country"] = country
    if year:
        trip_hints["year"] = str(year)
    if city:
        trip_hints["city"] = city

    from local_rag.router import route as route_query

    action_question=question if explicit_file_instruction else resolved['resolved_question']
    if explicit_file_instruction and len(focus_paths)==1:
        action_question=re.sub(r'^(\s*(?:(?:please|can you|could you)\s+)?(?:rename|move|copy)\s+)(?:it|this file|that file)\b',lambda match:match[1]+'"'+focus_paths[0]+'"',action_question,count=1,flags=re.I)
    routed = route_query(
        action_question,
        previous_intent=session.previous_intent or resolved.get("previous_intent"),
    )
    stages = {
        "preprocess": {
            "language": prepared.language,
            "normalized": prepared.normalized,
            "tokens": prepared.tokens,
            "expanded_terms": prepared.expanded_terms,
            "kind_filter": kind_filter,
            "trip_hints": trip_hints,
        },
        "conversation": resolved,
        "router": {
            "intent": routed.intent,
            "filters": routed.filters,
            "use_retrieval": routed.use_retrieval,
            "use_llm": routed.use_llm,
            "needs_access": routed.needs_access,
            "access_kind": routed.access_kind,
        },
    }

    if not routed.use_retrieval:
        if routed.intent == "file_rename":
            from local_rag.file_actions import handle_rename_query

            action = handle_rename_query(action_question, session_id=session.session_id)
            conversation.remember(
                session,
                intent="file_rename",
                category="file_action",
                entry_id=None,
                language=prepared.language,
                question=question,
                answer_preview=action.get("answer") or "",
            )
            return {
                "question": question,
                "resolved_question": resolved["resolved_question"],
                "answer": action.get("answer") or "",
                "sources": action.get("sources") or [],
                "abstained": bool(action.get("abstained")),
                "confidence": 1.0 if action.get("needs_confirm") or action.get("rename_result") else 0.0,
                "language": prepared.language,
                "intent": action.get("intent") or "file_rename",
                "needs_access": bool(action.get("needs_access")),
                "access_kind": action.get("access_kind"),
                "needs_confirm": bool(action.get("needs_confirm")),
                "rename_plan": action.get("rename_plan") or [],
                "rename_result": action.get("rename_result"),
                "session_id": session.session_id,
                "llm_used": False,
                "stages": stages,
            }
        conversation.remember(
            session,
            intent=routed.intent,
            category="file_action" if routed.needs_access else None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=routed.message or "",
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": routed.message or "I can’t do that yet — I only search files you’ve added.",
            "sources": [],
            "abstained": True,
            "confidence": 0.0,
            "language": prepared.language,
            "intent": routed.intent,
            "needs_access": bool(routed.needs_access),
            "access_kind": routed.access_kind,
            "session_id": session.session_id,
            "llm_used": False,
            "stages": stages,
        }

    # Router filters fill gaps when API did not pass explicit filters.
    if not country and routed.filters.get("country"):
        trip_hints["country"] = routed.filters["country"]
    if not year and routed.filters.get("year"):
        trip_hints["year"] = str(routed.filters["year"])
    if not city and routed.filters.get("city"):
        trip_hints["city"] = routed.filters["city"]

    if allowed_paths is not None:
        has_indexed_files = len(allowed_paths) > 0
    else:
        has_indexed_files = False
        try:
            with store.connect() as conn:
                has_indexed_files = conn.execute("SELECT 1 FROM files LIMIT 1").fetchone() is not None
        except Exception:
            has_indexed_files = False

    if has_indexed_files and not confidence.detect_emergency(question):
        prefer_kb = False
    kb_dense, kb_lex, kb_meta = _kb_candidates(prepared, RETRIEVE_CANDIDATES) if prefer_kb else ([], [], {})
    doc_dense, doc_lex, doc_legacy, doc_fts, doc_meta = _doc_candidates(
        resolved["resolved_question"],
        prepared,
        RETRIEVE_CANDIDATES,
        trip_hints=trip_hints,
        allowed_paths=allowed_paths,
        original_question=question,
    )
    if kind_filter:
        # Restrict document pool to the requested media type (e.g. image).
        keep_ids = {doc_id for doc_id, meta in doc_meta.items() if meta.get("kind") == kind_filter}
        doc_dense = [item for item in doc_dense if item[0] in keep_ids]
        doc_lex = [item for item in doc_lex if item[0] in keep_ids]
        doc_legacy = [item for item in doc_legacy if item[0] in keep_ids]
        doc_fts = [item for item in doc_fts if item[0] in keep_ids]
        doc_meta = {doc_id: meta for doc_id, meta in doc_meta.items() if doc_id in keep_ids}
        # Media filters are about the user's files, not the curated KB.
        prefer_kb = False
        kb_dense, kb_lex, kb_meta = [], [], {}

    meta_by_id = {}
    meta_by_id.update(doc_meta)
    meta_by_id.update(kb_meta)  # KB wins on id collision (none expected)


    fileish = (
        routed.intent in {"file_lookup", "trip_search", "metadata_filter", "semantic_search"}
        or bool(kind_filter)
        or bool(trip_hints.get("trip") or trip_hints.get("country") or trip_hints.get("year"))
        or any(
            term in prepared.normalized
            for term in (
                "file", "document", "pdf", "photo", "photos", "picture", "pictures",
                "image", "images", "png", "jpg", "jpeg", "screenshot",
                "video", "invoice", "receipt", "indexed", "wrote", "write",
                "my notes", "folder", "tour", "trip", "travel", "vacation", "hotel",
                "booking", "essay", "cv", "resume", "statement",
                "purpose", "sop", "letter", "shelf", "desktop",
                "ፋይል", "ሰነድ", "ፎቶ", "ምስል",
            )
        )
    )
    # Personal-file product: once anything is indexed, prefer the user's files
    # over the curated KB unless this is clearly an emergency protocol hit.
    if has_indexed_files and not confidence.detect_emergency(question):
        fileish = True
        prefer_kb = False

    rankings = []
    if fileish:
        # File questions: exact/legacy + FTS keyword + dense + BM25; KB weak tie-break.
        if doc_legacy:
            rankings.append(doc_legacy)
        if doc_fts:
            rankings.append(doc_fts)
        if doc_dense:
            rankings.append(doc_dense)
        if doc_lex:
            rankings.append(doc_lex)
        if prefer_kb and kb_dense:
            rankings.append(kb_dense[:10])
        if prefer_kb and kb_lex:
            rankings.append(kb_lex[:10])
    else:
        if prefer_kb and kb_dense:
            rankings.append(kb_dense)
        if prefer_kb and kb_lex:
            rankings.append(kb_lex)
        if doc_dense:
            rankings.append(doc_dense)
        if doc_lex:
            rankings.append(doc_lex)
        if doc_fts:
            rankings.append(doc_fts)

    fused = reciprocal_rank_fusion(rankings, k=RRF_K) if rankings else []
    candidates = attach_meta(fused, meta_by_id, limit=RETRIEVE_CANDIDATES)

    # Intent soft filter: lift matching KB rows — skip when this is a file chat.
    if resolved.get("intent") and prefer_kb and not fileish:
        for cand in candidates:
            if cand.get("intent") == resolved["intent"]:
                cand["rrf_score"] = float(cand.get("rrf_score") or 0) + 0.02
        candidates.sort(key=lambda c: c.get("rrf_score") or 0, reverse=True)

    reranked = rerank(
        resolved["resolved_question"],
        candidates,
        text_key="question",
        top_k=max(RERANK_TOP_K, k),
    )

    # Share the best dense/legacy signal across chunks of the same file so a
    # strong filename hit is not lost when a different ordinal wins dense RRF.
    by_path: dict[str, list[dict]] = {}
    for cand in reranked:
        path = cand.get("path")
        if path:
            by_path.setdefault(path, []).append(cand)
    for group in by_path.values():
        max_legacy = max((float(c.get("legacy_score") or 0.0) for c in group), default=0.0)
        max_dense = max((float(c.get("dense_score") or 0.0) for c in group), default=0.0)
        for cand in group:
            if max_legacy:
                cand["legacy_score"] = max(float(cand.get("legacy_score") or 0.0), max_legacy)
            if max_dense:
                cand["dense_score"] = max(float(cand.get("dense_score") or 0.0), max_dense)

    generic_media_early = bool(kind_filter and re_search_generic_media(prepared.normalized))
    for cand in reranked:
        cand["confidence"] = confidence.score_candidate(cand, prepared.language)
        title_m = float(cand.get("title_match") or cand.get("name_overlap") or 0.0)
        if title_m >= 0.7:
            cand["confidence"] = min(1.0, max(float(cand["confidence"]), 0.82 + 0.15 * title_m))
        if kind_filter and cand.get("kind") == kind_filter:
            bump = 0.12 if generic_media_early else 0.08
            cand["confidence"] = min(1.0, max(float(cand["confidence"]), 0.45 if generic_media_early else 0.0) + bump)

    # Emergency curated answers jump the queue.
    if confidence.detect_emergency(question):
        for row in kb.question_rows():
            if (row.get("safety") or {}).get("emergency"):
                emergency = {
                    **{k: row[k] for k in row if k != "entry"},
                    "id": row["row_id"],
                    "source_type": "kb",
                    "text": row["question"],
                    "confidence": 1.0,
                    "rrf_score": 1.0,
                }
                reranked = [emergency] + [c for c in reranked if c.get("entry_id") != row["entry_id"]]
                break

    # Curated KB is primary for topical Q&A. Documents win for fileish questions.
    ranked = sorted(reranked, key=lambda c: c.get("confidence") or 0.0, reverse=True)
    kb_hits = [c for c in ranked if c.get("source_type") == "kb"]
    doc_hits = [c for c in ranked if c.get("source_type") == "document"]
    kb_best = kb_hits[0] if kb_hits else None
    doc_best = doc_hits[0] if doc_hits else None

    file_floor = 0.36 if kind_filter else 0.42
    generic_media = bool(
        kind_filter
        and re_search_generic_media(prepared.normalized)
    )
    # Trip queries that name a country must have real country evidence in the index.
    trip_missing = _missing_trip_country_evidence(trip_hints)
    if trip_missing:
        doc_hits = []
        doc_best = None
    elif trip_hints.get("country"):
        want = str(trip_hints["country"]).lower()
        matched = [c for c in doc_hits if (c.get("country") or "").lower() == want]
        if matched:
            doc_hits = matched + [c for c in doc_hits if (c.get("country") or "").lower() != want]
            doc_best = doc_hits[0] if doc_hits else None

    doc_conf = float(doc_best.get("confidence") or 0) if doc_best else 0.0
    kb_conf = float(kb_best.get("confidence") or 0) if kb_best else 0.0
    if fileish:
        if trip_missing:
            selected_pool = []
        elif doc_best and doc_conf >= file_floor:
            selected_pool = doc_hits
        elif doc_best and (doc_best.get("dense_score") or 0) >= (0.42 if kind_filter else 0.55):
            # Strong semantic hit even if BM25/legacy did not land on same chunk.
            selected_pool = doc_hits
        elif generic_media and doc_hits:
            # "my videos" / "my photos" with a type filter: list matching files.
            selected_pool = doc_hits
        else:
            selected_pool = []
    elif doc_best and doc_conf >= max(file_floor, kb_conf + 0.05) and doc_conf >= MIN_CONFIDENCE:
        # Personal-file hit clearly beats curated KB.
        selected_pool = doc_hits
    elif kb_best and kb_conf >= MIN_CONFIDENCE:
        selected_pool = kb_hits
    else:
        selected_pool = []

    validation = confidence.validate_answer(
        question,
        selected_pool,
        min_confidence=MIN_CONFIDENCE,
    )
    if trip_missing:
        validation = confidence.ValidationResult(
            ok=False,
            confidence=0.0,
            reason="missing_trip_country",
            abstain=True,
        )
    stages["hybrid_count"] = len(candidates)
    stages["rerank_count"] = len(reranked)
    stages["validation"] = {
        "ok": validation.ok,
        "confidence": validation.confidence,
        "reason": validation.reason,
        "abstain": validation.abstain,
        "emergency": validation.emergency,
        "source_ids": validation.source_ids,
    }

    answer = None
    content_q = _wants_file_content(resolved["resolved_question"] or question)
    # Photo-heavy chats: vague “what’s this about?” style content asks → overview.
    q_raw = (resolved["resolved_question"] or question or "").lower()
    vague_about = bool(
        re.search(r"\bwhat('s| is) (it|this|that|these|those)?\s*(all )?about\b", q_raw)
        or re.search(r"\btell me about (this|these|those|them)\b", q_raw)
    )
    if (
        vague_about
        and scoped_files is not None
        and _chat_is_photo_heavy(scoped_files)
        and not _wants_file_metadata(q_raw)
    ):
        overview, overview_sources = _chat_overview_answer(scoped_files, prepared.language)
        conversation.remember(
            session,
            intent="chat_overview",
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=overview,
        )
        return {
            "question": question,
            "resolved_question": resolved["resolved_question"],
            "answer": overview,
            "sources": overview_sources,
            "abstained": not bool(overview_sources),
            "confidence": 0.88 if overview_sources else 0.0,
            "language": prepared.language,
            "intent": "chat_overview",
            "session_id": session.session_id,
            "chat_id": chat_id or session.session_id,
            "llm_used": False,
            "stages": {**stages, "chat_overview": True, "photo_heavy_fallback": True},
        }

    pool = selected_pool if (validation.ok and selected_pool) else []
    if fileish and pool and not content_q:
        # Prefer files whose titles match the ask before diversifying.
        titled = [
            c for c in pool
            if float(c.get("title_match") or c.get("name_overlap") or 0.0) >= 0.7
        ]
        if titled:
            pool = titled + [c for c in pool if c not in titled]
        pool = _diversify_by_file(pool, max(k, 8))
    elif fileish and pool and content_q:
        # Keep multiple chunks from the best document instead of one-per-file mix.
        picked = _pick_content_hits(resolved["resolved_question"], pool)
        # If content pick found nothing textual and the chat is photo-heavy, overview.
        if (
            (not picked or all((h.get("kind") or "").lower() in {"image", "video", "audio"} for h in picked))
            and scoped_files is not None
            and _chat_is_photo_heavy(scoped_files)
            and not resolved.get("used_context")
            and not focus_paths
        ):
            overview, overview_sources = _chat_overview_answer(scoped_files, prepared.language)
            conversation.remember(
                session,
                intent="chat_overview",
                category=None,
                entry_id=None,
                language=prepared.language,
                question=question,
                answer_preview=overview,
            )
            return {
                "question": question,
                "resolved_question": resolved["resolved_question"],
                "answer": overview,
                "sources": overview_sources,
                "abstained": not bool(overview_sources),
                "confidence": 0.85 if overview_sources else 0.0,
                "language": prepared.language,
                "intent": "chat_overview",
                "session_id": session.session_id,
                "chat_id": chat_id or session.session_id,
                "llm_used": False,
                "stages": {**stages, "chat_overview": True, "content_to_overview": True},
            }
        pool = picked or pool
        # Focused media follow-up: describe the remembered file instead of overview.
        if (
            focus_paths
            and pool
            and all((h.get("kind") or "").lower() in {"image", "video", "audio"} for h in pool[:3])
        ):
            focus_answer, focus_sources = _focused_file_answer(
                pool[:3], resolved["resolved_question"] or question, prepared.language
            )
            if focus_answer:
                conversation.remember(
                    session,
                    intent="file_followup",
                    category=None,
                    entry_id=None,
                    language=prepared.language,
                    question=question,
                    answer_preview=focus_answer,
                    sources=focus_sources,
                )
                return {
                    "question": question,
                    "resolved_question": resolved["resolved_question"],
                    "answer": focus_answer,
                    "sources": focus_sources,
                    "abstained": False,
                    "confidence": 0.9,
                    "language": prepared.language,
                    "intent": "file_followup",
                    "session_id": session.session_id,
                    "chat_id": chat_id or session.session_id,
                    "llm_used": False,
                    "stages": {**stages, "file_followup": True, "media_focus": True},
                }
    sources = _dedupe_hits(pool[:k] if pool else [])
    sources = attach_explanations(resolved["resolved_question"], sources)
    if fileish and sources and not content_q:
        # If the ask clearly names a file/title (passport, YOLO, Messi…),
        # keep title hits and do not pad with loosely related folder mates.
        title_hits = [
            s for s in sources
            if float(s.get("title_match") or s.get("name_overlap") or 0.0) >= 0.7
        ]
        if title_hits:
            sources = _diversify_by_file(title_hits, max(k, 3))
            sources = _dedupe_hits(sources)
        else:
            sources = expand_with_relations(sources, limit_extra=3)
            sources = attach_explanations(resolved["resolved_question"], sources)
            sources = _diversify_by_file(sources, max(k + 3, k))
            sources = _dedupe_hits(sources)

    answer_intent = resolved.get("intent")
    from local_rag.question_intent import classify_question

    q_plan = classify_question(resolved["resolved_question"] or question)
    if q_plan.needs_content:
        content_q = True
        stages["needs_content"] = True
        stages["question_intent"] = q_plan.intent
    if validation.ok and pool:
        best = pool[0]
        if fileish or best.get("source_type") == "document":
            if content_q:
                answer = _content_file_answer(
                    resolved["resolved_question"], sources or pool, prepared.language
                )
                # Surface the document(s) used for the content answer first.
                sources = _pick_content_hits(resolved["resolved_question"], sources or pool) or sources
                sources = attach_explanations(resolved["resolved_question"], sources)
                answer_intent = q_plan.intent if q_plan.needs_content else "file_content"
                stages["file_content"] = True
                # Extractive templates are only a preview — LLM/on-demand inspect next.
                stages["needs_llm"] = True
            else:
                answer = _template_file_answer(resolved["resolved_question"], sources, prepared.language)
                answer_intent = "file_lookup"
            remember_intent = answer_intent
            if best.get("intent") and best.get("intent") not in conversation.KB_STICKY_BLOCKLIST and not content_q:
                remember_intent = best.get("intent") or remember_intent
            if remember_intent in conversation.KB_STICKY_BLOCKLIST:
                remember_intent = "file_lookup"
            conversation.remember(
                session,
                intent=remember_intent,
                category=None if fileish else best.get("category"),
                entry_id=None if fileish else best.get("entry_id"),
                language=prepared.language,
                question=question,
                answer_preview=answer,
                sources=sources or pool,
            )
        else:
            answer = confidence.pick_answer_text(best, prepared.language)
            answer_intent = best.get("intent") or resolved.get("intent")
            conversation.remember(
                session,
                intent=answer_intent,
                category=best.get("category"),
                entry_id=best.get("entry_id"),
                language=prepared.language,
                question=question,
                answer_preview=answer,
                sources=sources or pool,
            )
    else:
        answer = (
            "I couldn't find a clear answer in the files attached to this chat. "
            "Try rephrasing the question, or add the relevant files here."
            if prepared.language != "am"
            else "ከዚህ ውይይት ፋይሎች ግልጽ መልስ አላገኘሁም። ጥያቄውን በሌላ መልኩ ይሞክሩ ወይም ተገቢ ፋይሎችን ያክሉ።"
        )
        # Trivia / world-knowledge questions: redirect to the user's own files.
        if _looks_like_general_knowledge(question) and not sources:
            answer = (
                "I don't answer general world knowledge questions. "
                "Ask about your own files — for example a receipt, photo, or document name."
                if prepared.language != "am"
                else "አጠቃላይ የዓለም እውቀት ጥያቄዎችን አልመልስም። ስለ የእርስዎ ፋይሎች ይጠይቁ።"
            )
            answer_intent = "general_knowledge"
        if validation.emergency:
            answer = (
                "This may need urgent medical care. Please contact a clinician or emergency services."
                if prepared.language != "am"
                else "ይህ አስቸኳይ የጤና እርዳታ ሊፈልግ ይችላል። የጤና ባለሙያ ወይም ድንገተኛ አገልግሎት ያነጋግሩ።"
            )
        conversation.remember(
            session,
            intent="file_lookup" if fileish else resolved.get("intent"),
            category=None,
            entry_id=None,
            language=prepared.language,
            question=question,
            answer_preview=answer,
        )

    return {
        "question": question,
        "resolved_question": resolved["resolved_question"],
        "session_id": session.session_id,
        "chat_id": chat_id or session.session_id,
        "language": prepared.language,
        "intent": answer_intent,
        "trip_hints": trip_hints,
        "answer": answer,
        "abstained": validation.abstain or not validation.ok,
        "confidence": validation.confidence,
        "sources": sources,
        "stages": stages,
        "llm_used": False,
    }
