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


def _doc_candidates(
    question: str,
    prepared,
    k: int,
    trip_hints: dict | None = None,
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

    index = get_index()
    rows = index.rows
    if not rows:
        return dense_ranking, lexical_ranking, legacy_ranking, fts_ranking, meta_by_id

    qvec = embed_query(prepared.normalized or question).astype(np.float32)
    query_terms = {
        t for t in re.findall(r"[a-z0-9]{3,}", (prepared.normalized or question).lower())
        if t not in {"the", "and", "for", "with", "from", "that", "this", "have", "what", "when", "where", "your", "you"}
    }
    # Batch dense similarity (FAISS when installed and corpus is large enough).
    dense_hits = {doc_id: score for doc_id, score in index.scores(qvec)}
    dense_scored = []
    name_scored = []
    lex_docs = []
    for row in rows:
        doc_id = f"doc:{row['id']}"
        text = row["text"] or ""
        name = Path(row["path"]).name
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
            "source_id": row["path"],
            "answer_en": text,
            "answer_am": text,
            "lang": prepared.language,
        }
        meta_by_id[doc_id] = meta
        name_terms = set(re.findall(r"[a-z0-9]{3,}", name.lower().replace("_", " ").replace("-", " ")))
        name_overlap = (len(query_terms & name_terms) / len(query_terms)) if query_terms else 0.0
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
            if name_overlap >= 0.4:
                boost += 0.08 * name_overlap
            dense_scored.append((doc_id, cos + boost))
            meta["dense_score"] = cos
            meta["name_overlap"] = name_overlap
        if name_overlap >= 0.5 and row["ordinal"] == 0:
            name_scored.append((doc_id, name_overlap))
            meta["legacy_score"] = max(float(meta.get("legacy_score") or 0.0), 0.55 + 0.4 * name_overlap)
        lex_docs.append(LexDoc(doc_id=doc_id, text=f"{name}\n{text}", meta=meta))

    # CLIP visual boost for image chunks when the query is photo-ish.
    _apply_clip_boost(question, prepared, meta_by_id, dense_scored)

    dense_scored.sort(key=lambda item: item[1], reverse=True)
    dense_ranking = dense_scored[:k]
    name_scored.sort(key=lambda item: item[1], reverse=True)

    bm25 = BM25Index()
    bm25.build(lex_docs)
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
    for hit in store.fts_search(question, k=k):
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
    vectors = kb.dense_vectors()
    if len(vectors) and rows:
        from local_rag.embedder import embed_query

        qvec = embed_query(prepared.normalized or prepared.raw).astype(np.float32)
        sims = vectors @ qvec
        order = np.argsort(-sims)[:k]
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


def _diversify_by_file(hits: list[dict], k: int) -> list[dict]:
    """Prefer one strong chunk per file so trip queries surface mixed media."""
    primary: list[dict] = []
    seen = set()
    rest: list[dict] = []
    for hit in hits:
        path = hit.get("path") or hit.get("entry_id") or hit.get("id")
        if path and path not in seen:
            primary.append(hit)
            seen.add(path)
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


def _template_file_answer(question: str, hits: list[dict], language: str) -> str:
    if not hits:
        return (
            "I couldn’t find a matching file. Try different words, or add more files above."
            if language != "am"
            else "ተመሳሳይ ፋይል አላገኘሁም። ሌላ ቃል ይሞክሩ ወይም ከላይ ተጨማሪ ፋይሎች ያክሉ።"
        )
    n = min(5, len(hits))
    if language == "am":
        lines = [f"እነዚህን {n} ፋይሎች አገኘሁ፦"]
    else:
        lines = [f"I found {n} file{'s' if n != 1 else ''} that look relevant:"]
    for i, hit in enumerate(hits[:5], start=1):
        name = hit.get("name") or (hit.get("path") or "").split("/")[-1] or f"File {i}"
        path = (hit.get("path") or "").strip()
        folder = _friendly_folder(path)
        kind = {
            "image": "photo",
            "video": "video",
            "pdf": "PDF",
            "docx": "document",
            "text": "note",
        }.get(hit.get("kind") or "", "file")
        place = ", ".join(p for p in (hit.get("city"), hit.get("country")) if p)
        when = (hit.get("captured_at") or "")[:10]
        bits = [kind]
        if place:
            bits.append(place)
        if when:
            bits.append(when)
        detail = ", ".join(bits)
        if language == "am":
            lines.append(f"{i}. {name} ({detail})")
            if folder:
                lines.append(f"   የት: {folder}" + (f" — {path}" if path else ""))
        else:
            lines.append(f"{i}. {name} ({detail})")
            if folder:
                lines.append(f"   Where: in your {folder} folder")
    if language != "am":
        lines.append("Use Open on a result below to view the file.")
    return "\n".join(lines)


def retrieve_verified(
    question: str,
    *,
    session_id: str | None = None,
    k: int = 5,
    prefer_kb: bool = True,
    kind: str | None = None,
    country: str | None = None,
    year: str | None = None,
    city: str | None = None,
) -> dict:
    session = conversation.get_or_create(session_id)
    resolved = conversation.resolve_followup(question, session)
    prepared = prepare_query(resolved["resolved_question"], intent_hints=[resolved["intent"]] if resolved.get("intent") else None)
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

    routed = route_query(
        resolved["resolved_question"],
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

            action = handle_rename_query(resolved["resolved_question"], session_id=session.session_id)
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

    kb_dense, kb_lex, kb_meta = _kb_candidates(prepared, RETRIEVE_CANDIDATES)
    doc_dense, doc_lex, doc_legacy, doc_fts, doc_meta = _doc_candidates(
        resolved["resolved_question"], prepared, RETRIEVE_CANDIDATES, trip_hints=trip_hints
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

    has_indexed_files = False
    try:
        with store.connect() as conn:
            has_indexed_files = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]) > 0
    except Exception:
        has_indexed_files = False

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
                "booking", "samrawit", "essay", "cv", "resume", "statement",
                "purpose", "sop", "letter", "shelf", "desktop", "gemini",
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

    # Intent soft filter: if conversation resolved an intent, lift matching KB rows.
    if resolved.get("intent"):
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
    pool = selected_pool if (validation.ok and selected_pool) else []
    if fileish and pool:
        pool = _diversify_by_file(pool, max(k, 8))
    sources = pool[:k] if pool else []
    sources = attach_explanations(resolved["resolved_question"], sources)
    if fileish and sources:
        sources = expand_with_relations(sources, limit_extra=3)
        sources = attach_explanations(resolved["resolved_question"], sources)
        sources = _diversify_by_file(sources, max(k + 3, k))

    if validation.ok and pool:
        best = pool[0]
        if fileish or best.get("source_type") == "document":
            answer = _template_file_answer(resolved["resolved_question"], sources, prepared.language)
        else:
            answer = confidence.pick_answer_text(best, prepared.language)
        conversation.remember(
            session,
            intent=best.get("intent") or resolved.get("intent"),
            category=best.get("category"),
            entry_id=best.get("entry_id"),
            language=prepared.language,
            question=question,
            answer_preview=answer,
        )
    else:
        answer = (
            "I cannot tell from the verified knowledge base or indexed files."
            if prepared.language != "am"
            else "ከተረጋገጠው እውቀት ወይም ከተመዘገቡ ፋይሎች መመለስ አልቻልኩም።"
        )
        if validation.emergency:
            answer = (
                "This may need urgent medical care. Please contact a clinician or emergency services."
                if prepared.language != "am"
                else "ይህ አስቸኳይ የጤና እርዳታ ሊፈልግ ይችላል። የጤና ባለሙያ ወይም ድንገተኛ አገልግሎት ያነጋግሩ።"
            )
        conversation.remember(
            session,
            intent=resolved.get("intent"),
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
        "language": prepared.language,
        "intent": resolved.get("intent"),
        "trip_hints": trip_hints,
        "answer": answer,
        "abstained": validation.abstain or not validation.ok,
        "confidence": validation.confidence,
        "sources": sources,
        "stages": stages,
        "llm_used": False,
    }
