"""SQLite index of chunks, FTS5 keyword search, vectors, and jobs queue."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from local_rag.settings import MODEL_ID

INDEX_PATH = Path(__file__).resolve().parents[2] / "data" / "index.sqlite"


def connect() -> sqlite3.Connection:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(INDEX_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            name TEXT,
            kind TEXT,
            fingerprint TEXT,
            captured_at TEXT,
            time_source TEXT,
            country TEXT,
            city TEXT,
            language TEXT,
            roles TEXT,
            place_source TEXT,
            lat REAL,
            lon REAL,
            chars INTEGER,
            ocr_used INTEGER,
            warning TEXT,
            preview TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            path TEXT,
            ordinal INTEGER,
            text TEXT,
            kind TEXT,
            captured_at TEXT,
            country TEXT,
            city TEXT,
            roles TEXT,
            vector BLOB
        );
        CREATE TABLE IF NOT EXISTS relations (
            path_a TEXT NOT NULL,
            path_b TEXT NOT NULL,
            score REAL,
            reasons TEXT,
            relation_type TEXT,
            PRIMARY KEY (path_a, path_b)
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY,
            type TEXT NOT NULL,
            payload_json TEXT,
            state TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            created_at REAL,
            updated_at REAL
        );
        """
    )
    _ensure_columns(
        conn,
        "files",
        {
            "city": "TEXT",
            "language": "TEXT",
            "roles": "TEXT",
            "place_source": "TEXT",
            "content_hash": "TEXT",
            "enrichment_json": "TEXT",
            "device": "TEXT",
            "duration": "REAL",
            "clip_vector": "BLOB",
            "size": "INTEGER",
            "mtime_ns": "INTEGER",
            "inode": "INTEGER",
            "status": "TEXT",
            "category": "TEXT",
        },
    )
    _ensure_columns(conn, "chunks", {"city": "TEXT", "roles": "TEXT"})
    _ensure_fts(conn)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('model', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (MODEL_ID,),
    )
    conn.commit()
    return conn


def _ensure_fts(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            path UNINDEXED,
            name,
            text,
            tokenize='porter unicode61'
        )
        """
    )
    # Backfill FTS from chunks once when the keyword index is empty.
    try:
        fts_n = int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0])
        chunks_n = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    except sqlite3.Error:
        return
    if fts_n == 0 and chunks_n > 0:
        conn.execute("DELETE FROM chunks_fts")
        conn.execute(
            """
            INSERT INTO chunks_fts(path, name, text)
            SELECT c.path, COALESCE(f.name, c.path), c.text
            FROM chunks c
            LEFT JOIN files f ON f.path = c.path
            """
        )


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, typ in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")


def indexed_fingerprint(path: str) -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT fingerprint FROM files WHERE path = ?", (path,)).fetchone()
    return row["fingerprint"] if row else None


def clear_all() -> dict:
    """Wipe indexed files, chunks, and relations. Does not delete original user files."""
    files_n = chunks_n = rel_n = 0
    try:
        with connect() as conn:
            files_n = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
            chunks_n = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            rel_n = int(conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0])
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM files")
            conn.execute("DELETE FROM relations")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM meta WHERE key != 'model'")
            conn.commit()
            # Checkpoint WAL into the main file before we replace anything.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error:
        # Corrupt / locked DB — remove and recreate.
        for path in (INDEX_PATH, Path(str(INDEX_PATH) + "-wal"), Path(str(INDEX_PATH) + "-shm")):
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        connect().close()
        return {
            "cleared_files": files_n,
            "cleared_chunks": chunks_n,
            "cleared_relations": rel_n,
            "recreated": True,
        }
    return {
        "cleared_files": files_n,
        "cleared_chunks": chunks_n,
        "cleared_relations": rel_n,
    }


def _fts_delete_path(conn: sqlite3.Connection, path: str) -> None:
    conn.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))


def _fts_insert_chunks(conn: sqlite3.Connection, record: dict, chunks: list[dict]) -> None:
    name = record.get("name") or Path(record["path"]).name
    rows = []
    for chunk in chunks:
        rows.append(
            {
                "path": record["path"],
                "name": name,
                "text": chunk.get("text") or "",
            }
        )
    if rows:
        conn.executemany(
            "INSERT INTO chunks_fts(path, name, text) VALUES (:path, :name, :text)",
            rows,
        )


def replace_file(record: dict, chunks: list[dict]) -> None:
    payload = {
        "size": None,
        "mtime_ns": None,
        "inode": None,
        "status": "active",
        "category": None,
        **record,
    }
    with connect() as conn:
        conn.execute("DELETE FROM chunks WHERE path = ?", (payload["path"],))
        _fts_delete_path(conn, payload["path"])
        conn.execute(
            """
            INSERT INTO files(
                path, name, kind, fingerprint, captured_at, time_source, country, city, language, roles,
                place_source, lat, lon, chars, ocr_used, warning, preview, content_hash, enrichment_json, device, duration,
                clip_vector, size, mtime_ns, inode, status, category
            )
            VALUES (
                :path, :name, :kind, :fingerprint, :captured_at, :time_source, :country, :city, :language, :roles,
                :place_source, :lat, :lon, :chars, :ocr_used, :warning, :preview, :content_hash, :enrichment_json, :device, :duration,
                :clip_vector, :size, :mtime_ns, :inode, :status, :category
            )
            ON CONFLICT(path) DO UPDATE SET
                name=excluded.name,
                kind=excluded.kind,
                fingerprint=excluded.fingerprint,
                captured_at=excluded.captured_at,
                time_source=excluded.time_source,
                country=excluded.country,
                city=excluded.city,
                language=excluded.language,
                roles=excluded.roles,
                place_source=excluded.place_source,
                lat=excluded.lat,
                lon=excluded.lon,
                chars=excluded.chars,
                ocr_used=excluded.ocr_used,
                warning=excluded.warning,
                preview=excluded.preview,
                content_hash=excluded.content_hash,
                enrichment_json=excluded.enrichment_json,
                device=excluded.device,
                duration=excluded.duration,
                clip_vector=excluded.clip_vector,
                size=excluded.size,
                mtime_ns=excluded.mtime_ns,
                inode=excluded.inode,
                status=excluded.status,
                category=excluded.category
            """,
            payload,
        )
        conn.executemany(
            """
            INSERT INTO chunks(path, ordinal, text, kind, captured_at, country, city, roles, vector)
            VALUES (:path, :ordinal, :text, :kind, :captured_at, :country, :city, :roles, :vector)
            """,
            chunks,
        )
        _fts_insert_chunks(conn, payload, chunks)
        conn.commit()


def upsert(record: dict, chunks: list[dict]) -> None:
    """Public store contract alias for replace_file."""
    replace_file(record, chunks)


def mark_file_status(path: str, status: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE files SET status = ? WHERE path = ?", (status, path))
        conn.commit()


def move_file_path(old_path: str, new_path: str, *, name: str | None = None) -> bool:
    """Relocate an indexed row when content_hash matches a moved file."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM files WHERE path = ?", (old_path,)).fetchone()
        if not row:
            return False
        new_name = name or Path(new_path).name
        chunk_rows = conn.execute(
            "SELECT ordinal, text, kind, captured_at, country, city, roles, vector FROM chunks WHERE path = ?",
            (old_path,),
        ).fetchall()
        conn.execute(
            "UPDATE files SET path = ?, name = ?, status = 'active' WHERE path = ?",
            (new_path, new_name, old_path),
        )
        conn.execute("UPDATE chunks SET path = ? WHERE path = ?", (new_path, old_path))
        _fts_delete_path(conn, old_path)
        _fts_insert_chunks(
            conn,
            {"path": new_path, "name": new_name},
            [dict(c) for c in chunk_rows],
        )
        conn.commit()
    return True


def delete_missing(keep_paths: set[str]) -> int:
    with connect() as conn:
        rows = conn.execute("SELECT path FROM files").fetchall()
        stale = [row["path"] for row in rows if row["path"] not in keep_paths]
        for path in stale:
            conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
            conn.execute("DELETE FROM files WHERE path = ?", (path,))
            _fts_delete_path(conn, path)
        conn.commit()
    return len(stale)


def list_files() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT path, name, kind, captured_at, time_source, country, city, language, roles,
                   place_source, lat, lon, chars, ocr_used, warning, preview, content_hash,
                   enrichment_json, device, duration, size, mtime_ns, status, category
            FROM files
            WHERE COALESCE(status, 'active') != 'missing'
            ORDER BY name
            """
        ).fetchall()
    return [dict(row) for row in rows]


def files_by_content_hash(content_hash: str) -> list[str]:
    if not content_hash:
        return []
    with connect() as conn:
        rows = conn.execute(
            "SELECT path FROM files WHERE content_hash = ?",
            (content_hash,),
        ).fetchall()
    return [row["path"] for row in rows]


def replace_relations(rows: list[dict]) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM relations")
        if rows:
            conn.executemany(
                """
                INSERT INTO relations(path_a, path_b, score, reasons, relation_type)
                VALUES (:path_a, :path_b, :score, :reasons, :relation_type)
                """,
                rows,
            )


def relations_for(path: str, limit: int = 8) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT path_a, path_b, score, reasons, relation_type
            FROM relations
            WHERE path_a = ? OR path_b = ?
            ORDER BY score DESC
            LIMIT ?
            """,
            (path, path, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def relation_count() -> int:
    with connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0])


STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "from", "with",
    "about", "what", "when", "where", "who", "how", "did", "do", "does", "is",
    "are", "was", "were", "my", "me", "i", "you", "your", "our", "this", "that",
    "these", "those", "into", "over", "under", "than", "then", "also", "any",
    "have", "has", "had", "write", "wrote", "written", "tell", "show", "find",
    "please", "can", "could", "would", "should",
}

PLACEISH = {
    "addis", "ababa", "ethiopia", "italy", "italia", "france", "germany", "spain",
    "kenya", "rome", "paris", "london", "berlin", "hotel", "booking", "receipt",
    "trip", "travel", "vacation", "holiday", "visit", "year", "country", "city",
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", (text or "").lower()))


def _query_terms(query: str) -> set[str]:
    return {term for term in _tokens(query) if term not in STOPWORDS}


def search(
    query: str,
    query_vec: np.ndarray,
    k: int = 8,
    kind: str | None = None,
    country: str | None = None,
    year: str | None = None,
    city: str | None = None,
    trip_hints: dict | None = None,
) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, path, ordinal, text, kind, captured_at, country, city, roles, vector FROM chunks"
        ).fetchall()
    if not rows:
        return []
    hints = trip_hints or {}
    effective_country = country or hints.get("country")
    effective_year = year or hints.get("year")
    effective_city = city or hints.get("city")
    query_terms = _query_terms(query)
    scored = []
    qvec = query_vec.astype(np.float32)
    for row in rows:
        if kind and row["kind"] != kind:
            continue
        if country and (row["country"] or "").lower() != country.lower():
            continue
        if year and not (row["captured_at"] or "").startswith(str(year)):
            continue
        blob = row["vector"]
        if not blob:
            continue
        vector = np.frombuffer(blob, dtype=np.float32)
        cosine = float(vector @ qvec)
        path_name = Path(row["path"]).name.lower()
        path_terms = _tokens(path_name)
        text_terms = _tokens(row["text"])
        terms = text_terms | path_terms
        overlap = (len(query_terms & terms) / len(query_terms)) if query_terms else 0.0
        # Rare content words (eder, displacement) matter more than place names in the filename.
        distinctive = {term for term in query_terms if term not in PLACEISH}
        content_hits = query_terms & text_terms
        distinct_in_text = distinctive & text_terms
        name_hits = (len(query_terms & path_terms) / len(query_terms)) if query_terms else 0.0
        # Filename matches on place words alone are weak (every Addis tour image).
        if distinctive:
            name_hits = len(distinctive & path_terms) / len(distinctive)
        rare_bonus = 0.0
        for term in distinct_in_text:
            if len(term) >= 4:
                rare_bonus += 0.10
        rare_bonus = min(rare_bonus, 0.30)
        score = 0.60 * cosine + 0.20 * overlap + 0.10 * name_hits + rare_bonus
        # Soft trip boosts so "Italy 2019" lifts photos, videos, receipts together.
        # Only boost when the file actually carries that metadata — not every
        # academic paper that once mentioned a conference city.
        if effective_country and (row["country"] or "").lower() == str(effective_country).lower():
            score += 0.10
        if effective_year:
            if (row["captured_at"] or "").startswith(str(effective_year)):
                score += 0.10
            elif str(effective_year) in path_name:
                score += 0.08
        if effective_city and (row["city"] or "").lower() == str(effective_city).lower():
            score += 0.06
        if hints.get("trip") and row["roles"]:
            # Only boost real trip roles when the place also matches the query.
            roles = {part.strip() for part in (row["roles"] or "").split(",") if part.strip()}
            if roles & {"receipt", "hotel", "booking", "memo"}:
                if effective_country and (row["country"] or "").lower() == str(effective_country).lower():
                    score += 0.05
                elif not effective_country and not effective_city:
                    score += 0.03
        scored.append((score, cosine, overlap, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    # One strong chunk per file first, so a trip query returns receipt + hotel + video + memo.
    hits = []
    seen_paths = set()
    leftovers = []
    for score, cosine, overlap, row in scored:
        item = {
            "path": row["path"],
            "ordinal": row["ordinal"],
            "text": row["text"],
            "kind": row["kind"],
            "captured_at": row["captured_at"],
            "country": row["country"],
            "city": row["city"],
            "roles": row["roles"],
            "score": score,
            "cosine": cosine,
            "overlap": overlap,
        }
        if row["path"] not in seen_paths:
            hits.append(item)
            seen_paths.add(row["path"])
        else:
            leftovers.append(item)
        if len(hits) >= max(k * 3, 12):
            break
    if len(hits) < max(k * 3, 12):
        hits.extend(leftovers[: max(k * 3, 12) - len(hits)])
    # Prefer files tagged with the asked country; if none, only keep strong
    # non-place evidence (so "Italy hotel" with no Italy files returns nothing).
    if effective_country:
        country_l = str(effective_country).lower()
        matched = [
            hit
            for hit in hits
            if (hit.get("country") or "").lower() == country_l
            or country_l in Path(hit["path"]).name.lower()
            or country_l in (hit.get("text") or "").lower()
        ]
        if matched:
            hits = matched
        else:
            distinctive = {term for term in query_terms if term not in PLACEISH}
            strong = []
            for hit in hits:
                terms = _tokens(hit.get("text") or "") | _tokens(Path(hit["path"]).name)
                if distinctive and (distinctive & terms) and hit["score"] >= 0.55:
                    strong.append(hit)
            hits = strong
    return _keep_confident(hits, k=k, query_terms=query_terms)


def _keep_confident(hits: list[dict], k: int, query_terms: set[str] | None = None) -> list[dict]:
    """Drop near-misses so weak files never reach the answer step."""
    if not hits:
        return []
    top = hits[0]
    # Absolute floor: below this, treat as "no good match".
    if top["score"] < 0.48 or top["cosine"] < 0.32:
        return []
    distinctive = {term for term in (query_terms or set()) if term not in PLACEISH}
    top_text = _tokens(top.get("text") or "")
    top_has_distinct = bool(distinctive & top_text) if distinctive else False
    kept = []
    for hit in hits:
        if hit["score"] < max(0.45, top["score"] * 0.82):
            continue
        if hit["cosine"] < 0.25 and hit["overlap"] < 0.4:
            continue
        # If the best hit matched a distinctive word, later hits must too.
        if top_has_distinct and distinctive:
            hit_terms = _tokens(hit.get("text") or "") | _tokens(Path(hit["path"]).name)
            if not (distinctive & hit_terms):
                continue
        kept.append(hit)
        if len(kept) >= k:
            break
    return kept


def _fts_query(query: str) -> str:
    """Build a safe FTS5 MATCH string from free text."""
    terms = re.findall(r"[A-Za-z0-9_]{2,}", query or "")
    cleaned = []
    for term in terms[:12]:
        cleaned.append(f'"{term}"')
    return " OR ".join(cleaned)


def fts_search(query: str, k: int = 30) -> list[dict]:
    """Keyword search over chunk text + filename via FTS5."""
    match = _fts_query(query)
    if not match:
        return []
    with connect() as conn:
        try:
            rows = conn.execute(
                """
                SELECT path, name, text, bm25(chunks_fts) AS rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match, k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    hits = []
    seen = set()
    for row in rows:
        path = row["path"]
        if path in seen:
            continue
        seen.add(path)
        # bm25() is lower-is-better; invert for RRF-friendly positive scores.
        rank = float(row["rank"] or 0.0)
        score = 1.0 / (1.0 + max(0.0, rank))
        hits.append(
            {
                "path": path,
                "name": row["name"],
                "text": row["text"],
                "score": score,
                "source": "fts5",
            }
        )
        if len(hits) >= k:
            break
    return hits


def enqueue_job(job_type: str, payload: dict | None = None) -> int:
    now = time.time()
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO jobs(type, payload_json, state, attempts, created_at, updated_at)
            VALUES (?, ?, 'pending', 0, ?, ?)
            """,
            (job_type, json.dumps(payload or {}, ensure_ascii=False), now, now),
        )
        conn.commit()
        return int(cur.lastrowid)


def next_job(states: tuple[str, ...] = ("pending",)) -> dict | None:
    placeholders = ",".join("?" for _ in states)
    with connect() as conn:
        row = conn.execute(
            f"""
            SELECT id, type, payload_json, state, attempts, error, created_at, updated_at
            FROM jobs
            WHERE state IN ({placeholders})
            ORDER BY id ASC
            LIMIT 1
            """,
            states,
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
    except json.JSONDecodeError:
        item["payload"] = {}
    return item


def update_job(job_id: int, *, state: str | None = None, error: str | None = None, bump_attempts: bool = False) -> None:
    with connect() as conn:
        row = conn.execute("SELECT attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return
        attempts = int(row["attempts"] or 0) + (1 if bump_attempts else 0)
        fields = ["updated_at = ?"]
        values: list = [time.time()]
        if state is not None:
            fields.append("state = ?")
            values.append(state)
        if error is not None:
            fields.append("error = ?")
            values.append(error[:2000])
        if bump_attempts:
            fields.append("attempts = ?")
            values.append(attempts)
        values.append(job_id)
        conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", values)
        conn.commit()


def list_jobs(limit: int = 50) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, type, payload_json, state, attempts, error, created_at, updated_at
            FROM jobs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
        except json.JSONDecodeError:
            item["payload"] = {}
            item.pop("payload_json", None)
        out.append(item)
    return out

