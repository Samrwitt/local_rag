"""SQLite index of chunks, FTS5 keyword search, vectors, and jobs queue."""

from __future__ import annotations

from local_rag.performance import timed
from local_rag.provenance_ids import legacy_source_id

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from local_rag.settings import MODEL_ID

INDEX_PATH = Path(__file__).resolve().parents[2] / "data" / "index.sqlite"


def connect() -> sqlite3.Connection:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: background indexer + API threads share the DB path;
    # each call still opens its own connection. WAL + busy_timeout keep concurrent
    # chat reads safe while indexing writes.
    conn = sqlite3.connect(INDEX_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA synchronous=NORMAL")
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
        CREATE INDEX IF NOT EXISTS idx_files_name_nocase ON files(name COLLATE NOCASE);
        CREATE INDEX IF NOT EXISTS idx_chunks_path_ordinal ON chunks(path, ordinal);
        CREATE TRIGGER IF NOT EXISTS chunks_revision_insert AFTER INSERT ON chunks
        BEGIN
            INSERT INTO meta(key, value) VALUES ('chunks_revision', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_revision_update AFTER UPDATE ON chunks
        BEGIN
            INSERT INTO meta(key, value) VALUES ('chunks_revision', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
        END;
        CREATE TRIGGER IF NOT EXISTS chunks_revision_delete AFTER DELETE ON chunks
        BEGIN
            INSERT INTO meta(key, value) VALUES ('chunks_revision', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;
        END;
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
        CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            meta_json TEXT,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_files (
            chat_id TEXT NOT NULL,
            path TEXT NOT NULL,
            attached_at REAL NOT NULL,
            PRIMARY KEY (chat_id, path)
        );
        CREATE INDEX IF NOT EXISTS idx_chat_messages_chat ON chat_messages(chat_id, id);
        CREATE INDEX IF NOT EXISTS idx_chat_files_path ON chat_files(path);
        """
    )
    _ensure_columns(
        conn,
        "files",
        {
            "source_uid": "TEXT",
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
            "phash": "TEXT",
        },
    )
    conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_files_source_uid ON files(source_uid) WHERE source_uid IS NOT NULL')
    _ensure_columns(conn, "chunks", {"city": "TEXT", "roles": "TEXT"})
    _ensure_columns(
        conn,
        "jobs",
        {
            "progress_json": "TEXT",
            "checkpoint_json": "TEXT",
            "log_json": "TEXT",
        },
    )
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


def _ensure_source_identity(conn,path,*,new=False):
    row=conn.execute('SELECT source_uid FROM files WHERE path=?',(path,)).fetchone()
    if row is not None and not row['source_uid']:
        uid=uuid.uuid4().hex if new else legacy_source_id(path)
        conn.execute('UPDATE files SET source_uid=? WHERE path=?',(uid,path))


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
        existed=conn.execute('SELECT 1 FROM files WHERE path=?',(payload['path'],)).fetchone() is not None
        conn.execute("DELETE FROM chunks WHERE path = ?", (payload["path"],))
        _fts_delete_path(conn, payload["path"])
        conn.execute(
            """
            INSERT INTO files(
                path, name, kind, fingerprint, captured_at, time_source, country, city, language, roles,
                place_source, lat, lon, chars, ocr_used, warning, preview, content_hash, enrichment_json, device, duration,
                clip_vector, size, mtime_ns, inode, status, category, phash
            )
            VALUES (
                :path, :name, :kind, :fingerprint, :captured_at, :time_source, :country, :city, :language, :roles,
                :place_source, :lat, :lon, :chars, :ocr_used, :warning, :preview, :content_hash, :enrichment_json, :device, :duration,
                :clip_vector, :size, :mtime_ns, :inode, :status, :category, :phash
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
                category=excluded.category,
                phash=excluded.phash
            """,
            {**payload, "phash": payload.get("phash")},
        )
        conn.executemany(
            """
            INSERT INTO chunks(path, ordinal, text, kind, captured_at, country, city, roles, vector)
            VALUES (:path, :ordinal, :text, :kind, :captured_at, :country, :city, :roles, :vector)
            """,
            chunks,
        )
        _fts_insert_chunks(conn, payload, chunks)
        _ensure_source_identity(conn,payload['path'],new=not existed)
        conn.commit()


def upsert(record: dict, chunks: list[dict]) -> None:
    """Public store contract alias for replace_file."""
    replace_file(record, chunks)


def register_stub(record: dict) -> None:
    """Insert/update filesystem metadata without wiping existing chunks."""
    payload = {
        "path": record["path"],
        "name": record.get("name") or Path(record["path"]).name,
        "kind": record.get("kind") or "other",
        "fingerprint": record.get("fingerprint"),
        "captured_at": record.get("captured_at"),
        "time_source": record.get("time_source"),
        "country": record.get("country"),
        "city": record.get("city"),
        "language": record.get("language"),
        "roles": record.get("roles"),
        "place_source": record.get("place_source"),
        "lat": record.get("lat"),
        "lon": record.get("lon"),
        "chars": record.get("chars") or 0,
        "ocr_used": record.get("ocr_used") or 0,
        "warning": record.get("warning") or "",
        "preview": record.get("preview") or "",
        "content_hash": record.get("content_hash"),
        "enrichment_json": record.get("enrichment_json"),
        "device": record.get("device"),
        "duration": record.get("duration"),
        "clip_vector": record.get("clip_vector"),
        "size": record.get("size"),
        "mtime_ns": record.get("mtime_ns"),
        "inode": record.get("inode"),
        "status": record.get("status") or "discovered",
        "category": record.get("category"),
    }
    with connect() as conn:
        existing = conn.execute(
            "SELECT path, fingerprint, status FROM files WHERE path = ?",
            (payload["path"],),
        ).fetchone()
        if existing and existing["fingerprint"] and existing["status"] not in {
            "discovered",
            "error",
            "missing",
            "metadata_only",
        }:
            # Keep richer indexed row; only refresh size/mtime/status when stubbing.
            conn.execute(
                """
                UPDATE files SET size = COALESCE(?, size), mtime_ns = COALESCE(?, mtime_ns),
                    inode = COALESCE(?, inode), name = COALESCE(?, name)
                WHERE path = ?
                """,
                (payload["size"], payload["mtime_ns"], payload["inode"], payload["name"], payload["path"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO files(
                    path, name, kind, fingerprint, captured_at, time_source, country, city, language, roles,
                    place_source, lat, lon, chars, ocr_used, warning, preview, content_hash, enrichment_json,
                    device, duration, clip_vector, size, mtime_ns, inode, status, category
                )
                VALUES (
                    :path, :name, :kind, :fingerprint, :captured_at, :time_source, :country, :city, :language, :roles,
                    :place_source, :lat, :lon, :chars, :ocr_used, :warning, :preview, :content_hash, :enrichment_json,
                    :device, :duration, :clip_vector, :size, :mtime_ns, :inode, :status, :category
                )
                ON CONFLICT(path) DO UPDATE SET
                    name=excluded.name,
                    kind=excluded.kind,
                    warning=excluded.warning,
                    preview=COALESCE(excluded.preview, files.preview),
                    size=excluded.size,
                    mtime_ns=excluded.mtime_ns,
                    inode=excluded.inode,
                    status=excluded.status,
                    category=COALESCE(excluded.category, files.category)
                """,
                payload,
            )
        _ensure_source_identity(conn,payload['path'],new=existing is None)
        conn.commit()


def record_file_error(path: str, reason: str) -> None:
    with connect() as conn:
        conn.execute(
            """
            UPDATE files SET status = 'error', warning = ?
            WHERE path = ?
            """,
            (reason[:2000], path),
        )
        # Ensure a row exists even if register never ran.
        if conn.total_changes == 0:
            name = Path(path).name
            conn.execute(
                """
                INSERT INTO files(path, name, kind, status, warning, preview)
                VALUES (?, ?, 'other', 'error', ?, ?)
                """,
                (path, name, reason[:2000], reason[:280]),
            )
        conn.commit()


def mark_file_status(path: str, status: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE files SET status = ? WHERE path = ?", (status, path))
        conn.commit()


def soft_delete_file(path: str, *, reason: str = "confirmed absent") -> None:
    """Soft-mark an indexed file missing; never remove the originals on disk."""
    note = (reason or "confirmed absent")[:500]
    with connect() as conn:
        conn.execute(
            """
            UPDATE files
            SET status = 'missing',
                warning = ?,
                preview = COALESCE(preview, ?)
            WHERE path = ?
            """,
            (note, f"missing · {note}", path),
        )
        conn.commit()


def requeue_interrupted_jobs() -> int:
    """After crash/restart: running jobs become pending again.

    When a checkpoint has last_path, merge it into payload as resume_after so
    the next run can continue the folder walk.
    """
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, payload_json, checkpoint_json FROM jobs WHERE state = 'running'"
        ).fetchall()
        for row in rows:
            payload = {}
            checkpoint = {}
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                payload = {}
            try:
                checkpoint = json.loads(row["checkpoint_json"] or "{}")
            except json.JSONDecodeError:
                checkpoint = {}
            last = checkpoint.get("last_path") or checkpoint.get("resume_after")
            if last and not payload.get("resume_after"):
                payload["resume_after"] = last
                conn.execute(
                    "UPDATE jobs SET payload_json = ? WHERE id = ?",
                    (json.dumps(payload, ensure_ascii=False), row["id"]),
                )
        cur = conn.execute(
            """
            UPDATE jobs SET state = 'pending', error = COALESCE(error, 'interrupted'),
                updated_at = ?
            WHERE state = 'running'
            """,
            (time.time(),),
        )
        conn.commit()
        return int(cur.rowcount or 0)


def get_job(job_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            """
            SELECT id, type, payload_json, state, attempts, error, created_at, updated_at,
                   progress_json, checkpoint_json, log_json
            FROM jobs WHERE id = ?
            """,
            (job_id,),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    for key, dest in (
        ("payload_json", "payload"),
        ("progress_json", "progress"),
        ("checkpoint_json", "checkpoint"),
        ("log_json", "log"),
    ):
        raw = item.pop(key, None)
        try:
            item[dest] = json.loads(raw or ("[]" if dest == "log" else "{}"))
        except json.JSONDecodeError:
            item[dest] = [] if dest == "log" else {}
    return item


def move_file_path(old_path: str, new_path: str, *, name: str | None = None) -> bool:
    """Relocate an indexed row when content_hash matches a moved file."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM files WHERE path = ?", (old_path,)).fetchone()
        if not row:
            return False
        uid=row['source_uid'] or legacy_source_id(old_path)
        new_name = name or Path(new_path).name
        chunk_rows = conn.execute(
            "SELECT ordinal, text, kind, captured_at, country, city, roles, vector FROM chunks WHERE path = ?",
            (old_path,),
        ).fetchall()
        conn.execute(
            "UPDATE files SET path = ?, name = ?, source_uid = ?, status = 'active' WHERE path = ?",
            (new_path, new_name, uid, old_path),
        )
        conn.execute("UPDATE chunks SET path = ? WHERE path = ?", (new_path, old_path))
        conn.execute('INSERT OR IGNORE INTO chat_files(chat_id,path,attached_at) SELECT chat_id,?,attached_at FROM chat_files WHERE path=?', (new_path, old_path))
        conn.execute('DELETE FROM chat_files WHERE path=?', (old_path,))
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


def list_files(chat_id: str | None = None) -> list[dict]:
    with connect() as conn:
        if chat_id:
            rows = conn.execute(
                """
                SELECT f.path, f.source_uid, f.name, f.kind, f.captured_at, f.time_source, f.country, f.city, f.language, f.roles,
                       f.place_source, f.lat, f.lon, f.chars, f.ocr_used, f.warning, f.preview, f.content_hash,
                       f.enrichment_json, f.device, f.duration, f.size, f.mtime_ns, f.status, f.category
                FROM files f
                INNER JOIN chat_files cf ON cf.path = f.path
                WHERE cf.chat_id = ?
                  AND COALESCE(f.status, 'active') != 'missing'
                ORDER BY f.name
                """,
                (chat_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT path, source_uid, name, kind, captured_at, time_source, country, city, language, roles,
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


def files_by_phash(phash: str, *, max_distance: int = 5, exclude_path: str | None = None) -> list[str]:
    """Near-duplicate image paths by perceptual hash (Hamming distance)."""
    if not phash:
        return []
    from local_rag.hashing import hamming_distance_hex

    with connect() as conn:
        rows = conn.execute(
            "SELECT path, phash FROM files WHERE phash IS NOT NULL AND phash != ''"
        ).fetchall()
    out = []
    for row in rows:
        other = row["path"]
        if exclude_path and other == exclude_path:
            continue
        if hamming_distance_hex(phash, row["phash"] or "") <= max_distance:
            out.append(other)
    return out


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


def _query_token_matches(text: str, pattern) -> set[str]:
    """Only intersections are used by the ranker; avoid tokenizing unrelated words."""
    return set(pattern.findall((text or '').lower())) if pattern is not None else set()


@timed('legacy_lookup_and_ranking')
def search(
    query: str,
    query_vec: np.ndarray | None,
    k: int = 8,
    kind: str | None = None,
    country: str | None = None,
    year: str | None = None,
    city: str | None = None,
    trip_hints: dict | None = None,
    allowed_paths: set[str] | None = None,
    _snapshot_rows=None,
) -> list[dict]:
    if _snapshot_rows is None:
        with connect() as conn:
            rows=conn.execute("SELECT id, path, ordinal, text, kind, captured_at, country, city, roles, vector FROM chunks").fetchall()
    else:
        # The caller's immutable revision-keyed snapshot already supplied these rows.
        # Scope/metadata checks below still apply; no model argument reaches this input.
        rows=_snapshot_rows
    if not rows:
        return []
    hints = trip_hints or {}
    effective_country = country or hints.get("country")
    effective_year = year or hints.get("year")
    effective_city = city or hints.get("city")
    query_terms = _query_terms(query)
    token_pattern = re.compile(r'(?<![a-z0-9])(?:' + '|'.join(re.escape(term) for term in sorted(query_terms,key=lambda value:(-len(value),value))) + r')(?![a-z0-9])') if query_terms else None
    distinctive = {term for term in query_terms if term not in PLACEISH}
    path_cache = {}
    scored = []
    qvec = query_vec.astype(np.float32) if query_vec is not None else None
    for row in rows:
        if allowed_paths is not None and row["path"] not in allowed_paths:
            continue
        if kind and row["kind"] != kind:
            continue
        if country and (row["country"] or "").lower() != country.lower():
            continue
        if year and not (row["captured_at"] or "").startswith(str(year)):
            continue
        blob = row["vector"]
        cosine = 0.0
        if blob and qvec is not None:
            try:
                vector = np.frombuffer(blob, dtype=np.float32)
            except (ValueError, TypeError):
                vector = np.zeros(0, dtype=np.float32)
            if vector.shape == qvec.shape and np.isfinite(vector).all():
                cosine = float(vector @ qvec)
        if row["path"] not in path_cache:
            path_name = Path(row["path"]).name.lower()
            path_cache[row["path"]] = (path_name, _tokens(path_name))
        path_name, path_terms = path_cache[row["path"]]
        text_terms = _query_token_matches(row["text"], token_pattern)
        terms = text_terms | path_terms
        overlap = (len(query_terms & terms) / len(query_terms)) if query_terms else 0.0
        # Rare content words (eder, displacement) matter more than place names in the filename.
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
    if qvec is None:
        # A missing model has no cosine score. Require actual lexical evidence
        # rather than applying the semantic confidence floor to every result.
        return [hit for hit in hits if hit["overlap"] >= 0.6][:k]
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
    """Build a safe FTS5 MATCH string from free text.

    Supports quoted phrases and email-like identifiers (keeps @ . _).
    """
    raw = query or ""
    parts: list[str] = []
    # Quoted phrases → FTS phrase queries.
    for phrase in re.findall(r'"([^"]{2,80})"|“([^”]{2,80})”', raw):
        text = (phrase[0] or phrase[1]).strip()
        if text:
            safe = text.replace('"', " ")
            parts.append(f'"{safe}"')
    # Emails / dotted identifiers.
    for email in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw):
        parts.append(f'"{email}"')
    # Remaining tokens.
    stripped = re.sub(r'"[^"]+"|“[^”]+”', " ", raw)
    stripped = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", " ", stripped)
    terms = re.findall(r"[A-Za-z0-9_]{2,}", stripped)
    for term in terms[:12]:
        parts.append(f'"{term}"')
    # Deduplicate while preserving order.
    seen = set()
    cleaned = []
    for part in parts:
        if part in seen:
            continue
        seen.add(part)
        cleaned.append(part)
    return " OR ".join(cleaned[:16])


@timed('keyword_database_lookup')
def fts_search(query: str, k: int = 30, allowed_paths: set[str] | None = None) -> list[dict]:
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
                (match, max(k * 4, 80) if allowed_paths is not None else k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    hits = []
    seen = set()
    for row in rows:
        path = row["path"]
        if allowed_paths is not None and path not in allowed_paths:
            continue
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
            SELECT id, type, payload_json, state, attempts, error, created_at, updated_at,
                   progress_json, checkpoint_json, log_json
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
    for key, dest in (
        ("payload_json", "payload"),
        ("progress_json", "progress"),
        ("checkpoint_json", "checkpoint"),
        ("log_json", "log"),
    ):
        raw = item.pop(key, None)
        try:
            item[dest] = json.loads(raw or ("[]" if dest == "log" else "{}"))
        except json.JSONDecodeError:
            item[dest] = [] if dest == "log" else {}
    return item


def update_job(
    job_id: int,
    *,
    state: str | None = None,
    error: str | None = None,
    bump_attempts: bool = False,
    progress: dict | None = None,
    checkpoint: dict | None = None,
    log_tail: list[str] | None = None,
) -> None:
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
        if progress is not None:
            fields.append("progress_json = ?")
            values.append(json.dumps(progress, ensure_ascii=False))
        if checkpoint is not None:
            fields.append("checkpoint_json = ?")
            values.append(json.dumps(checkpoint, ensure_ascii=False))
        if log_tail is not None:
            fields.append("log_json = ?")
            values.append(json.dumps(log_tail[-100:], ensure_ascii=False))
        values.append(job_id)
        conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", values)
        conn.commit()


def list_jobs(limit: int = 50) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, type, payload_json, state, attempts, error, created_at, updated_at,
                   progress_json, checkpoint_json, log_json
            FROM jobs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        for key, dest in (
            ("payload_json", "payload"),
            ("progress_json", "progress"),
            ("checkpoint_json", "checkpoint"),
            ("log_json", "log"),
        ):
            raw = item.pop(key, None)
            try:
                item[dest] = json.loads(raw or ("[]" if dest == "log" else "{}"))
            except json.JSONDecodeError:
                item[dest] = [] if dest == "log" else {}
        out.append(item)
    return out


# --- Multi-chat shelves -------------------------------------------------------


def list_chats(limit: int = 200) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   (SELECT COUNT(*) FROM chat_files cf WHERE cf.chat_id = c.id) AS file_count,
                   (SELECT COUNT(*) FROM chat_messages cm WHERE cm.chat_id = c.id) AS message_count
            FROM chats c
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_chat(chat_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM chats WHERE id = ?",
            (chat_id,),
        ).fetchone()
    return dict(row) if row else None


def _unique_chat_title(conn, title: str, *, exclude_id: str | None = None) -> str:
    """Avoid duplicate sidebar names: 'School', 'School (2)', …"""
    base = (title or "New chat").strip()[:120] or "New chat"
    candidate = base
    n = 2
    while True:
        sql = "SELECT 1 FROM chats WHERE title = ?"
        args: list = [candidate]
        if exclude_id:
            sql += " AND id != ?"
            args.append(exclude_id)
        if not conn.execute(sql, args).fetchone():
            return candidate
        suffix = f" ({n})"
        candidate = (base[: max(1, 120 - len(suffix))] + suffix)
        n += 1
        if n > 500:
            return f"{base[:100]} ({uuid.uuid4().hex[:6]})"


def create_chat(title: str | None = None, chat_id: str | None = None) -> dict:
    cid = chat_id or str(uuid.uuid4())
    now = time.time()
    with connect() as conn:
        label = _unique_chat_title(conn, title or "New chat")
        conn.execute(
            "INSERT INTO chats(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, label, now, now),
        )
        conn.commit()
    return {"id": cid, "title": label, "created_at": now, "updated_at": now, "file_count": 0, "message_count": 0}


def rename_chat(chat_id: str, title: str) -> dict | None:
    label = (title or "").strip()
    if not label:
        return get_chat(chat_id)
    with connect() as conn:
        label = _unique_chat_title(conn, label, exclude_id=chat_id)
        conn.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
            (label, time.time(), chat_id),
        )
        conn.commit()
    return get_chat(chat_id)


def touch_chat(chat_id: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (time.time(), chat_id))
        conn.commit()


def delete_chat(chat_id: str) -> bool:
    with connect() as conn:
        exists = conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not exists:
            return False
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chat_files WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()
    return True


def list_chat_messages(chat_id: str, limit: int = 500) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, chat_id, role, content, meta_json, created_at
            FROM chat_messages
            WHERE chat_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["meta"] = json.loads(item.pop("meta_json") or "{}")
        except json.JSONDecodeError:
            item["meta"] = {}
            item.pop("meta_json", None)
        else:
            item.pop("meta_json", None)
        out.append(item)
    return out


def append_chat_message(
    chat_id: str,
    role: str,
    content: str,
    meta: dict | None = None,
) -> dict:
    now = time.time()
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO chat_messages(chat_id, role, content, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (chat_id, role, content, json.dumps(meta or {}, ensure_ascii=False), now),
        )
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        # Auto-title from first user message when still "New chat".
        if role == "user":
            row = conn.execute("SELECT title FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row and (row["title"] or "").strip().lower() in {"new chat", "chat", ""}:
                raw = (content or "").strip().split("\n")[0][:60] or "New chat"
                title = _unique_chat_title(conn, raw, exclude_id=chat_id)
                conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))
        conn.commit()
        mid = int(cur.lastrowid)
    return {
        "id": mid,
        "chat_id": chat_id,
        "role": role,
        "content": content,
        "meta": meta or {},
        "created_at": now,
    }


def list_chat_paths(chat_id: str) -> list[str]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT path FROM chat_files WHERE chat_id = ? ORDER BY attached_at DESC",
            (chat_id,),
        ).fetchall()
    return [row["path"] for row in rows]


def attach_paths(chat_id: str, paths: list[str]) -> int:
    if not paths:
        return 0
    now = time.time()
    added = 0
    with connect() as conn:
        if not conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone():
            return 0
        for path in paths:
            p = str(path).strip()
            if not p:
                continue
            cur = conn.execute(
                """
                INSERT INTO chat_files(chat_id, path, attached_at)
                VALUES (?, ?, ?)
                ON CONFLICT(chat_id, path) DO NOTHING
                """,
                (chat_id, p, now),
            )
            added += int(cur.rowcount or 0)
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        conn.commit()
    return added


def detach_path(chat_id: str, path: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "DELETE FROM chat_files WHERE chat_id = ? AND path = ?",
            (chat_id, path),
        )
        if cur.rowcount:
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (time.time(), chat_id))
        conn.commit()
        return bool(cur.rowcount)


def ensure_chats_migrated() -> dict:
    """Create a default chat and one-time attach all indexed files if needed."""
    with connect() as conn:
        flag = conn.execute(
            "SELECT value FROM meta WHERE key = 'chats_migrated_v1'"
        ).fetchone()
        chat_n = int(conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0])
        now = time.time()
        attached = 0
        if chat_n == 0:
            cid = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO chats(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, "My files", now, now),
            )
            created = True
        else:
            cid = conn.execute(
                "SELECT id FROM chats ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()["id"]
            created = False

        if not flag:
            paths = [
                r["path"]
                for r in conn.execute(
                    "SELECT path FROM files WHERE COALESCE(status, 'active') != 'missing'"
                ).fetchall()
            ]
            for path in paths:
                conn.execute(
                    """
                    INSERT INTO chat_files(chat_id, path, attached_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(chat_id, path) DO NOTHING
                    """,
                    (cid, path, now),
                )
            attached = len(paths)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('chats_migrated_v1', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
        conn.commit()
        return {
            "migrated": bool(created or not flag),
            "default_chat_id": cid,
            "attached": attached,
        }



def index_model_versions() -> dict:
    """Report embedding model id and schema version recorded in SQLite meta."""
    conn = connect()
    try:
        rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
    finally:
        conn.close()
    embed = rows.get("model") or rows.get("embed_model") or MODEL_ID
    schema = rows.get("schema_version") or "3"
    if "schema_version" not in rows:
        conn = connect()
        try:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (schema,),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "embed_model": embed,
        "schema_version": schema,
        "meta": {k: rows[k] for k in sorted(rows) if k in {"model", "embed_model", "schema_version", "chats_migrated_v1"}},
    }
