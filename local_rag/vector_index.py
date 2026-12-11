"""In-memory dense index: one matrix load, fast matmul (FAISS when available)."""

from __future__ import annotations

from local_rag.performance import timed

import threading
import json
from dataclasses import dataclass

import numpy as np

from local_rag import store

_lock = threading.Lock()
_lexical_lock = threading.Lock()
_cache: "DenseIndex | None" = None
_cache_key: tuple | None = None

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except Exception:
    faiss = None  # type: ignore
    _HAS_FAISS = False


@dataclass
class DenseIndex:
    ids: list[str]
    rows: list  # sqlite Row-like dicts
    matrix: np.ndarray  # (n, d) L2-normalized float32
    faiss_index: object | None = None
    lexical_cache: tuple | None = None

    def lexical_index(self, rows, allowed_paths=None):
        """Reuse query-independent tokenization; retain only one scope per snapshot."""
        from pathlib import Path
        from local_rag.lexical import BM25Index, LexDoc

        scope = frozenset(allowed_paths) if allowed_paths is not None else None
        with _lexical_lock:
            if self.lexical_cache is not None and self.lexical_cache[0] == scope:
                return self.lexical_cache[1]
            index = BM25Index()
            index.build([
                LexDoc(doc_id=f"doc:{row['id']}", text=f"{Path(row['path']).name}\n{row['text'] or ''}", meta={})
                for row in rows
            ])
            self.lexical_cache = (scope, index)
            return index

    @timed('semantic_retrieval')
    def scores(self, qvec: np.ndarray, top_n: int | None = None) -> list[tuple[str, float]]:
        if self.matrix.size == 0:
            return []
        q = qvec.astype(np.float32).reshape(-1)
        if self.faiss_index is not None and top_n is not None:
            n = min(top_n, len(self.ids))
            sims, idxs = self.faiss_index.search(q.reshape(1, -1), n)
            out = []
            for score, idx in zip(sims[0], idxs[0]):
                if idx < 0:
                    continue
                out.append((self.ids[int(idx)], float(score)))
            return out
        sims = self.matrix @ q
        if top_n is None or top_n >= len(sims):
            order = np.argsort(-sims)
        else:
            # partial top-k without full sort when n is large
            n = min(top_n, len(sims))
            part = np.argpartition(-sims, n - 1)[:n]
            order = part[np.argsort(-sims[part])]
        return [(self.ids[int(i)], float(sims[int(i)])) for i in order]


def _key() -> tuple:
    with store.connect() as conn:
        database = conn.execute("PRAGMA database_list").fetchone()["file"]
        row = conn.execute("SELECT value FROM meta WHERE key='chunks_revision'").fetchone()
    return (database, int(row["value"]) if row else 0)


def invalidate() -> None:
    global _cache, _cache_key
    with _lock:
        _cache = None
        _cache_key = None


@timed('vector_index_load')
def get_index(*, force: bool = False, allowed_paths: set[str] | None = None) -> DenseIndex:
    global _cache, _cache_key
    scope=frozenset(allowed_paths) if allowed_paths is not None else None
    key=(*_key(),scope)
    with _lock:
        if not force and _cache is not None and _cache_key == key:
            return _cache
        with store.connect() as conn:
            query="SELECT c.id,c.path,c.ordinal,c.text,c.kind,c.captured_at,c.country,c.city,c.roles,c.vector,f.source_uid FROM chunks c LEFT JOIN files f ON f.path=c.path"
            rows=conn.execute(query+(" WHERE c.path IN (SELECT value FROM json_each(?))" if scope is not None else ''),
                              (json.dumps(sorted(scope)),) if scope is not None else ()).fetchall()
        ids: list[str] = []
        kept = []
        vectors = []
        for row in rows:
            blob = row["vector"]
            if not blob:
                continue
            try:
                vec = np.frombuffer(blob, dtype=np.float32)
            except (ValueError, TypeError):
                continue
            if vec.size == 0 or not np.isfinite(vec).all():
                continue
            ids.append(f"doc:{row['id']}")
            kept.append(row)
            vectors.append(vec)
        # Mixed embedding generations cannot form one matrix. Keep every row
        # lexical-searchable rather than letting a partial migration break chat.
        if vectors and len({vec.size for vec in vectors}) > 1:
            ids, vectors = [], []
        if vectors:
            matrix = np.vstack(vectors).astype(np.float32)
            # embeddings are already normalized at write time; re-normalize cheaply
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-9, None)
            matrix = matrix / norms
        else:
            matrix = np.zeros((0, 384), dtype=np.float32)

        faiss_index = None
        if _HAS_FAISS and matrix.shape[0] >= 32:
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            faiss_index = index

        # Lexical consumers need every chunk, including failed/pending embeddings.
        _cache = DenseIndex(ids=ids, rows=rows, matrix=matrix, faiss_index=faiss_index)
        _cache_key = key
        return _cache
