"""In-memory dense index: one matrix load, fast matmul (FAISS when available)."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from local_rag import store

_lock = threading.Lock()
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
        n = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
        tip = conn.execute("SELECT MAX(id) AS m FROM chunks").fetchone()["m"]
    return (int(n or 0), int(tip or 0))


def invalidate() -> None:
    global _cache, _cache_key
    with _lock:
        _cache = None
        _cache_key = None


def get_index(*, force: bool = False) -> DenseIndex:
    global _cache, _cache_key
    key = _key()
    with _lock:
        if not force and _cache is not None and _cache_key == key:
            return _cache
        with store.connect() as conn:
            rows = conn.execute(
                "SELECT id, path, ordinal, text, kind, captured_at, country, city, roles, vector FROM chunks"
            ).fetchall()
        ids: list[str] = []
        kept = []
        vectors = []
        for row in rows:
            blob = row["vector"]
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.size == 0:
                continue
            ids.append(f"doc:{row['id']}")
            kept.append(row)
            vectors.append(vec)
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

        _cache = DenseIndex(ids=ids, rows=kept, matrix=matrix, faiss_index=faiss_index)
        _cache_key = key
        return _cache
