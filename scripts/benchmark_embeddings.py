#!/usr/bin/env python3
"""Cold/warm MiniLM vs Qwen3-Embedding on realistic EN/Amharic queries."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


QUERIES = [
    "photos from my Italy trip",
    "hotel receipt florence total",
    "find the invoice for WMACCESS",
    "where is my passport scan",
    "vedio from last summer",  # intentional typo
    "የጉዞ ፎቶዎች",  # trip photos (Amharic)
    "የኢትዮጵያ ፓስፖርት",  # Ethiopian passport
    "show me files about invoice money",
]


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def bench_backend(name: str, embed_fn, queries: list[str]) -> dict:
    # Cold
    t0 = time.perf_counter()
    _ = embed_fn(queries[:1])
    cold = time.perf_counter() - t0
    rss_after_cold = _rss_mb()
    # Warm batch
    t1 = time.perf_counter()
    vecs = embed_fn(queries)
    warm = time.perf_counter() - t1
    import numpy as np

    # Simple retrieval sanity: first query vs all as "docs"
    q = vecs[0]
    docs = vecs[1:]
    scores = docs @ q
    order = list(np.argsort(-scores))
    return {
        "backend": name,
        "dim": int(vecs.shape[1]),
        "cold_s": round(cold, 3),
        "warm_batch_s": round(warm, 3),
        "per_query_warm_s": round(warm / max(len(queries), 1), 4),
        "rss_mb_after_cold": None if rss_after_cold is None else round(rss_after_cold, 1),
        "top_neighbors_of_q0": [queries[i + 1] for i in order[:3]],
    }


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from local_rag.models.registry import release_all

    results = []

    # MiniLM
    os.environ["SHELF_EMBED_BACKEND"] = "minilm"
    os.environ.pop("SHELF_USE_QWEN_EMBED", None)
    from local_rag import embedder

    def minilm(texts):
        return embedder.embed_texts(texts)

    results.append(bench_backend("minilm_onnx", minilm, QUERIES))
    release_all()

    # Qwen
    os.environ["SHELF_USE_QWEN_EMBED"] = "1"
    os.environ["SHELF_EMBED_BACKEND"] = "qwen"
    from local_rag.models.qwen_embed import embed_texts_qwen

    def qwen(texts):
        out = embed_texts_qwen(texts, batch_size=4)
        if out is None:
            raise RuntimeError("qwen embed unavailable")
        return out

    results.append(bench_backend("qwen3_embedding", qwen, QUERIES))
    release_all()

    out_path = ROOT / "data" / "bench_embeddings.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"queries": QUERIES, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
