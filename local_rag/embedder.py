"""ONNX MiniLM embeddings (onnxruntime) — no torch at runtime.

Prefers models/all-MiniLM-L6-v2-onnx (INT8 when present). Same mean-pool +
L2-normalize vectors as the old torch path, so existing indexes stay valid.
"""

from __future__ import annotations

from local_rag.performance import timed

import json
import os
import threading
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from local_rag.settings import MODEL_ID, resolve_embed_model, resolve_onnx_dir

_lock = threading.Lock()
_tokenizer = None
_session = None
_input_ids_name = "input_ids"
_attention_name = "attention_mask"
_max_length = 256
# Warm interactive search: cache identical query vectors (bounded).
_query_cache: dict[str, np.ndarray] = {}
_QUERY_CACHE_MAX = 64

def _pick_onnx(folder: Path) -> Path:
    """Prefer FP32 for retrieval quality; INT8 when SHELF_EMBED_QUANT=1."""
    want_int8 = os.environ.get("SHELF_EMBED_QUANT", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    meta_preferred = None
    meta = folder / "onnx_meta.json"
    if meta.is_file():
        try:
            meta_preferred = json.loads(meta.read_text(encoding="utf-8")).get("onnx")
        except Exception:
            meta_preferred = None
    order = (
        ("model.int8.onnx", meta_preferred, "model.onnx")
        if want_int8
        else (meta_preferred, "model.onnx", "model.int8.onnx")
    )
    for name in order:
        if not name:
            continue
        path = folder / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No ONNX model in {folder}")


def _session_options():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Keep CPU busy without oversubscribing tiny laptops.
    cpus = os.cpu_count() or 4
    opts.intra_op_num_threads = max(1, min(4, cpus))
    opts.inter_op_num_threads = 1
    return opts


def _load():
    global _tokenizer, _session, _input_ids_name, _attention_name, _max_length
    if _session is not None:
        return _tokenizer, _session
    with _lock:
        if _session is not None:
            return _tokenizer, _session

        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = resolve_onnx_dir()
        if folder is None:
            # Allow LOCAL_RAG_EMBED_MODEL pointing at an ONNX folder.
            source = Path(resolve_embed_model())
            if source.is_dir() and (
                (source / "model.int8.onnx").is_file() or (source / "model.onnx").is_file()
            ):
                folder = source
            else:
                raise FileNotFoundError(
                    "ONNX MiniLM missing. Run: python scripts/export_minilm_onnx.py "
                    "(or scripts/vendor_minilm_onnx.sh)"
                )

        tok_path = folder / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json missing in {folder}")
        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        tokenizer.enable_truncation(max_length=_max_length)

        onnx_path = _pick_onnx(folder)
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=_session_options(),
            providers=["CPUExecutionProvider"],
        )
        inputs = {i.name for i in session.get_inputs()}
        _input_ids_name = "input_ids" if "input_ids" in inputs else next(iter(inputs))
        _attention_name = (
            "attention_mask" if "attention_mask" in inputs else "attention_mask"
        )

        _tokenizer = tokenizer
        _session = session
    return _tokenizer, _session


def _encode_batch(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tokenizer, _ = _load()
    encoded = tokenizer.encode_batch(texts)
    max_len = max(len(e.ids) for e in encoded) if encoded else 0
    max_len = max(max_len, 1)
    ids = np.zeros((len(encoded), max_len), dtype=np.int64)
    mask = np.zeros((len(encoded), max_len), dtype=np.int64)
    for i, e in enumerate(encoded):
        n = len(e.ids)
        ids[i, :n] = e.ids
        mask[i, :n] = e.attention_mask
    return ids, mask


def _want_qwen() -> bool:
    from local_rag.settings import EMBED_BACKEND

    if EMBED_BACKEND in {"qwen", "qwen3", "qwen3_embedding"}:
        return True
    if EMBED_BACKEND in {"minilm", "onnx", "legacy"}:
        return False
    # auto: Qwen only when explicitly allowed and cached — keeps existing 384-d indexes valid.
    return os.environ.get("SHELF_USE_QWEN_EMBED", "0") == "1"


def active_embedding_backend() -> str:
    if _want_qwen():
        try:
            from local_rag.models.qwen_embed import qwen_embed_available

            if qwen_embed_available():
                return "qwen3_embedding"
        except Exception:
            pass
    return "minilm_onnx"


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        dim = 1024 if active_embedding_backend() == "qwen3_embedding" else 384
        return np.zeros((0, dim), dtype=np.float32)
    if active_embedding_backend() == "qwen3_embedding":
        from local_rag.models.qwen_embed import embed_texts_qwen

        arr = embed_texts_qwen(texts, batch_size=min(batch_size, 8))
        if arr is not None:
            return arr
        # Fall through to MiniLM so search never hard-fails.
    _, session = _load()
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        ids, mask = _encode_batch(batch)
        out = session.run(
            None,
            {_input_ids_name: ids, _attention_name: mask},
        )[0]
        vectors.append(np.asarray(out, dtype=np.float32))
    return np.concatenate(vectors, axis=0)


@timed('query_embedding')
def embed_query(text: str) -> np.ndarray:
    key = (text or "").strip()
    cached = _query_cache.get(key)
    if cached is not None:
        return cached.copy()
    vec = embed_texts([text])[0]
    if len(_query_cache) >= _QUERY_CACHE_MAX:
        # Drop an arbitrary old entry (FIFO-ish via insertion order on 3.7+).
        _query_cache.pop(next(iter(_query_cache)), None)
    _query_cache[key] = vec
    return vec.copy()


def warm() -> None:
    """Load ONNX + tokenizer once so the first user query is not cold."""
    _load()
    embed_texts(["warm-up"])


# Re-export for callers that inspect the active id.
__all__ = ["embed_texts", "embed_query", "warm", "MODEL_ID", "active_embedding_backend"]