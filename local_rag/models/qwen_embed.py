"""Qwen3-Embedding-0.6B for multilingual retrieval (lazy, exclusive).

Falls back to ONNX MiniLM via local_rag.embedder when unavailable so offline
search always works. New indexes should record embedding_model in metadata
when Qwen vectors are used (dimension differs from MiniLM).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.qwen_embed")

HF_ID = os.environ.get("SHELF_QWEN_EMBED_ID", "Qwen/Qwen3-Embedding-0.6B")
DIM = 1024  # Qwen3-Embedding-0.6B default


def _build() -> Any:
    import torch
    from transformers import AutoModel, AutoTokenizer

    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    tokenizer = AutoTokenizer.from_pretrained(HF_ID, local_files_only=local_only, trust_remote_code=True)
    model = AutoModel.from_pretrained(HF_ID, local_files_only=local_only, trust_remote_code=True)
    model.eval()
    model.to("cpu")
    return {"tokenizer": tokenizer, "model": model, "torch": torch}


def _unload(bundle: Any) -> None:
    del bundle


register_loader("qwen3_embedding", _build, _unload)


def qwen_embed_available() -> bool:
    if os.environ.get("SHELF_ENABLE_QWEN_EMBED", "1") != "1":
        return False
    # Prefer local cache presence so we don't block on network.
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(HF_ID, "config.json")
        if path and path is not None and str(path) != "None":
            return True
    except Exception:
        pass
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(HF_ID, local_files_only=True, trust_remote_code=True)
        return True
    except Exception:
        return os.environ.get("SHELF_ALLOW_QWEN_EMBED_DOWNLOAD", "1") == "1"


def download_if_needed() -> tuple[bool, str]:
    ok, reason = can_afford_download("qwen3_embedding")
    if not ok:
        return False, reason
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_ID, local_files_only=False)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _mean_pool(last_hidden: Any, attention_mask: Any, torch: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def embed_texts_qwen(texts: list[str], batch_size: int = 8) -> np.ndarray | None:
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    if not qwen_embed_available():
        return None
    try:
        with hold_model("qwen3_embedding", exclusive=True) as bundle:
            tokenizer = bundle["tokenizer"]
            model = bundle["model"]
            torch = bundle["torch"]
            vectors: list[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    out = model(**encoded)
                    pooled = _mean_pool(out.last_hidden_state, encoded["attention_mask"], torch)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy().astype(np.float32))
            return np.vstack(vectors)
    except Exception as exc:  # noqa: BLE001
        log.warning("qwen embed failed: %s", exc)
        release_model("qwen3_embedding")
        return None


def embed_query_qwen(text: str) -> np.ndarray | None:
    arr = embed_texts_qwen([text], batch_size=1)
    if arr is None or len(arr) == 0:
        return None
    return arr[0]
