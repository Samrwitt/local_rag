"""Lightweight hardware probe for bounded resource profiles (no GPU required)."""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def detect_resources() -> dict:
    cpus = os.cpu_count() or 2
    mem_total_mb = None
    mem_available_mb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            info = {}
            for line in handle:
                if ":" in line:
                    key, val = line.split(":", 1)
                    info[key.strip()] = val.strip()
        def _kb(name: str) -> int | None:
            raw = info.get(name, "").split()[0]
            try:
                return int(raw) // 1024
            except (TypeError, ValueError):
                return None

        mem_total_mb = _kb("MemTotal")
        mem_available_mb = _kb("MemAvailable")
    except OSError:
        pass

    # Conservative profiles — keep the desktop responsive.
    if mem_total_mb is not None and mem_total_mb < 4096:
        profile = "low"
        workers = 1
        embed_batch = 8
        process_batch = 8
    elif mem_total_mb is not None and mem_total_mb < 8192:
        profile = "medium"
        workers = min(2, cpus)
        embed_batch = 16
        process_batch = 16
    else:
        profile = "standard"
        workers = min(2, max(1, cpus // 2))
        embed_batch = 32
        process_batch = 32

    return {
        "cpus": cpus,
        "mem_total_mb": mem_total_mb,
        "mem_available_mb": mem_available_mb,
        "profile": profile,
        "recommended": {
            "process_workers": workers,
            "embed_batch": embed_batch,
            "process_batch": process_batch,
            "enable_clip_default": False,
        },
    }


def apply_env_defaults() -> dict:
    """Set SHELF_* env defaults when unset, based on detected hardware.

    On low/medium RAM laptops (≤8 GiB), prefer a fast index path: no Florence
    captions, no PaddleOCR (segfault-prone / heavy), Docling without PDF OCR.
    Search still works via FTS + MiniLM + Tesseract/RapidOCR.
    """
    info = detect_resources()
    rec = info["recommended"]
    mapping = {
        "SHELF_PROCESS_WORKERS": str(rec["process_workers"]),
        "SHELF_EMBED_BATCH": str(rec["embed_batch"]),
        "SHELF_PROCESS_BATCH": str(rec["process_batch"]),
    }
    # Unified multimodal architecture (Qwen3.5 via Ollama): disable separate
    # heavyweight models by default. Keep MiniLM/FTS/Tesseract/native parsers.
    # Integrations remain installable via SHELF_ENABLE_*=1 — not deleted.
    unified = {
        "SHELF_ENABLE_FLORENCE": "0",
        "SHELF_ENABLE_GEOCLIP": "0",
        "SHELF_ENABLE_CLIP": "0",
        "SHELF_ENABLE_PADDLEOCR": "0",
        "SHELF_ENABLE_QWEN_EMBED": "0",
        "SHELF_USE_QWEN_EMBED": "0",
        "SHELF_ENABLE_QWEN_RERANK": "0",
        "LOCAL_RAG_ENABLE_RERANKER": "0",
        "SHELF_ENABLE_QWEN_VL": "0",
        # SigLIP: sole optional visual embedder — off until large photo search needs it.
        "SHELF_ENABLE_SIGLIP": "0",
        "SHELF_LOCAL_AI_THINKING": "0",
        "SHELF_LLM_NUM_CTX": "1536",
        "SHELF_LLM_MAX_TOKENS": "256",
        "SHELF_LOCAL_AI_MODEL": "qwen3.5:0.8b",
        # Interactive path: Tesseract/Rapid OCR only; never Florence/vision LLM by default.
        "SHELF_ENABLE_RAPIDOCR": "1",
    }
    if info.get("profile") in {"low", "medium"}:
        unified.update(
            {
                "SHELF_FAST_INDEX": "1",
                "SHELF_DOCLING_OCR": "0",
            }
        )
    mapping.update(unified)
    applied = {}
    for key, value in mapping.items():
        if os.environ.get(key) is None:
            os.environ[key] = value
            applied[key] = value
    return {"resources": info, "applied": applied}
