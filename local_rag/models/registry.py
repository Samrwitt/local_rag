"""Exclusive lazy model registry — one heavy AI resident at a time.

Basic FTS / ONNX MiniLM embeddings stay outside this registry so offline
search survives when optional models are unavailable or unloaded.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from local_rag.ops.hardware import detect_resources

log = logging.getLogger("local_rag.models")

# Disk / RAM budgets (approx) used to gate downloads on this CPU laptop.
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "docling": {
        "role": "document_extraction",
        "source": "https://github.com/docling-project/docling",
        "license": "MIT",
        "approx_disk_mb": 800,
        "approx_ram_mb": 1500,
        "priority": 1,
    },
    "paddleocr": {
        "role": "ocr",
        "source": "https://github.com/PaddlePaddle/PaddleOCR",
        "license": "Apache-2.0",
        "approx_disk_mb": 150,
        "approx_ram_mb": 800,
        "priority": 2,
    },
    "tesseract": {
        "role": "ocr_amharic",
        "source": "https://github.com/tesseract-ocr/tesseract",
        "license": "Apache-2.0",
        "approx_disk_mb": 20,
        "approx_ram_mb": 200,
        "priority": 2,
        "system": True,
    },
    "qwen3_embedding": {
        "role": "text_embedding",
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "license": "Apache-2.0",
        "approx_disk_mb": 1200,
        "approx_ram_mb": 1800,
        "priority": 3,
    },
    "qwen3_reranker": {
        "role": "rerank",
        "hf_id": "Qwen/Qwen3-Reranker-0.6B",
        "license": "Apache-2.0",
        "approx_disk_mb": 1200,
        "approx_ram_mb": 1800,
        "priority": 4,
    },
    "florence2": {
        "role": "image_caption",
        "hf_id": "microsoft/Florence-2-base",
        "license": "MIT",
        "approx_disk_mb": 500,
        "approx_ram_mb": 1500,
        "priority": 5,
    },
    "siglip2": {
        "role": "visual_embedding",
        "hf_id": "google/siglip2-base-patch16-224",
        "license": "Apache-2.0",
        "approx_disk_mb": 900,
        "approx_ram_mb": 1200,
        "priority": 6,
    },
    "geoclip": {
        "role": "visual_geolocation",
        "source": "https://github.com/VicenteVivan/geo-clip",
        "license": "MIT",
        "approx_disk_mb": 1200,
        "approx_ram_mb": 2000,
        "priority": 7,
    },
    "qwen3_4b": {
        "role": "llm",
        "ollama_tag": "qwen3:4b-instruct",
        "license": "Apache-2.0",
        "approx_disk_mb": 2500,
        "approx_ram_mb": 3500,
        "priority": 8,
        "runtime": "ollama",
    },
    "qwen3_vl": {
        "role": "vision_llm",
        "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
        "license": "Apache-2.0",
        "approx_disk_mb": 4000,
        "approx_ram_mb": 4000,
        "priority": 99,
        "deferred": True,
    },
}


@dataclass
class ModelHandle:
    name: str
    instance: Any
    loaded_at: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


_lock = threading.RLock()
_loaded: dict[str, ModelHandle] = {}
_loaders: dict[str, Callable[[], Any]] = {}
_unloaders: dict[str, Callable[[Any], None]] = {}


def register_loader(
    name: str,
    loader: Callable[[], Any],
    unloader: Callable[[Any], None] | None = None,
) -> None:
    """Register how to construct / tear down a named model."""
    with _lock:
        _loaders[name] = loader
        if unloader is not None:
            _unloaders[name] = unloader


def available_models() -> dict[str, dict[str, Any]]:
    """Catalog + install/load status (no side effects)."""
    out: dict[str, dict[str, Any]] = {}
    with _lock:
        loaded = set(_loaded)
    for name, meta in MODEL_CATALOG.items():
        entry = dict(meta)
        entry["loaded"] = name in loaded
        entry["loader_registered"] = name in _loaders
        out[name] = entry
    return out


def hardware_budget() -> dict[str, Any]:
    """CPU / RAM / disk snapshot used before downloads."""
    res = detect_resources()
    disk = _disk_free_mb()
    gpu = _gpu_summary()
    return {
        **res,
        "disk_free_mb": disk,
        "gpu": gpu,
        "can_download_next_mb": max(0, (disk or 0) - 2048),  # keep 2 GiB free
        "exclusive_load": True,
        "note": "Never keep all AI models resident; unload before switching roles.",
    }


def _disk_free_mb() -> int | None:
    try:
        usage = os.statvfs(str(Path.home()))
        return int(usage.f_bavail * usage.f_frsize / (1024 * 1024))
    except OSError:
        return None


def _gpu_summary() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "count": torch.cuda.device_count(),
            }
    except Exception:
        pass
    return {"available": False, "name": None, "count": 0}


def status() -> dict[str, Any]:
    with _lock:
        loaded = {
            name: {
                "loaded_at": handle.loaded_at,
                "meta": handle.meta,
                "type": type(handle.instance).__name__,
            }
            for name, handle in _loaded.items()
        }
    return {
        "loaded": loaded,
        "hardware": hardware_budget(),
        "catalog": available_models(),
    }


def release_model(name: str) -> bool:
    with _lock:
        handle = _loaded.pop(name, None)
        unloader = _unloaders.get(name)
    if handle is None:
        return False
    try:
        if unloader is not None:
            unloader(handle.instance)
        elif hasattr(handle.instance, "close"):
            handle.instance.close()
    except Exception as exc:  # noqa: BLE001
        log.warning("unload %s failed: %s", name, exc)
    del handle
    gc.collect()
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    log.info("released model %s", name)
    return True


def release_all(except_names: set[str] | None = None) -> list[str]:
    keep = except_names or set()
    with _lock:
        names = [n for n in list(_loaded) if n not in keep]
    released = []
    for name in names:
        if release_model(name):
            released.append(name)
    return released


def get_model(name: str, *, exclusive: bool = True) -> Any:
    """Load ``name``, optionally unloading every other registered model first."""
    if name not in MODEL_CATALOG and name not in _loaders:
        raise KeyError(f"unknown model {name!r}")
    deferred = MODEL_CATALOG.get(name, {}).get("deferred")
    if deferred and os.environ.get("SHELF_ALLOW_DEFERRED_MODELS", "0") != "1":
        raise RuntimeError(f"{name} is deferred until essentials are verified")

    with _lock:
        if name in _loaded:
            return _loaded[name].instance
        loader = _loaders.get(name)
    if loader is None:
        raise RuntimeError(f"no loader registered for {name}")

    if exclusive:
        release_all(except_names={name})

    budget = hardware_budget()
    need = int(MODEL_CATALOG.get(name, {}).get("approx_ram_mb") or 0)
    avail = budget.get("mem_available_mb")
    if avail is not None and need and avail < need * 0.55:
        log.warning(
            "loading %s with low available RAM (%s MiB < ~%s MiB preferred)",
            name,
            avail,
            need,
        )

    instance = loader()
    with _lock:
        _loaded[name] = ModelHandle(name=name, instance=instance, meta=MODEL_CATALOG.get(name, {}))
    log.info("loaded model %s", name)
    return instance


@contextmanager
def hold_model(name: str, *, exclusive: bool = True) -> Iterator[Any]:
    """Load a model for a scoped block; release it afterward by default."""
    keep = os.environ.get("SHELF_KEEP_MODEL_LOADED", "0") == "1"
    instance = get_model(name, exclusive=exclusive)
    try:
        yield instance
    finally:
        if not keep:
            release_model(name)


def can_afford_download(name: str) -> tuple[bool, str]:
    meta = MODEL_CATALOG.get(name)
    if meta is None:
        return False, f"unknown model {name}"
    if meta.get("deferred") and os.environ.get("SHELF_ALLOW_DEFERRED_MODELS", "0") != "1":
        return False, f"{name} deferred"
    disk = _disk_free_mb()
    need = int(meta.get("approx_disk_mb") or 0)
    if disk is not None and need and disk < need + 2048:
        return False, f"need ~{need} MiB + 2 GiB free; have {disk} MiB"
    return True, "ok"
