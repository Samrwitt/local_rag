"""SigLIP 2 Base — semantic image embeddings for visual retrieval."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.siglip")

HF_ID = os.environ.get("SHELF_SIGLIP_ID", "google/siglip2-base-patch16-224")


def _as_vector(feats: Any, torch: Any) -> Any:
    """Normalize transformers output shapes across versions."""
    if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
        return feats.pooler_output
    if hasattr(feats, "last_hidden_state"):
        return feats.last_hidden_state[:, 0]
    if isinstance(feats, (tuple, list)):
        return feats[0]
    return feats


def _build() -> Any:
    import torch
    from transformers import AutoModel, AutoProcessor

    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    processor = AutoProcessor.from_pretrained(HF_ID, local_files_only=local_only)
    model = AutoModel.from_pretrained(HF_ID, local_files_only=local_only)
    model.eval()
    model.to("cpu")
    return {"processor": processor, "model": model, "torch": torch}


register_loader("siglip2", _build, lambda b: None)


def download_if_needed() -> tuple[bool, str]:
    ok, reason = can_afford_download("siglip2")
    if not ok:
        return False, reason
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_ID)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def siglip_available() -> bool:
    # Off by default in unified multimodal architecture; opt in for large photo search.
    if os.environ.get("SHELF_ENABLE_SIGLIP", "0") != "1":
        return False
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(HF_ID, local_files_only=True)
        return True
    except Exception:
        return False


def embed_image(path: Path) -> np.ndarray | None:
    if not siglip_available():
        return None
    try:
        from PIL import Image

        with hold_model("siglip2", exclusive=True) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]
            torch = bundle["torch"]
            image = Image.open(path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
                feats = _as_vector(feats, torch)
                feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            return feats[0].cpu().numpy().astype(np.float32)
    except Exception as exc:  # noqa: BLE001
        log.warning("siglip image embed failed: %s", exc)
        release_model("siglip2")
        return None


def embed_text(text: str) -> np.ndarray | None:
    if not siglip_available():
        return None
    try:
        with hold_model("siglip2", exclusive=True) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]
            torch = bundle["torch"]
            inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=64)
            with torch.no_grad():
                feats = model.get_text_features(**inputs)
                feats = _as_vector(feats, torch)
                feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            return feats[0].cpu().numpy().astype(np.float32)
    except Exception as exc:  # noqa: BLE001
        log.warning("siglip text embed failed: %s", exc)
        release_model("siglip2")
        return None
