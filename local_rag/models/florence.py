"""Florence-2 Base — image captions via vendored transformers-5.x-compatible code.

Loads weights from the official HF cache / hub id, but uses
``local_rag.vendor.florence2`` modeling/processing so the shared
transformers 5.x install is not downgraded.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.florence")

HF_ID = os.environ.get("SHELF_FLORENCE_ID", "microsoft/Florence-2-base")


def _letterbox_square(image: Any, size: int = 768) -> Any:
    """Pad to a square canvas then resize — Florence DaViT needs square maps."""
    from PIL import Image

    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    if side != size:
        canvas = canvas.resize((size, size), Image.Resampling.BICUBIC)
    return canvas


def _build() -> Any:
    import torch
    from local_rag.vendor.florence2 import Florence2ForConditionalGeneration, Florence2Processor

    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    # Prefer eager attention on CPU laptops.
    model = Florence2ForConditionalGeneration.from_pretrained(
        HF_ID,
        local_files_only=local_only,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    _repair_tied_embeddings(model)
    _strip_forced_bos(model)
    processor = Florence2Processor.from_pretrained(HF_ID, local_files_only=local_only)
    model.eval()
    model.to("cpu")
    return {"processor": processor, "model": model, "torch": torch}


def _strip_forced_bos(model: Any) -> None:
    """transformers 5 rejects generation knobs left on model.config."""
    targets = [model.config, getattr(model, "generation_config", None)]
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None:
        targets.append(text_cfg)
    for obj in targets:
        if obj is None:
            continue
        for name in ("forced_bos_token_id", "force_bos_token_to_be_generated"):
            if name in getattr(obj, "__dict__", {}):
                obj.__dict__.pop(name, None)
            try:
                object.__setattr__(obj, name, None)
            except Exception:
                pass


def _repair_tied_embeddings(model: Any) -> None:
    """Copy shared LM weights when transformers leaves tied tensors MISSING."""
    try:
        lm = model.language_model
        shared = None
        for path in (
            ("model", "shared"),
            ("shared",),
        ):
            cur = lm
            ok = True
            for part in path:
                if not hasattr(cur, part):
                    ok = False
                    break
                cur = getattr(cur, part)
            if ok and hasattr(cur, "weight"):
                shared = cur
                break
        if shared is None:
            return
        enc = getattr(getattr(lm, "model", lm), "encoder", None)
        dec = getattr(getattr(lm, "model", lm), "decoder", None)
        if enc is not None and hasattr(enc, "embed_tokens"):
            enc.embed_tokens.weight = shared.weight
        if dec is not None and hasattr(dec, "embed_tokens"):
            dec.embed_tokens.weight = shared.weight
        if hasattr(lm, "lm_head"):
            lm.lm_head.weight = shared.weight
    except Exception as exc:  # noqa: BLE001
        log.warning("florence tie repair skipped: %s", exc)


def _unload(bundle: Any) -> None:
    del bundle


register_loader("florence2", _build, _unload)


def download_if_needed() -> tuple[bool, str]:
    ok, reason = can_afford_download("florence2")
    if not ok:
        return False, reason
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=HF_ID)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def florence_available() -> bool:
    """True when explicitly enabled and weights are reachable.

    Default off: Florence captions are slow on CPU (~tens of seconds/image) and
    fight OCR/Docling for RAM. Opt in with SHELF_ENABLE_FLORENCE=1.
    """
    if os.environ.get("SHELF_ENABLE_FLORENCE", "0") != "1":
        return False
    cache = Path.home() / ".cache/huggingface/hub" / ("models--" + HF_ID.replace("/", "--"))
    if cache.is_dir() and (
        any(cache.rglob("model.safetensors"))
        or any(cache.rglob("pytorch_model.bin"))
    ):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(HF_ID, "config.json")
        return bool(cfg and str(cfg) not in {"None", "null"})
    except Exception:
        return os.environ.get("SHELF_ALLOW_FLORENCE_DOWNLOAD", "0") == "1"


def caption_image(path: Path, task: str = "<CAPTION>") -> tuple[str, dict[str, Any]]:
    """Return (caption_text, meta). Empty caption when unavailable."""
    if not florence_available():
        return "", {"skipped": "florence unavailable"}
    try:
        from PIL import Image

        with hold_model("florence2", exclusive=True) as bundle:
            processor = bundle["processor"]
            model = bundle["model"]
            torch = bundle["torch"]
            image = Image.open(path).convert("RGB")
            # DaViT backbone requires square feature maps — letterbox to square.
            image = _letterbox_square(image, size=768)
            inputs = processor(text=task, images=image, return_tensors="pt")
            # Move tensors to CPU explicitly.
            inputs = {
                k: (v.to("cpu") if hasattr(v, "to") else v) for k, v in inputs.items()
            }
            _strip_forced_bos(model)
            with torch.no_grad():
                generated = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs.get("pixel_values"),
                    max_new_tokens=64,
                    num_beams=1,
                    do_sample=False,
                    use_cache=False,
                )
            text = processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = processor.post_process_generation(
                text, task=task, image_size=(image.width, image.height)
            )
            caption = ""
            if isinstance(parsed, dict):
                caption = str(parsed.get(task) or next(iter(parsed.values()), "") or "")
            else:
                caption = str(parsed)
            return caption.strip(), {"model": HF_ID, "task": task, "backend": "vendored", "raw": parsed}
    except Exception as exc:  # noqa: BLE001
        log.warning("florence failed: %s", exc)
        release_model("florence2")
        return "", {"error": str(exc)}


def describe_objects(path: Path) -> tuple[str, dict[str, Any]]:
    text, meta = caption_image(path, task="<OD>")
    if not text:
        return text, meta
    # Florence OD often returns a dict-like string; prefer labels when present.
    labels: list[str] = []
    raw = meta.get("raw")
    if isinstance(raw, dict):
        payload = raw.get("<OD>") or raw.get("OD") or raw
        if isinstance(payload, dict) and isinstance(payload.get("labels"), list):
            labels = [str(x) for x in payload["labels"] if x]
        elif isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and item.get("label"):
                    labels.append(str(item["label"]))
    if labels:
        readable = "Objects: " + ", ".join(dict.fromkeys(labels))
        return readable, {**meta, "labels": labels}
    return text, meta
