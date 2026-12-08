"""Image helpers: stronger OCR preprocess + optional CLIP scene tags.

CLIP is opt-in (SHELF_ENABLE_CLIP=1) and needs torch — off by default so the
beta build stays light and fast. OCR + EXIF still power photo answers.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

from PIL import Image, ImageOps

_lock = threading.Lock()
_clip_model = None
_clip_processor = None
_clip_disabled_logged = False

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


def clip_enabled() -> bool:
    return os.environ.get("SHELF_ENABLE_CLIP", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

# Zero-shot labels that help trip / personal-file search when OCR is empty.
SCENE_LABELS = [
    "a photo of a hotel room",
    "a photo of a restaurant or cafe",
    "a photo of a receipt or invoice",
    "a photo of a boarding pass or ticket",
    "a photo of a landmark or tourist attraction",
    "a photo of a city street",
    "a photo of a beach or coast",
    "a photo of mountains or nature",
    "a photo of food",
    "a photo of people",
    "a scanned document or form",
    "a screenshot of a computer",
]

SCENE_TO_HINT = {
    "a photo of a hotel room": "hotel",
    "a photo of a restaurant or cafe": "cafe",
    "a photo of a receipt or invoice": "receipt",
    "a photo of a boarding pass or ticket": "booking",
    "a photo of a landmark or tourist attraction": "landmark",
    "a photo of a city street": "street",
    "a photo of a beach or coast": "beach",
    "a photo of mountains or nature": "nature",
    "a photo of food": "food",
    "a photo of people": "people",
    "a scanned document or form": "document",
    "a screenshot of a computer": "screenshot",
}


def _load_clip():
    global _clip_model, _clip_processor, _clip_disabled_logged
    if not clip_enabled():
        return None, None
    if _clip_model is not None:
        return _clip_model, _clip_processor
    with _lock:
        if _clip_model is None:
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError:
                if not _clip_disabled_logged:
                    _clip_disabled_logged = True
                return None, None

            processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
            model = CLIPModel.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
            model.to("cpu")
            model.eval()
            _clip_processor = processor
            _clip_model = model
    return _clip_model, _clip_processor


def preprocess_for_ocr(path: Path) -> Path:
    """Write a contrast-boosted grayscale JPEG that Tesseract reads more reliably."""
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    rgb = image.convert("L")
    rgb = ImageOps.autocontrast(rgb)
    # Upscale small images; downscale huge ones for speed.
    w, h = rgb.size
    long_edge = max(w, h)
    if long_edge < 900:
        scale = 900 / long_edge
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    elif long_edge > 2400:
        scale = 2400 / long_edge
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    rgb.save(tmp.name, format="PNG")
    return Path(tmp.name)


def _ocr_languages(preferred: str | None = None) -> str:
    """Prefer eng+am when Amharic tessdata is installed."""
    if preferred:
        return preferred
    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        langs = {line.strip() for line in (proc.stdout or "").splitlines() if line.strip()}
        if "amh" in langs or "am" in langs:
            am = "amh" if "amh" in langs else "am"
            return f"eng+{am}"
    except Exception:
        pass
    return "eng"


def run_ocr(path: Path, *, languages: str | None = None) -> tuple[str, str | None]:
    """OCR with preprocess + a couple of page-segmentation modes; keep the best text."""
    languages = _ocr_languages(languages)
    prepared = None
    try:
        prepared = preprocess_for_ocr(path)
    except Exception:
        prepared = path

    candidates: list[str] = []
    last_err: str | None = None
    for psm in ("6", "3", "4"):
        try:
            proc = subprocess.run(
                ["tesseract", str(prepared), "stdout", "-l", languages, "--psm", psm],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_err = "OCR timed out"
            continue
        except FileNotFoundError:
            return "", "tesseract is not installed"
        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()
            last_err = f"OCR failed: {err[-1] if err else 'unknown'}"
            continue
        text = (proc.stdout or "").strip()
        if text:
            candidates.append(text)
    if prepared is not None and prepared != path:
        prepared.unlink(missing_ok=True)

    if not candidates:
        return "", last_err
    # Prefer the candidate with the most word-like tokens.
    def score(text: str) -> int:
        return len(re.findall(r"[A-Za-z]{3,}", text))

    best = max(candidates, key=score)
    return best, None


def clip_scene_tags(path: Path, *, top_k: int = 3, min_prob: float = 0.18) -> list[tuple[str, float]]:
    """Return short scene hints from CLIP zero-shot (opt-in; needs torch)."""
    try:
        import torch

        model, processor = _load_clip()
        if model is None or processor is None:
            return []
        image = Image.open(path).convert("RGB")
        image = ImageOps.exif_transpose(image)
        inputs = processor(
            text=SCENE_LABELS,
            images=image,
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            outputs = model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]
        ranked = sorted(
            (
                (SCENE_TO_HINT[label], float(probs[i]))
                for i, label in enumerate(SCENE_LABELS)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        out = []
        for hint, prob in ranked:
            if prob < min_prob:
                continue
            out.append((hint, prob))
            if len(out) >= top_k:
                break
        return out
    except Exception:
        return []


def scene_text_block(tags: list[tuple[str, float]]) -> str:
    if not tags:
        return ""
    parts = [f"{name} ({prob:.0%})" for name, prob in tags]
    return "Visual scene tags: " + ", ".join(parts)


def clip_image_embedding(path: Path):
    """L2-normalized CLIP image vector (opt-in; needs torch)."""
    try:
        import numpy as np
        import torch

        model, processor = _load_clip()
        if model is None or processor is None:
            return None
        image = Image.open(path).convert("RGB")
        image = ImageOps.exif_transpose(image)
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            # Use vision tower + projection directly — transformers 5.x
            # get_image_features() return shape is inconsistent.
            vision = model.vision_model(pixel_values=inputs["pixel_values"])
            feats = model.visual_projection(vision.pooler_output)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)
    except Exception:
        return None


def clip_text_embedding(text: str):
    """L2-normalized CLIP text vector (opt-in; needs torch)."""
    try:
        import numpy as np
        import torch

        model, processor = _load_clip()
        if model is None or processor is None:
            return None
        inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            text_out = model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            feats = model.text_projection(text_out.pooler_output)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)
    except Exception:
        return None
