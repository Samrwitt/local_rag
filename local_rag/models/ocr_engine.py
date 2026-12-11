"""Multi-backend OCR: PaddleOCR (preferred) → RapidOCR → Tesseract.

Tesseract remains the Amharic/Tigrinya path via bundled tessdata.
Heavy backends load exclusively through the model registry and unload after use.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from local_rag.models.registry import hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.ocr")


def _build_paddle() -> Any:
    from paddleocr import PaddleOCR

    # CPU-only; silence model download chatter when cached.
    kwargs = {
        "use_angle_cls": True,
        "lang": os.environ.get("SHELF_PADDLE_LANG", "en"),
        "show_log": False,
    }
    try:
        return PaddleOCR(use_gpu=False, **kwargs)
    except TypeError:
        # Newer paddleocr APIs dropped use_gpu.
        return PaddleOCR(**kwargs)


def _unload_paddle(instance: Any) -> None:
    del instance


register_loader("paddleocr", _build_paddle, _unload_paddle)


def paddle_available() -> bool:
    if os.environ.get("SHELF_ENABLE_PADDLEOCR", "1") != "1":
        return False
    try:
        import paddleocr  # noqa: F401
        import paddle  # noqa: F401
    except ImportError:
        return False
    return True


def rapid_available() -> bool:
    try:
        import rapidocr  # noqa: F401
    except ImportError:
        return False
    return True


def run_paddle_ocr(path: Path) -> tuple[str, str | None]:
    if not paddle_available():
        return "", "paddleocr not installed"
    try:
        with hold_model("paddleocr", exclusive=True) as ocr:
            result = ocr.ocr(str(path), cls=True)
    except Exception as exc:  # noqa: BLE001
        release_model("paddleocr")
        return "", f"paddleocr failed: {exc}"
    lines: list[str] = []
    try:
        pages = result or []
        for page in pages:
            if not page:
                continue
            for item in page:
                # item: [box, (text, conf)]
                if not item or len(item) < 2:
                    continue
                pair = item[1]
                text = pair[0] if isinstance(pair, (list, tuple)) else str(pair)
                if text and str(text).strip():
                    lines.append(str(text).strip())
    except Exception as exc:  # noqa: BLE001
        return "", f"paddleocr parse failed: {exc}"
    text = "\n".join(lines).strip()
    if not text:
        return "", "paddleocr produced no text"
    return text, None


def run_rapid_ocr(path: Path) -> tuple[str, str | None]:
    if not rapid_available():
        return "", "rapidocr not installed"
    try:
        from rapidocr import RapidOCR

        engine = RapidOCR()
        out = engine(str(path))
    except Exception as exc:  # noqa: BLE001
        return "", f"rapidocr failed: {exc}"
    # rapidocr>=3 returns (result, elapse) or dataclass-like
    result = out[0] if isinstance(out, tuple) else getattr(out, "txts", None) or out
    lines: list[str] = []
    if result is None:
        return "", "rapidocr produced no text"
    if hasattr(result, "txts") and result.txts:
        lines = [str(t) for t in result.txts if t]
    else:
        for item in result or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                text = item[1]
                if isinstance(text, (list, tuple)):
                    text = text[0]
                if text:
                    lines.append(str(text).strip())
            elif isinstance(item, str):
                lines.append(item)
    text = "\n".join(lines).strip()
    if not text:
        return "", "rapidocr produced no text"
    return text, None


def run_best_ocr(path: Path, *, interactive: bool = False) -> tuple[str, str | None, str]:
    """Return (text, warning, backend).

    Prefer RapidOCR/Tesseract when SHELF_FAST_INDEX=1 or Paddle is disabled —
    safer/faster on low-RAM CPUs. Otherwise Paddle → Rapid → Tesseract.
    """
    fast = os.environ.get("SHELF_FAST_INDEX", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    paddle_err = "paddleocr skipped (fast index)" if fast else "paddleocr unavailable"
    rapid_err = "rapidocr unavailable"

    if not interactive and not fast and paddle_available():
        text, err = run_paddle_ocr(path)
        if text:
            return text, None, "paddleocr"
        paddle_err = err

    if rapid_available() and os.environ.get("SHELF_ENABLE_RAPIDOCR", "1") == "1":
        text, err = run_rapid_ocr(path)
        if text:
            return text, None, "rapidocr"
        rapid_err = err

    from local_rag.vision import run_ocr as run_tesseract

    text, err = run_tesseract(path, seconds=14) if interactive else run_tesseract(path)
    if text:
        return text, None, "tesseract"
    return "", err or paddle_err or rapid_err, "none"
