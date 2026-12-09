"""GeoCLIP — visual geographic location estimation when EXIF GPS is missing."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from local_rag.models.registry import can_afford_download, hold_model, register_loader, release_model

log = logging.getLogger("local_rag.models.geoclip")


def _build() -> Any:
    # Official package: geoclip (VicenteVivan/geo-clip)
    from geoclip import GeoCLIP

    model = GeoCLIP()
    try:
        model.to("cpu")
    except Exception:
        pass
    model.eval()
    return model


register_loader("geoclip", _build, lambda m: None)


def download_if_needed() -> tuple[bool, str]:
    ok, reason = can_afford_download("geoclip")
    if not ok:
        return False, reason
    try:
        import geoclip  # noqa: F401

        # Trigger weight download via a no-op construct.
        _ = GeoCLIP if False else None
        from geoclip import GeoCLIP

        GeoCLIP()
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def geoclip_available() -> bool:
    # Opt-in: heavy weights + low-confidence estimates; EXIF/nearest_city remain default.
    if os.environ.get("SHELF_ENABLE_GEOCLIP", "0") != "1":
        return False
    try:
        import geoclip  # noqa: F401
    except ImportError:
        return False
    return True


def estimate_location(path: Path, top_k: int = 3) -> dict[str, Any]:
    """Return {lat, lon, confidence, candidates[]} or skipped meta."""
    if not geoclip_available():
        return {"skipped": "geoclip unavailable"}
    try:
        with hold_model("geoclip", exclusive=True) as model:
            # API: predict(image_path) -> (gps_list, probs)
            gps, probs = model.predict(str(path), top_k=top_k)
        candidates = []
        for coord, prob in zip(gps, probs):
            lat, lon = float(coord[0]), float(coord[1])
            candidates.append({"lat": lat, "lon": lon, "confidence": float(prob)})
        best = candidates[0] if candidates else None
        out: dict[str, Any] = {
            "model": "geoclip",
            "precision": "visual_estimate",
            "candidates": candidates,
        }
        if best:
            out.update({"lat": best["lat"], "lon": best["lon"], "confidence": best["confidence"]})
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("geoclip failed: %s", exc)
        release_model("geoclip")
        return {"error": str(exc)}
