"""Optional Gemini answer synthesis over retrieved sources."""

from __future__ import annotations

import json
import os
from urllib import error, request

from local_rag.answer import SYSTEM_PROMPT, build_messages

API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def default_model() -> str:
    return (os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash").strip()


# Back-compat for imports that read DEFAULT_MODEL once.
DEFAULT_MODEL = default_model()


def gemini_configured() -> bool:
    return bool((os.environ.get("GEMINI_API_KEY") or "").strip())


def call_gemini(
    question: str,
    hits: list[dict],
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout: int = 90,
) -> str:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    model_id = (model or default_model()).strip()
    messages = build_messages(question, hits)
    system = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_PROMPT)
    user = next((m["content"] for m in messages if m["role"] == "user"), question)
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }
    url = f"{API_BASE}/models/{model_id}:generateContent?key={key}"
    payload = json.dumps(body).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Could not reach Gemini: {exc.reason}") from exc

    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Gemini response: {json.dumps(data)[:400]}") from exc
    if not text:
        raise RuntimeError("Gemini returned an empty answer")
    return text


def _raw_generate(api_key: str, model_id: str, prompt: str, timeout: int = 45) -> str:
    url = f"{API_BASE}/models/{model_id}:generateContent?key={api_key}"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 32},
    }
    req = request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts).strip()


def verify_gemini(api_key: str | None = None, model: str | None = None) -> dict:
    """Lightweight connectivity check — does not print the key."""
    import time

    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return {"ok": False, "error": "GEMINI_API_KEY missing"}
    model_id = (model or default_model()).strip()
    candidates = [model_id, "gemini-3.8-flash", "gemini-flash-latest"]
    seen = set()
    last_error = None
    for mid in candidates:
        if mid in seen:
            continue
        seen.add(mid)
        for attempt in range(3):
            try:
                text = _raw_generate(key, mid, "Reply with exactly the word OK")
                return {"ok": True, "model": mid, "reply": text[:80], "key_present": True}
            except error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:200]
                last_error = f"HTTP {exc.code}: {body}"
                if exc.code == 503 and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                break
    return {"ok": False, "error": last_error or "all models failed", "key_present": True}
